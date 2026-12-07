package shape

import "fmt"

// View is the per-op stride/offset/mask representation of a tensor's index mapping.
// All dimensional fields are Sint-typed; in slices 1-2 every Sint is a ConstInt.
// Contiguous is precomputed at construction and never recomputed lazily.
type View struct {
	Shape      []Sint
	Strides    []Sint
	Offset     Sint
	Mask       [][2]Sint // nil = no mask (all valid)
	Contiguous bool
}

// NewView constructs a View, normalises a trivial full-range mask to nil, and
// precomputes Contiguous.  Strides are taken as-is; use stridesForShape to
// produce C-contiguous strides for a fresh tensor.
func NewView(shape, strides []Sint, offset Sint, mask [][2]Sint) View {
	mask = normalizeMask(mask, shape)
	// Symbolic offset (e.g. after symbolic-pad / symbolic-shrink offset math)
	// cannot use the EqI panic-fence comparator. A non-zero or unprovably-zero
	// offset disqualifies contig; that's the conservative correct call.
	offIsZero := false
	if v, ok := offset.ConstValue(); ok {
		offIsZero = v == 0
	}
	contig := offIsZero && mask == nil && slintsEqual(strides, stridesForShape(shape))
	return View{
		Shape:      cloneSints(shape),
		Strides:    cloneSints(strides),
		Offset:     offset,
		Mask:       mask,
		Contiguous: contig,
	}
}

// NewContiguousView returns a fresh row-major View for shape (offset 0, no mask).
func NewContiguousView(shape []Sint) View {
	return NewView(shape, stridesForShape(shape), Const(0), nil)
}

// ── stride helpers ────────────────────────────────────────────────────────────

// stridesForShape returns C-contiguous (row-major) strides for shape.
// Dimensions of size 1 get stride 0 (broadcast canonicalization).
// Uses Sint arithmetic so that symbolic dimensions accumulate correctly:
// for shape (4, n), strides are [SymInt(n), Const(1)]; for shape (n, 4),
// strides are [Const(4), Const(1)] (the symbolic outermost dim is never read
// since there is no dim to its left).
func stridesForShape(shape []Sint) []Sint {
	n := len(shape)
	if n == 0 {
		return []Sint{}
	}
	st := make([]Sint, n)
	acc := Const(1)
	for i := n - 1; i >= 0; i-- {
		sv, isConcrete := shape[i].ConstValue()
		if isConcrete && sv == 1 {
			st[i] = Const(0) // size-1 dim: stride 0 (broadcast canonicalization)
		} else {
			st[i] = acc
		}
		acc = Mul(acc, shape[i])
	}
	return st
}

// StridesForShape is the exported wrapper for stridesForShape.
// Used by tests that verify symbolic stride computation.
func StridesForShape(shape []Sint) []Sint { return stridesForShape(shape) }

// ── mask helpers ──────────────────────────────────────────────────────────────

// normalizeMask returns nil if mask is nil or every dim covers its full range.
// Symbolic mask operands take the SintEqual path (UOp identity); a "covers full
// range" decision under a symbolic lower bound requires the lower to be
// concretely 0 (Sint identity with Const(0)) AND the upper to be SintEqual to
// shape[i]. If either is unprovable the mask is kept (non-normalized).
func normalizeMask(mask [][2]Sint, shape []Sint) [][2]Sint {
	if mask == nil {
		return nil
	}
	for i, m := range mask {
		lo0, ok0 := m[0].ConstValue()
		if !ok0 || lo0 != 0 {
			return mask
		}
		if !SintEqual(m[1], shape[i]) {
			return mask
		}
	}
	return nil
}

// ── movement ops ──────────────────────────────────────────────────────────────

// Expand broadcasts dimensions.  Caller must ensure new_shape[i] == shape[i]
// for all dims where shape[i] != 1.  Expanded dims keep stride 0.
// Handles symbolic newShape: a concrete size-1 source dim may be expanded to
// a symbolic target dim at any axis position.
func (v View) Expand(newShape []Sint) View {
	if len(newShape) != len(v.Shape) {
		panic(fmt.Sprintf("shape: expand: rank mismatch %d vs %d", len(v.Shape), len(newShape)))
	}
	for i, s := range v.Shape {
		if SintShapesEqual([]Sint{s}, []Sint{newShape[i]}) {
			continue // same dim - no expansion
		}
		sv, ok := s.ConstValue()
		if !ok || sv != 1 {
			panic(fmt.Sprintf("shape: expand: cannot expand non-unit dim %d", i))
		}
		// s is concrete 1 → expanding to newShape[i] (may be symbolic)
	}

	// zero-size input → fresh contiguous view
	for _, s := range v.Shape {
		if sv, ok := s.ConstValue(); ok && sv == 0 {
			return NewContiguousView(newShape)
		}
	}

	strides := cloneSints(v.Strides)
	var mask [][2]Sint
	if v.Mask != nil {
		mask = cloneMaskSint(v.Mask)
	}

	for i, ns := range newShape {
		if SintShapesEqual([]Sint{v.Shape[i]}, []Sint{ns}) {
			continue
		}
		// Expanding size-1 dim; its stride is already 0 from canonicalization.
		if mask != nil {
			m0, ok0 := v.Mask[i][0].ConstValue()
			m1, ok1 := v.Mask[i][1].ConstValue()
			if ok0 && ok1 && m0 == 0 && m1 == 1 {
				mask[i] = [2]Sint{Const(0), ns}
			} else {
				mask[i] = [2]Sint{Const(0), Const(0)}
			}
		}
	}

	return NewView(cloneSints(newShape), strides, v.Offset, mask)
}

// Permute reorders dimensions.  order is a permutation of [0, n).
func (v View) Permute(order []int) View {
	n := len(v.Shape)
	if len(order) != n {
		panic("shape: permute: order length mismatch")
	}
	seen := make([]bool, n)
	for _, a := range order {
		if a < 0 || a >= n {
			panic(fmt.Sprintf("shape: permute: axis %d out of range [0, %d)", a, n))
		}
		if seen[a] {
			panic(fmt.Sprintf("shape: permute: duplicate axis %d in order %v", a, order))
		}
		seen[a] = true
	}
	shape := make([]Sint, n)
	strides := make([]Sint, n)
	var mask [][2]Sint
	if v.Mask != nil {
		mask = make([][2]Sint, n)
	}
	for i, a := range order {
		shape[i] = v.Shape[a]
		strides[i] = v.Strides[a]
		if mask != nil {
			mask[i] = v.Mask[a]
		}
	}
	return NewView(shape, strides, v.Offset, mask)
}

// Pad adds zero padding.  arg[i] = {lo, hi} adds lo elements before and hi after dim i.
//
// Each (lo, hi) pair must be provably >= 0 via ResolveNonNeg (mirrors tinygrad's
// resolve(b>=0) at ops.py Ops.PAD). Symbolic amounts are accepted; non-provable
// or provably-negative amounts panic with "invalid pad {arg}".
func (v View) Pad(arg [][2]Sint) View {
	if len(arg) != len(v.Shape) {
		panic("shape: pad: arg length mismatch")
	}
	// Validate: every pad amount provably >= 0.
	for _, ab := range arg {
		if !ResolveNonNeg(ab[0]) || !ResolveNonNeg(ab[1]) {
			panic(fmt.Sprintf("shape: invalid pad %v", arg))
		}
	}
	anyNonzero := false
	for _, ab := range arg {
		// Concrete-zero short-circuit: skip the symbolic-arithmetic path entirely
		// when all amounts are statically zero. Symbolic amounts always count as
		// non-zero for purposes of the early-return (they may be 0 at bind time
		// but we can't prove it without forcing concretisation).
		v0, ok0 := ab[0].ConstValue()
		v1, ok1 := ab[1].ConstValue()
		if !ok0 || !ok1 || v0 != 0 || v1 != 0 {
			anyNonzero = true
			break
		}
	}
	if !anyNonzero {
		return v
	}

	// zvarg[i] = {-lo, shape[i]+hi}  - the resize bounds in current coordinates
	// newMask[i] = {lo, shape[i]+lo} - the valid region after padding
	zvarg := make([][2]Sint, len(arg))
	newMask := make([][2]Sint, len(arg))
	for i, ab := range arg {
		lo, hi := ab[0], ab[1]
		zvarg[i] = [2]Sint{Neg(lo), Add(v.Shape[i], hi)}
		newMask[i] = [2]Sint{lo, Add(v.Shape[i], lo)}
	}
	return v.unsafeResize(zvarg, newMask)
}

// Shrink reduces dimensions.  arg[i] = {lo, hi} selects the half-open range [lo, hi) of dim i.
//
// Validates 0 <= lo <= hi <= shape[i] via ResolveLE (mirrors tinygrad's
// resolve() chain at ops.py Ops.SHRINK). Symbolic operands are accepted via
// the bounds predicate; unprovable or violated relations panic with
// "invalid shrink {arg} for {shape}".
func (v View) Shrink(arg [][2]Sint) View {
	if len(arg) != len(v.Shape) {
		panic("shape: shrink: arg length mismatch")
	}
	for i, ab := range arg {
		b, e := ab[0], ab[1]
		if !ResolveLE(Const(0), b) || !ResolveLE(b, e) || !ResolveLE(e, v.Shape[i]) {
			panic(fmt.Sprintf("shape: invalid shrink %v for %v", arg, v.Shape))
		}
	}
	return v.unsafeResize(arg, nil)
}

// Flip reverses elements along dimensions where axes[i] is true.
func (v View) Flip(axes []bool) View {
	if len(axes) != len(v.Shape) {
		panic("shape: flip: axes length mismatch")
	}
	offset := v.Offset
	strides := cloneSints(v.Strides)
	var mask [][2]Sint
	if v.Mask != nil {
		mask = cloneMaskSint(v.Mask)
	}
	for i, flip := range axes {
		if !flip {
			continue
		}
		offset = Add(offset, Mul(Sub(v.Shape[i], Const(1)), v.Strides[i]))
		strides[i] = Neg(v.Strides[i])
		if mask != nil {
			s := v.Shape[i]
			mask[i] = [2]Sint{Sub(s, v.Mask[i][1]), Sub(s, v.Mask[i][0])}
		}
	}
	return NewView(cloneSints(v.Shape), strides, offset, mask)
}

// Reshape attempts to produce a View with newShape over the same data.
// Returns (newView, true) on success.
// Returns (View{}, false) if strides or mask cannot be expressed in newShape;
// callers (ShapeTracker) must then push a fresh contiguous view.
//
// Symbolic shapes: sub-product equality is checked via SymbolicProduct +
// structural Sint identity (matching tinygrad's prod(ps) != prod(self.marg)
// semantics). Mismatched symbolic products panic with "size mismatch".
// Non-contiguous symbolic reshape returns (View{}, false) and the caller
// pushes a fresh contiguous view.
func (v View) Reshape(newShape []Sint) (View, bool) {
	if SintShapesEqual(v.Shape, newShape) {
		return v, true
	}

	// Validate size. Concrete shapes use the int64 sizeMatch; mixed/symbolic
	// shapes use SymbolicProduct + structural UOp equality. This closes the
	// silent-corruption gap where reshape from [n,4] to [m,8] would build a
	// wrong-shape contiguous view and only fail at runtime with wrong values.
	if hasSym(v.Shape) || hasSym(newShape) {
		pOld := SymbolicProduct(v.Shape)
		pNew := SymbolicProduct(newShape)
		if !SintEqual(pOld, pNew) {
			panic(fmt.Sprintf("shape: reshape: symbolic size mismatch (prod %v != prod %v)", v.Shape, newShape))
		}
	} else {
		if !sizeMatch(v.Shape, newShape) {
			panic(fmt.Sprintf("shape: reshape: size mismatch %v -> %v", AsInts(v.Shape), AsInts(newShape)))
		}
	}

	// Zero-size source → any new shape is a fresh contiguous view.
	for _, s := range v.Shape {
		if sv, ok := s.ConstValue(); ok && sv == 0 {
			return NewContiguousView(newShape), true
		}
	}

	// Reshaping to scalar with a fully-masked-out dimension.
	if len(newShape) == 0 && v.Mask != nil {
		for _, m := range v.Mask {
			if Eq(m[0], m[1]) {
				return View{}, false
			}
		}
	}

	if v.Contiguous {
		return NewContiguousView(newShape), true
	}

	// Non-contiguous reshape requires concrete shapes for the helper functions.
	if hasSym(v.Shape) || hasSym(newShape) {
		return View{}, false // caller pushes a fresh contiguous view
	}

	// Extract int64 arrays for the internal reshape helpers.
	shape64 := AsInts(v.Shape)
	strides64 := AsInts(v.Strides)
	var mask64 [][2]int64
	if v.Mask != nil {
		mask64 = AsIntMask(v.Mask)
	}
	newShape64 := AsInts(newShape)

	newStrides64, ok := reshapeStrides(shape64, strides64, mask64, newShape64)
	if !ok {
		return View{}, false
	}

	newMask64, ok := reshapeMask(mask64, shape64, newShape64)
	if !ok {
		return View{}, false
	}

	extraOffset := int64(0)
	for i, m := range mask64 {
		extraOffset += m[0] * strides64[i]
	}
	for i, m := range newMask64 {
		extraOffset -= m[0] * newStrides64[i]
	}

	return NewView(newShape, AsSints(newStrides64), Add(v.Offset, Const(extraOffset)), AsMaskSint(newMask64)), true
}

// ── internal helpers ──────────────────────────────────────────────────────────

// unsafeResize is the shared core of Pad and Shrink.
// arg[i] = {lo, hi} sets the new slice bounds in the CURRENT coordinate system.
// newMask, if non-nil, is intersected with (the transformed) existing mask.
func (v View) unsafeResize(arg [][2]Sint, newMask [][2]Sint) View {
	n := len(v.Shape)
	offset := v.Offset
	for i := 0; i < n; i++ {
		offset = Add(offset, Mul(v.Strides[i], arg[i][0]))
	}

	shape := make([]Sint, n)
	for i, ab := range arg {
		shape[i] = Sub(ab[1], ab[0])
	}

	var mask [][2]Sint
	if v.Mask != nil {
		mask = make([][2]Sint, n)
		// All-concrete fast path: produce the same byte-identical Const result
		// as before Slice 5. Symbolic operands take the Sint-arithmetic path
		// via SintMax/SintMin/Sub, which builds UOp expressions evaluated at
		// runtime - mirrors tinygrad's mask transformation under symbolic shrink.
		allConcreteOld := true
		for i, m := range v.Mask {
			if !isConcreteMaskOp(arg[i][0]) || !isConcreteMaskOp(arg[i][1]) ||
				!isConcreteMaskOp(m[0]) || !isConcreteMaskOp(m[1]) {
				allConcreteOld = false
				break
			}
		}
		if allConcreteOld {
			for i, m := range v.Mask {
				ax, ay := cv(arg[i][0]), cv(arg[i][1])
				lo := imax(0, imin(cv(m[0])-ax, ay-ax))
				hi := imax(0, imin(cv(m[1])-ax, ay-ax))
				mask[i] = [2]Sint{Const(lo), Const(hi)}
			}
		} else {
			zero := Const(int64(0))
			for i, m := range v.Mask {
				ax, ay := arg[i][0], arg[i][1]
				width := Sub(ay, ax) // width of the resized region
				lo := SintMax(zero, SintMin(Sub(m[0], ax), width))
				hi := SintMax(zero, SintMin(Sub(m[1], ax), width))
				mask[i] = [2]Sint{lo, hi}
			}
		}
		if newMask != nil {
			allConcreteNew := true
			for i, nm := range newMask {
				if !isConcreteMaskOp(mask[i][0]) || !isConcreteMaskOp(mask[i][1]) ||
					!isConcreteMaskOp(nm[0]) || !isConcreteMaskOp(nm[1]) {
					allConcreteNew = false
					break
				}
			}
			if allConcreteNew {
				for i, nm := range newMask {
					mask[i] = [2]Sint{
						Const(imax(cv(mask[i][0]), cv(nm[0]))),
						Const(imin(cv(mask[i][1]), cv(nm[1]))),
					}
				}
			} else {
				for i, nm := range newMask {
					mask[i] = [2]Sint{
						SintMax(mask[i][0], nm[0]),
						SintMin(mask[i][1], nm[1]),
					}
				}
			}
		}
	} else if newMask != nil {
		mask = cloneMaskSint(newMask)
	}

	return NewView(shape, cloneSints(v.Strides), offset, mask)
}

// ── mergeDim and reshapeStrides ───────────────────────────────────────────────

// mergeDim is one contiguous group produced by collectMergeDims.
type mergeDim struct {
	Size     int64 // product of dim sizes in group
	Stride   int64 // stride of the rightmost (innermost) dim in the group
	RealSize int64 // effective size excluding broadcast (stride-0) dimensions
}

// collectMergeDims groups consecutive dimensions that are contiguous in memory
// or broadcast (stride-0), returning the minimum number of groups needed to
// describe the strides.
func collectMergeDims(shape, strides []int64, mask [][2]int64) []mergeDim {
	n := len(shape)
	if n == 0 {
		return nil
	}

	merging := maskRangeOne(mask, 0, shape[0])
	realSize := shape[0]
	if strides[0] == 0 {
		realSize = 0
	}
	ret := []mergeDim{{shape[0], strides[0], realSize}}

	for i := 1; i < n; i++ {
		s := shape[i]
		st := strides[i]
		if s == 1 {
			merging = maskRangeOne(mask, i, s)
			continue
		}
		last := &ret[len(ret)-1]
		if merging || last.Stride == s*st {
			var newReal int64
			if merging {
				newReal = s
			} else {
				newReal = last.RealSize * s
			}
			last.Size *= s
			last.Stride = st
			last.RealSize = newReal
		} else {
			ret = append(ret, mergeDim{s, st, s})
		}
		merging = maskRangeOne(mask, i, s)
	}
	return ret
}

// maskRangeOne reports whether dim i has a mask range of exactly 1 element.
func maskRangeOne(mask [][2]int64, i int, dimSize int64) bool {
	if mask != nil {
		return mask[i][1]-mask[i][0] == 1
	}
	return dimSize == 1
}

// reshapeStrides computes the new stride slice for Reshape via collectMergeDims.
// Returns (strides, true) or (nil, false) if the strides cannot be re-expressed.
func reshapeStrides(shape, strides []int64, mask [][2]int64, newShape []int64) ([]int64, bool) {
	dims := collectMergeDims(shape, strides, mask)

	// newShapeRev: new dims in right-to-left order (innermost first).
	newShapeRev := make([]int64, len(newShape))
	for i, s := range newShape {
		newShapeRev[len(newShape)-1-i] = s
	}

	var rStrides []int64 // built right-to-left
	ni := 0

	for di := len(dims) - 1; di >= 0; di-- {
		d := dims[di]
		acc := int64(1)
		newSt := d.Stride

		for acc <= d.Size && acc != d.Size {
			if ni >= len(newShapeRev) {
				return nil, false
			}
			nd := newShapeRev[ni]
			ni++
			if nd == 0 {
				break
			}
			rStrides = append(rStrides, newSt*acc)
			acc *= nd
			if acc >= d.RealSize {
				newSt = 0
			}
		}
		if acc != d.Size {
			return nil, false
		}
	}

	out := make([]int64, len(newShape))
	for i, st := range rStrides {
		out[len(newShape)-1-i] = st
	}
	return out, true
}

// ── reshapeMask ───────────────────────────────────────────────────────────────

// reshapeMask translates mask from shape into newShape coordinates.
// Returns (newMask, true) on success; newMask == nil means no mask needed.
// Returns (nil, false) when the masked valid region is not rectangular in newShape.
func reshapeMask(mask [][2]int64, shape, newShape []int64) ([][2]int64, bool) {
	if mask == nil {
		return nil, true
	}

	allFull := true
	for i, m := range mask {
		if m[0] != 0 || m[1] != shape[i] {
			allFull = false
			break
		}
	}
	if allFull {
		return nil, true
	}

	newMask := make([][2]int64, len(newShape))

	sz := shape[len(shape)-1]
	lo := mask[len(mask)-1][0]
	hi := mask[len(mask)-1][1]
	oi := len(shape) - 2

	for ni := len(newShape) - 1; ni >= 0; ni-- {
		nd := newShape[ni]

		for sz < nd {
			if oi < 0 {
				return nil, false
			}
			prevLo := mask[oi][0]
			prevHi := mask[oi][1]
			prevSz := shape[oi]
			oi--

			if lo == 0 && hi == sz {
				lo = prevLo * sz
				hi = prevHi * sz
			} else if prevHi-prevLo == 1 {
				lo = prevLo*sz + lo
				hi = prevLo*sz + hi
			} else {
				return nil, false
			}
			sz *= prevSz
		}

		if sz%nd != 0 {
			return nil, false
		}

		loOuter := lo / nd
		hiOuterIncl := (hi - 1) / nd
		loInner := lo % nd
		hiInner := (hi-1)%nd + 1

		switch {
		case loOuter == hiOuterIncl:
			newMask[ni] = [2]int64{loInner, hiInner}
			lo = loOuter
			hi = loOuter + 1
		case loInner == 0 && hiInner == nd:
			newMask[ni] = [2]int64{0, nd}
			lo = loOuter
			hi = hiOuterIncl + 1
		default:
			return nil, false
		}
		sz /= nd
	}

	for ; oi >= 0; oi-- {
		if mask[oi][0] != 0 || mask[oi][1] != shape[oi] {
			return nil, false
		}
	}
	if lo != 0 || hi != sz {
		return nil, false
	}

	return normalizeMask64(newMask, newShape), true
}

// normalizeMask64 is the int64 counterpart of normalizeMask, used by reshapeMask.
func normalizeMask64(mask [][2]int64, shape []int64) [][2]int64 {
	if mask == nil {
		return nil
	}
	for i, m := range mask {
		if m[0] != 0 || m[1] != shape[i] {
			return mask
		}
	}
	return nil
}

// ── small utilities ───────────────────────────────────────────────────────────

func imax(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
func imin(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}

func cloneSints(s []Sint) []Sint {
	if s == nil {
		return nil
	}
	c := make([]Sint, len(s))
	copy(c, s)
	return c
}

func cloneMaskSint(m [][2]Sint) [][2]Sint {
	if m == nil {
		return nil
	}
	c := make([][2]Sint, len(m))
	copy(c, m)
	return c
}

func slintsEqual(a, b []Sint) bool { return SintShapesEqual(a, b) }

// hasSym reports whether any element of s is symbolic (SymInt).
func hasSym(s []Sint) bool {
	for _, d := range s {
		if _, ok := d.ConstValue(); !ok {
			return true
		}
	}
	return false
}

// isConcreteMaskOp reports whether s has a known concrete int64 value.
// Used by unsafeResize to choose between the byte-identical concrete-only
// imax/imin path and the symbolic SintMax/SintMin path.
func isConcreteMaskOp(s Sint) bool {
	_, ok := s.ConstValue()
	return ok
}

func sizeMatch(a, b []Sint) bool {
	// Conservative: if either slice has a symbolic dim, trust the caller.
	if hasSym(a) || hasSym(b) {
		return true
	}
	pa, pb := int64(1), int64(1)
	for _, s := range a {
		pa *= cv(s)
	}
	for _, s := range b {
		pb *= cv(s)
	}
	return pa == pb
}
