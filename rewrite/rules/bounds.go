package rules

import (
	"math"

	"github.com/georgebuilds/anneal/uop"
)

// Bounds is an inclusive integer interval [Min, Max].
// Valid=false means bounds are unknown or not applicable (e.g. float dtype,
// unsupported op, or a node whose bounds cannot be statically determined).
type Bounds struct {
	Min, Max int64
	Valid    bool
}

// exact returns a Bounds for a single known value.
func exact(v int64) Bounds { return Bounds{v, v, true} }

// BoundsOf computes integer interval bounds for u via structural interval arithmetic.
// Only integer-dtype nodes produce valid bounds; floats return Bounds{Valid: false}.
//
// No SMT/Z3 is used (SPEC §6.4 invariant). Bounds compose through binary ALU ops
// by standard interval rules.
func BoundsOf(u uop.UOp) Bounds {
	if u.DType() == nil || u.DType().IsFloat() {
		return Bounds{}
	}

	switch u.Op() {
	case uop.OpConst:
		if i, ok := asInt(u.Arg()); ok {
			return exact(i)
		}
		if b, ok := u.Arg().(bool); ok {
			if b {
				return exact(1)
			}
			return exact(0)
		}
		return Bounds{}

	case uop.OpDefineVar:
		// DefineVar stores (name, min, max) but anneal v1 encodes min/max via src.
		// Two-src form: src[0]=lower Const, src[1]=upper Const (exclusive upper).
		if u.NSrc() == 2 {
			lo := BoundsOf(u.Src(0))
			hi := BoundsOf(u.Src(1))
			if lo.Valid && hi.Valid && hi.Max != math.MinInt64 {
				return Bounds{lo.Min, hi.Max - 1, true}
			}
		}
		return Bounds{}

	case uop.OpRange:
		// Range(upper) - GPU iteration range [0, upper). Lower is implicit zero.
		if u.NSrc() == 1 {
			hi := BoundsOf(u.Src(0))
			if hi.Valid && hi.Max > 0 {
				return Bounds{0, hi.Max - 1, true}
			}
		}
		return Bounds{}
	}

	// Binary ALU ops - only for integer dtypes.
	if !u.DType().IsInt() && !u.DType().IsBool() {
		return Bounds{}
	}
	if u.NSrc() != 2 {
		return Bounds{}
	}

	s0, s1 := BoundsOf(u.Src(0)), BoundsOf(u.Src(1))
	if !s0.Valid || !s1.Valid {
		return Bounds{}
	}

	switch u.Op() {
	case uop.OpAdd:
		lo, ok1 := addInt64Bounds(s0.Min, s1.Min)
		hi, ok2 := addInt64Bounds(s0.Max, s1.Max)
		if !ok1 || !ok2 {
			return Bounds{}
		}
		return Bounds{lo, hi, true}

	case uop.OpSub:
		lo, ok1 := subInt64Bounds(s0.Min, s1.Max)
		hi, ok2 := subInt64Bounds(s0.Max, s1.Min)
		if !ok1 || !ok2 {
			return Bounds{}
		}
		return Bounds{lo, hi, true}

	case uop.OpMul:
		// Corner products use uop.MulInt64Checked so a silent int64 wrap
		// would not produce a wrong-but-valid Bounds. Any overflow gives up
		// cleanly (Valid=false), matching the established pattern in this
		// file for "cannot represent this bound".
		var corners [4]int64
		pairs := [4][2]int64{
			{s0.Min, s1.Min}, {s0.Min, s1.Max},
			{s0.Max, s1.Min}, {s0.Max, s1.Max},
		}
		for i, p := range pairs {
			c, ok := uop.MulInt64Checked(p[0], p[1])
			if !ok {
				return Bounds{}
			}
			corners[i] = c
		}
		lo, hi := corners[0], corners[0]
		for _, c := range corners[1:] {
			if c < lo {
				lo = c
			}
			if c > hi {
				hi = c
			}
		}
		return Bounds{lo, hi, true}

	case uop.OpMax:
		lo := s0.Min
		if s1.Min > lo {
			lo = s1.Min
		}
		hi := s0.Max
		if s1.Max > hi {
			hi = s1.Max
		}
		return Bounds{lo, hi, true}

	case uop.OpIDiv:
		// Floor division; only tractable when divisor is sign-definite.
		if (s1.Min > 0 && s1.Max > 0) || (s1.Min < 0 && s1.Max < 0) {
			if s0.Min == math.MinInt64 && (s1.Min == -1 || s1.Max == -1) {
				return Bounds{}
			}
			corners := [4]int64{
				floorDiv(s0.Min, s1.Min), floorDiv(s0.Min, s1.Max),
				floorDiv(s0.Max, s1.Min), floorDiv(s0.Max, s1.Max),
			}
			lo, hi := corners[0], corners[0]
			for _, c := range corners[1:] {
				if c < lo {
					lo = c
				}
				if c > hi {
					hi = c
				}
			}
			return Bounds{lo, hi, true}
		}
		return Bounds{}

	case uop.OpMod:
		// Floor modulo; tractable when divisor is a positive constant.
		if s1.Min == s1.Max && s1.Min > 0 {
			c := s1.Min
			if floorDiv(s0.Min, c) == floorDiv(s0.Max, c) {
				// Dividend stays within one modular period.
				return Bounds{floorMod(s0.Min, c), floorMod(s0.Max, c), true}
			}
			return Bounds{0, c - 1, true}
		}
		return Bounds{}

	case uop.OpCmpLt:
		// Result is bool (0 or 1).
		vmin := s0.Max < s1.Min // always true?
		vmax := s0.Min < s1.Max // ever true?
		b := func(v bool) int64 {
			if v {
				return 1
			}
			return 0
		}
		return Bounds{b(vmin), b(vmax), true}

	case uop.OpCmpNe:
		neverEqual := (s0.Max < s1.Min) || (s1.Max < s0.Min)
		alwaysEqual := s0.Min == s0.Max && s0.Min == s1.Min && s1.Min == s1.Max
		b := func(v bool) int64 {
			if v {
				return 1
			}
			return 0
		}
		return Bounds{b(neverEqual), b(!alwaysEqual), true}

	case uop.OpCmpEq:
		neverEqual := (s0.Max < s1.Min) || (s1.Max < s0.Min)
		alwaysEqual := s0.Min == s0.Max && s0.Min == s1.Min && s1.Min == s1.Max
		b := func(v bool) int64 {
			if v {
				return 1
			}
			return 0
		}
		return Bounds{b(alwaysEqual), b(!neverEqual), true}
	}

	return Bounds{}
}

// ── Index dtype selection (Option B Slice 6 - vmax-driven upcast) ───────────

// IndexDtypeForBound returns the integer DType wide enough to hold any value
// representable by bound's interval. Returns Int32 when bound's vmax/vmin fit
// in int32, else Int64. When BoundsOf cannot prove a bound (Valid=false), the
// helper returns Int64 conservatively - favoring correctness over the i32
// fast path.
//
// This is the single source of truth for "is i32 enough for this index
// expression?" Backends consult it when selecting integer types for emitted
// loop variables, accumulators, and index arithmetic. SPEC §10 invariant:
// the decision lives here; backends are free to honor or downgrade it.
//
// WebGPU-specific edge case: WGSL has no int64; the WebGPU emitter calls this
// helper, emits an acknowledging comment when the result is Int64, and then
// renders i32 anyway. This mirrors tinygrad PR #8268's "the upcast becomes a
// no-op" observation for WebGPU.
func IndexDtypeForBound(bound uop.UOp) *uop.DType {
	b := BoundsOf(bound)
	if !b.Valid {
		return uop.Dtypes.Int64
	}
	if b.Min >= math.MinInt32 && b.Max <= math.MaxInt32 {
		return uop.Dtypes.Int32
	}
	return uop.Dtypes.Int64
}

// ── Canonicalization key ──────────────────────────────────────────────────────

// cmpUOp defines a stable total order on UOps for canonicalizing commutative
// operands. Returns negative if a < b, positive if a > b, zero if structurally
// equal. Mirrors tinygrad's UOp.tuplize comparison.
//
// Order: (op, dtype, arg, nsrc, src[0], src[1], …), with arena index as final
// tiebreak only for nodes that are structural twins (interning collapses them
// anyway). Depth-limited to 16; at the depth limit arena index is used directly.
func cmpUOp(a, b uop.UOp) int {
	return cmpUOpD(a, b, 16)
}

func cmpUOpD(a, b uop.UOp, depth int) int {
	if a == b {
		return 0
	}
	if depth == 0 {
		if a.Index() < b.Index() {
			return -1
		}
		if a.Index() > b.Index() {
			return 1
		}
		return 0
	}
	if a.Op() != b.Op() {
		if a.Op() < b.Op() {
			return -1
		}
		return 1
	}
	if c := uop.CmpDType(a.DType(), b.DType()); c != 0 {
		return c
	}
	if c := cmpAny(a.Arg(), b.Arg()); c != 0 {
		return c
	}
	if c := cmpAny(a.Tag(), b.Tag()); c != 0 {
		return c
	}
	if a.NSrc() != b.NSrc() {
		if a.NSrc() < b.NSrc() {
			return -1
		}
		return 1
	}
	for i := 0; i < a.NSrc(); i++ {
		if c := cmpUOpD(a.Src(i), b.Src(i), depth-1); c != 0 {
			return c
		}
	}
	if a.Index() < b.Index() {
		return -1
	}
	if a.Index() > b.Index() {
		return 1
	}
	return 0
}

// cmpAny imposes a total order on arg values of the same or different types.
// Type order: nil < bool < int64 < float64 < string.
func cmpAny(a, b any) int {
	ta, tb := typeTag(a), typeTag(b)
	if ta != tb {
		if ta < tb {
			return -1
		}
		return 1
	}
	switch av := a.(type) {
	case nil:
		return 0
	case bool:
		bv := b.(bool)
		if !av && bv {
			return -1
		}
		if av && !bv {
			return 1
		}
		return 0
	case int64:
		bv := b.(int64)
		if av < bv {
			return -1
		}
		if av > bv {
			return 1
		}
		return 0
	case float64:
		bv := b.(float64)
		aNaN, bNaN := math.IsNaN(av), math.IsNaN(bv)
		if aNaN || bNaN {
			if !aNaN {
				return -1
			}
			if !bNaN {
				return 1
			}
			return cmpUint64(math.Float64bits(av), math.Float64bits(bv))
		}
		if av < bv {
			return -1
		}
		if av > bv {
			return 1
		}
		return cmpUint64(math.Float64bits(av), math.Float64bits(bv))
	case string:
		bv := b.(string)
		return cmpStr(av, bv)
	case []int64:
		bv := b.([]int64)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpInt64(av[i], bv[i]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	case [][2]int64:
		bv := b.([][2]int64)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpInt64(av[i][0], bv[i][0]); c != 0 {
				return c
			}
			if c := cmpInt64(av[i][1], bv[i][1]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	case uop.ReduceArg:
		bv := b.(uop.ReduceArg)
		if av.Op != bv.Op {
			if av.Op < bv.Op {
				return -1
			}
			return 1
		}
		for i := 0; i < len(av.Axes) && i < len(bv.Axes); i++ {
			if c := cmpInt(av.Axes[i], bv.Axes[i]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av.Axes), len(bv.Axes))
	case uop.RangeArg:
		bv := b.(uop.RangeArg)
		if av.Type != bv.Type {
			if av.Type < bv.Type {
				return -1
			}
			return 1
		}
		return cmpInt(av.ID, bv.ID)
	case uop.BufferizeArg:
		bv := b.(uop.BufferizeArg)
		if !av.Removable && bv.Removable {
			return -1
		}
		if av.Removable && !bv.Removable {
			return 1
		}
		return 0
	case uop.Op:
		bv := b.(uop.Op)
		if av < bv {
			return -1
		}
		if av > bv {
			return 1
		}
		return 0
	case uop.KernelInfo:
		bv := b.(uop.KernelInfo)
		return cmpInt(av.NumParams, bv.NumParams)
	case uop.VarArg:
		bv := b.(uop.VarArg)
		return cmpStr(av.Name, bv.Name)
	case uop.ShapeSintArg:
		bv := b.(uop.ShapeSintArg)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpShapeDim(av[i], bv[i]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	case uop.PadSintArg:
		bv := b.(uop.PadSintArg)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpShapeDim(av[i][0], bv[i][0]); c != 0 {
				return c
			}
			if c := cmpShapeDim(av[i][1], bv[i][1]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	case uop.ShrinkSintArg:
		bv := b.(uop.ShrinkSintArg)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpShapeDim(av[i][0], bv[i][0]); c != 0 {
				return c
			}
			if c := cmpShapeDim(av[i][1], bv[i][1]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	case uop.BoundExprArg:
		bv := b.(uop.BoundExprArg)
		for i := 0; i < len(av) && i < len(bv); i++ {
			if c := cmpBoundDim(av[i], bv[i]); c != 0 {
				return c
			}
		}
		return cmpInt(len(av), len(bv))
	}
	return 0
}

func typeTag(a any) int {
	switch a.(type) {
	case nil:
		return 0
	case bool:
		return 1
	case int64:
		return 2
	case float64:
		return 3
	case string:
		return 4
	case []int64:
		return 5
	case [][2]int64:
		return 6
	case uop.ReduceArg:
		return 7
	case uop.RangeArg:
		return 8
	case uop.BufferizeArg:
		return 9
	case uop.Op:
		return 10
	case uop.KernelInfo:
		return 11
	case uop.VarArg:
		return 12
	case uop.ShapeSintArg:
		return 13
	case uop.PadSintArg:
		return 14
	case uop.ShrinkSintArg:
		return 15
	case uop.BoundExprArg:
		return 16
	}
	return 17
}

func addInt64Bounds(a, b int64) (int64, bool) {
	if (b > 0 && a > math.MaxInt64-b) || (b < 0 && a < math.MinInt64-b) {
		return 0, false
	}
	return a + b, true
}

func subInt64Bounds(a, b int64) (int64, bool) {
	if (b < 0 && a > math.MaxInt64+b) || (b > 0 && a < math.MinInt64+b) {
		return 0, false
	}
	return a - b, true
}

func cmpInt(a, b int) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func cmpInt64(a, b int64) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func cmpUint64(a, b uint64) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func cmpStr(a, b string) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func cmpShapeDim(a, b uop.ShapeDim) int {
	if !a.Sym && b.Sym {
		return -1
	}
	if a.Sym && !b.Sym {
		return 1
	}
	if !a.Sym {
		return cmpInt64(a.V, b.V)
	}
	if c := cmpStr(a.VarName, b.VarName); c != 0 {
		return c
	}
	return cmpInt64(a.Mul, b.Mul)
}

func cmpBoundDim(a, b uop.BoundDim) int {
	if !a.Sym && b.Sym {
		return -1
	}
	if a.Sym && !b.Sym {
		return 1
	}
	if !a.Sym {
		return cmpInt64(a.V, b.V)
	}
	for i := 0; i < len(a.Terms) && i < len(b.Terms); i++ {
		if c := cmpStr(a.Terms[i].VarName, b.Terms[i].VarName); c != 0 {
			return c
		}
		if c := cmpInt64(a.Terms[i].Mul, b.Terms[i].Mul); c != 0 {
			return c
		}
	}
	if c := cmpInt(len(a.Terms), len(b.Terms)); c != 0 {
		return c
	}
	return cmpInt64(a.Offset, b.Offset)
}
