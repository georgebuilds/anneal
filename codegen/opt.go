// opt.go - Opt seam: the four composable kernel transforms and their apply entry point.
//
// An Opt{Kind, Axis, Arg} describes one kernel transformation. ApplyOpt rewrites a
// kernel SINK-rooted AST before Lower/RenderWGSL. This is the only extension point for
// kernel-level performance work; the lowerer and renderer are never modified for tuning.
//
// Four composable transforms:
//   - OptLocal(axis, localSize): multi-dim @workgroup_size + 2D/3D dispatch. Also fixes
//     the WebGPU 65535 1D-dispatch limit by spreading workgroups across dimensions.
//   - OptTile(axis, TS): shared-memory tiling on a reduce axis - var<workgroup> tile
//     buffers, workgroupBarrier(), coalesced + branchless tile loads.
//   - OptUpcast(axis, factor): per-thread register-blocked micro-tile; rejects reduce
//     and Symbolic axes.
//   - OptVectorize(axis, W): vec4 inner-K, WGSL source-level vec4 packaging; W=4 only.
//     On Apple/Metal this lowers to 4 scalar loads, not a hardware SIMD instruction.
//
// Opts compose: call ApplyOpts with a sequence. BEAM search (beam.go) finds the best
// sequence automatically.

package codegen

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

// KernelHasTiledReduce reports whether sink contains at least one OpReduce
// tagged with "tile:" (set by OptTile). This is the prerequisite for the
// emitTiledReduce lowerer path that actually consumes AxisUpcast positions
// per (mr, nr) iteration. Without it, AxisUpcast lowering assigns the
// placeholder expression "0" and each thread silently writes only lane 0 of
// its factor-wide stripe.
//
// Used by applyUpcast (fail-loud assertion at opt-application time), by
// ActionSpace (pre-filter so BEAM's probe never triggers the assertion),
// and by spray-mode callers that need to apply OptUpcast across a kernel
// list containing non-matmul items.
func KernelHasTiledReduce(sink uop.UOp) bool {
	for _, u := range uop.TopoSort(sink) {
		if u.Op() != uop.OpReduce {
			continue
		}
		tag, ok := u.Tag().(string)
		if ok && strings.HasPrefix(tag, "tile:") {
			return true
		}
	}
	return false
}

// OptKind identifies the type of a kernel optimization.
type OptKind int

const (
	// OptIdentity returns the kernel AST unchanged.
	OptIdentity OptKind = iota
	// OptLocal splits an axis into workgroup and local dimensions.
	OptLocal
	// OptTile blocks a reduction axis and uses shared memory tiling.
	OptTile
	// OptUpcast splits a parallel (output) axis into outer + inner-unrolled
	// micro-tile stripes. Each thread covers `factor` sequential outputs in
	// that dim, enabling register blocking when composed with OptTile.
	OptUpcast
	// OptVectorize splits a parallel axis into outer + AxisVectorize(width) inner.
	// The inner dimension is emitted as SIMD vec4 operations in the lowerer.
	// Rejects AxisReduce and Symbolic axes. Only width=4 has a working lowerer.
	// Compose after OptTile+OptUpcast for the B3.7 register-blocking+vec4 pipeline.
	OptVectorize
	// OptVec4Load rebinds BOTH input params of an OptTile-tagged tilable-matmul
	// kernel as array<vec4<f32>> storage buffers and rewrites the shared-memory
	// tile fills in emitTiledReduce to whole-vec4 global loads (4 elements per
	// load - a genuine 128-bit `device float4*` load under the naga MSL
	// lowering, unlike OptVectorize's compute-only vec4 packaging). Axis and
	// Arg are unused. Compose after OptTile (any of the tile-only / +OptUpcast
	// / +OptVectorize stacks). Eligibility needs the kernel's buffer shapes, so
	// apply through ApplyOptBufs / ApplyOpts; bare ApplyOpt refuses.
	OptVec4Load
)

// Opt captures one kernel optimization: an op kind, an axis index, and an int arg.
type Opt struct {
	Kind OptKind
	Axis int
	Arg  int
}

// ApplyOpt applies an optimization to a kernel SINK-rooted AST.
//
// OptVec4Load is the one kind whose eligibility depends on buffer shapes
// (the real K/N extents are not recoverable from a post-OptTile AST, which
// only carries ceil(K/TS) and TS); without that information this entry point
// refuses it (returns sink unchanged). Use ApplyOptBufs or ApplyOpts.
func ApplyOpt(sink uop.UOp, opt Opt) uop.UOp {
	return ApplyOptBufs(sink, opt, nil)
}

// ApplyOptBufs applies an optimization to a kernel SINK-rooted AST, with the
// kernel's buffer table available for opts whose eligibility depends on
// buffer shapes/dtypes (OptVec4Load). For every other kind it behaves exactly
// like ApplyOpt.
func ApplyOptBufs(sink uop.UOp, opt Opt, bufs []schedule.Buffer) uop.UOp {
	switch opt.Kind {
	case OptIdentity:
		return sink
	case OptLocal:
		return applyLocalBufs(sink, opt.Axis, opt.Arg, bufs)
	case OptTile:
		return applyTileBufs(sink, opt.Axis, opt.Arg, bufs)
	case OptUpcast:
		return applyUpcast(sink, opt.Axis, opt.Arg)
	case OptVectorize:
		return applyVectorize(sink, opt.Axis, opt.Arg)
	case OptVec4Load:
		return applyVec4Load(sink, bufs)
	default:
		return sink
	}
}

type matmulAxis struct {
	ranges []uop.UOp
	size   int64
}

// collectMatmulOutputAxes groups END's parallel output ranges into logical
// dimensions (matching lowerSink's range grouping). Returns ok=false if any
// range is symbolic, degenerate (OpConst), or has an unexpected axis type.
func collectMatmulOutputAxes(end uop.UOp) ([]matmulAxis, bool) {
	var axes []matmulAxis
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() != uop.OpRange {
			// OpConst (size-1 degenerate axis) cannot be local-split for
			// emitTiledReduce's (mWgID, nWgID) dispatch layout.
			return nil, false
		}
		ra, ok := r.Arg().(uop.RangeArg)
		if !ok {
			return nil, false
		}
		if ra.Type == uop.AxisReduce {
			if uop.RangeIsSymbolic(r) {
				return nil, false
			}
			continue
		}
		if uop.RangeIsSymbolic(r) {
			return nil, false
		}
		sz := uop.RangeSize(r)
		if sz <= 0 {
			return nil, false
		}
		switch ra.Type {
		case uop.AxisLoop, uop.AxisWorkgroup:
			axes = append(axes, matmulAxis{ranges: []uop.UOp{r}, size: sz})
		case uop.AxisLocal:
			if len(axes) > 0 {
				prev := &axes[len(axes)-1]
				hasWg, hasLoc := false, false
				for _, pr := range prev.ranges {
					switch pr.Arg().(uop.RangeArg).Type {
					case uop.AxisWorkgroup:
						hasWg = true
					case uop.AxisLocal:
						hasLoc = true
					}
				}
				if hasWg && !hasLoc {
					prev.ranges = append(prev.ranges, r)
					prev.size *= sz
					continue
				}
			}
			axes = append(axes, matmulAxis{ranges: []uop.UOp{r}, size: sz})
		case uop.AxisUpcast, uop.AxisVectorize:
			if len(axes) == 0 {
				return nil, false
			}
			prev := &axes[len(axes)-1]
			prev.ranges = append(prev.ranges, r)
			prev.size *= sz
		default:
			return nil, false
		}
	}
	return axes, true
}

// bindAxisCoord assigns mixed-radix values for a logical axis's ranges so
// that the split expression reconstructs coord.
func bindAxisCoord(env map[uint32]int64, ranges []uop.UOp, coord int64) {
	rem := coord
	for i := len(ranges) - 1; i >= 0; i-- {
		sz := uop.RangeSize(ranges[i])
		env[ranges[i].Index()] = rem % sz
		rem /= sz
	}
}

// evalIndexExpr evaluates a pure affine/modular index UOp under env. Any
// unsupported op, unknown range, or division by zero reports ok=false.
func evalIndexExpr(u uop.UOp, env map[uint32]int64) (int64, bool) {
	if !u.Valid() {
		return 0, false
	}
	switch u.Op() {
	case uop.OpConst:
		v, ok := u.Arg().(int64)
		return v, ok
	case uop.OpRange:
		v, ok := env[u.Index()]
		return v, ok
	case uop.OpAdd:
		if u.NSrc() != 2 {
			return 0, false
		}
		a, okA := evalIndexExpr(u.Src(0), env)
		b, okB := evalIndexExpr(u.Src(1), env)
		if !okA || !okB {
			return 0, false
		}
		return a + b, true
	case uop.OpSub:
		if u.NSrc() != 2 {
			return 0, false
		}
		a, okA := evalIndexExpr(u.Src(0), env)
		b, okB := evalIndexExpr(u.Src(1), env)
		if !okA || !okB {
			return 0, false
		}
		return a - b, true
	case uop.OpMul:
		if u.NSrc() != 2 {
			return 0, false
		}
		a, okA := evalIndexExpr(u.Src(0), env)
		b, okB := evalIndexExpr(u.Src(1), env)
		if !okA || !okB {
			return 0, false
		}
		return a * b, true
	case uop.OpIDiv:
		if u.NSrc() != 2 {
			return 0, false
		}
		a, okA := evalIndexExpr(u.Src(0), env)
		b, okB := evalIndexExpr(u.Src(1), env)
		if !okA || !okB || b == 0 {
			return 0, false
		}
		return a / b, true
	case uop.OpMod:
		if u.NSrc() != 2 {
			return 0, false
		}
		a, okA := evalIndexExpr(u.Src(0), env)
		b, okB := evalIndexExpr(u.Src(1), env)
		if !okA || !okB || b == 0 {
			return 0, false
		}
		return a % b, true
	default:
		return 0, false
	}
}

// tilableMatmulReduce returns the kernel's terminal OpReduce when the kernel
// satisfies emitTiledReduce's exact contract: SINK -> END -> STORE(INDEX(param0,
// m, n), REDUCE(OpAdd, Mul(INDEX(paramA, m, k), INDEX(paramB, k, n)), rK))
// over concrete 2D non-transposed row-major operands with a single concrete
// reduce axis (or its 2-range post-OptTile split) and no indirect reads.
//
// When bufs is non-empty, buffer ranks and [M, K] @ [K, N] -> [M, N] extents
// are also verified against the kernel's buffer table.
//
// Two gates share this predicate:
//   - applyTileBufs: applicability (only this shape can be tiled);
//   - applyLocalBufs: whether a NON-DIVISIBLE local split is allowed - the
//     tiled-reduce lowerer masks every load and store by the real operand
//     extents, so LOCAL padding never leaks into memory there, while the
//     static store path indexes the output with the padded strides and has
//     no tail mask.
func tilableMatmulReduce(sink uop.UOp, bufs []schedule.Buffer) (uop.UOp, bool) {
	// NSrc guards keep this a pure structural predicate: synthetic or
	// malformed sinks (e.g. renderer unit tests build SINKs with no srcs)
	// report false instead of panicking on Src().
	if sink.Op() != uop.OpSink || sink.NSrc() != 1 {
		return uop.UOp{}, false
	}
	end := sink.Src(0)
	if end.Op() != uop.OpEnd || end.NSrc() < 1 {
		return uop.UOp{}, false
	}
	store := end.Src(0)
	if store.Op() != uop.OpStore || store.NSrc() != 2 {
		return uop.UOp{}, false
	}
	dstIdx := store.Src(0)
	if dstIdx.Op() != uop.OpIndex || dstIdx.NSrc() != 3 || dstIdx.Src(0).Op() != uop.OpParam {
		return uop.UOp{}, false
	}
	if dstParam, ok := dstIdx.Src(0).Arg().(int64); !ok || dstParam != 0 {
		return uop.UOp{}, false
	}
	reduce := store.Src(1)
	if reduce.Op() != uop.OpReduce || reduce.NSrc() < 2 {
		return uop.UOp{}, false
	}

	// emitTiledReduce zero-fills masked tile lanes, which is only an identity
	// for OpAdd reductions.
	accOp, ok := reduce.Arg().(uop.Op)
	if !ok || accOp != uop.OpAdd {
		return uop.UOp{}, false
	}

	// Untiled matmuls have 1 reduce axis (K); post-OptTile matmuls have 2
	// split reduce ranges (rk_outer, rk_inner). All must be concrete AxisReduce.
	_, _, isTile := tileTagParse(reduce.Tag())
	wantReduceRanges := 1
	if isTile {
		wantReduceRanges = 2
	}
	if reduce.NSrc()-1 != wantReduceRanges {
		return uop.UOp{}, false
	}
	kRanges := make([]uop.UOp, wantReduceRanges)
	kSize := int64(1)
	for i := 0; i < wantReduceRanges; i++ {
		r := reduce.Src(i + 1)
		if r.Op() != uop.OpRange || uop.RangeIsSymbolic(r) {
			return uop.UOp{}, false
		}
		ra, ok := r.Arg().(uop.RangeArg)
		if !ok || ra.Type != uop.AxisReduce {
			return uop.UOp{}, false
		}
		sz := uop.RangeSize(r)
		if sz <= 0 {
			return uop.UOp{}, false
		}
		kRanges[i] = r
		kSize *= sz
	}

	// The tiled-reduce lowerer only supports Mul(Index(paramA, m, k), Index(paramB, k, n))
	// with 2D input params and no indirect (OpGatherIdx) reads.
	body := reduce.Src(0)
	if body.Op() != uop.OpMul || body.NSrc() != 2 {
		return uop.UOp{}, false
	}
	idxA, idxB := body.Src(0), body.Src(1)
	if idxA.Op() != uop.OpIndex || idxB.Op() != uop.OpIndex ||
		idxA.NSrc() != 3 || idxB.NSrc() != 3 {
		return uop.UOp{}, false
	}
	if idxA.Src(0).Op() != uop.OpParam || idxB.Src(0).Op() != uop.OpParam {
		return uop.UOp{}, false
	}
	paramA64, okA := idxA.Src(0).Arg().(int64)
	paramB64, okB := idxB.Src(0).Arg().(int64)
	if !okA || !okB || paramA64 < 1 || paramB64 < 1 {
		return uop.UOp{}, false
	}
	if containsGatherIdx(idxA) || containsGatherIdx(idxB) {
		return uop.UOp{}, false
	}

	// Output loop space must have exactly 2 concrete parallel axes: M then N.
	outAxes, ok := collectMatmulOutputAxes(end)
	if !ok || len(outAxes) != 2 {
		return uop.UOp{}, false
	}
	mLim, nLim, kLim := outAxes[0].size, outAxes[1].size, kSize

	// When buffer metadata is present, verify concrete 2D shapes matching
	// [M, K] @ [K, N] -> [M, N].
	if len(bufs) > 0 {
		paramA, paramB := int(paramA64), int(paramB64)
		if paramA >= len(bufs) || paramB >= len(bufs) {
			return uop.UOp{}, false
		}
		outShape := bufs[0].Shape
		aShape := bufs[paramA].Shape
		bShape := bufs[paramB].Shape
		if len(outShape) != 2 || len(aShape) != 2 || len(bShape) != 2 {
			return uop.UOp{}, false
		}
		if outShape[0] <= 0 || outShape[1] <= 0 ||
			aShape[0] <= 0 || aShape[1] <= 0 ||
			bShape[0] <= 0 || bShape[1] <= 0 {
			return uop.UOp{}, false
		}
		if outShape[0] != aShape[0] || outShape[1] != bShape[1] || aShape[1] != bShape[0] {
			return uop.UOp{}, false
		}
		if aShape[0] > mLim || bShape[1] > nLim || aShape[1] > kLim {
			return uop.UOp{}, false
		}
		mLim, nLim, kLim = aShape[0], bShape[1], aShape[1]
	}

	// Verify exact non-transposed row-major indexing:
	//   idxA(m, k) == (m, k), idxB(k, n) == (k, n).
	// Testing unit basis steps and a combined point rejects transposed
	// operands (including square A @ B.T), swapped operands, offsets/flips,
	// and strided or broadcast index expressions.
	type coord struct{ m, n, k int64 }
	samples := []coord{{0, 0, 0}}
	if mLim > 1 {
		samples = append(samples, coord{1, 0, 0})
	}
	if nLim > 1 {
		samples = append(samples, coord{0, 1, 0})
	}
	if kLim > 1 {
		samples = append(samples, coord{0, 0, 1})
	}
	if mLim > 1 || nLim > 1 || kLim > 1 {
		m1, n1, k1 := int64(0), int64(0), int64(0)
		if mLim > 1 {
			m1 = 1
		}
		if nLim > 1 {
			n1 = 1
		}
		if kLim > 1 {
			k1 = 1
		}
		samples = append(samples, coord{m1, n1, k1})
	}
	if len(bufs) > 0 || (!isTile && len(outAxes[0].ranges) == 1 && len(outAxes[1].ranges) == 1) {
		samples = append(samples, coord{mLim - 1, nLim - 1, kLim - 1})
	}

	env := make(map[uint32]int64, len(outAxes[0].ranges)+len(outAxes[1].ranges)+len(kRanges))
	for _, s := range samples {
		bindAxisCoord(env, outAxes[0].ranges, s.m)
		bindAxisCoord(env, outAxes[1].ranges, s.n)
		bindAxisCoord(env, kRanges, s.k)

		am, ok2 := evalIndexExpr(idxA.Src(1), env)
		ak, ok3 := evalIndexExpr(idxA.Src(2), env)
		bk, ok4 := evalIndexExpr(idxB.Src(1), env)
		bn, ok5 := evalIndexExpr(idxB.Src(2), env)
		if !ok2 || !ok3 || !ok4 || !ok5 {
			return uop.UOp{}, false
		}
		if am != s.m || ak != s.k || bk != s.k || bn != s.n {
			return uop.UOp{}, false
		}
	}

	return reduce, true
}

// tileTagParse parses an OpReduce lowering tag of the form "tile:<TS>" or
// "tile:<TS>:vec4" (the latter set by OptVec4Load on top of OptTile's tag).
// Returns ok=false when tag is not a tile tag at all; panics on a malformed
// tile tag (a "tile:" prefix that doesn't parse) so a corrupted tag surfaces
// loudly instead of silently skipping the tiled lowering path.
func tileTagParse(tag any) (ts int, vec4 bool, ok bool) {
	s, isStr := tag.(string)
	if !isStr || !strings.HasPrefix(s, "tile:") {
		return 0, false, false
	}
	rest := strings.TrimPrefix(s, "tile:")
	if v, found := strings.CutSuffix(rest, vec4LoadTagSuffix); found {
		rest = v
		vec4 = true
	}
	n, err := strconv.Atoi(rest)
	if err != nil {
		panic(fmt.Sprintf("codegen: malformed tile tag %q: %v", s, err))
	}
	return n, vec4, true
}

// vec4LoadTagSuffix marks an OptTile-tagged reduce whose input params are
// vec4-bound (OptVec4Load applied). Appended to the "tile:<TS>" tag so
// KernelHasTiledReduce's "tile:" prefix check - and therefore OptUpcast /
// OptVectorize composability - is unaffected.
const vec4LoadTagSuffix = ":vec4"

// applyVec4Load implements OptVec4Load: re-tags the kernel's tiled reduce as
// "tile:<TS>:vec4" so the lowerer emits whole-vec4 tile fills and the
// renderer binds both input params as array<vec4<f32>>.
//
// Eligibility (ALL must hold; anything else refuses by returning sink
// unchanged - the applyTile inapplicability convention, which ActionSpace's
// no-op filter and spray-mode callers treat as "skip this kernel"):
//
//  1. tilableMatmulReduce shape (terminal Mul(Index, Index) reduce, no
//     indirect reads).
//  2. OptTile already applied (the reduce carries a "tile:<TS>" tag) and
//     OptVec4Load not already applied (no ":vec4" suffix - idempotent).
//  3. TS % 4 == 0 - vec4 column bases inside a tile stay 4-aligned.
//  4. No symbolic ranges in END or the reduce, and no symbolic dims in either
//     input param's shape (Shape[i] == 0 sentinel).
//  5. Both input params pass vec4LoadParamEligible (f32 non-image 2-D with
//     4-aligned stride-1 extent). BOTH-or-nothing for v1: a kernel where only
//     one operand is 4-aligned (e.g. K=17, N=64) refuses entirely.
//
// Alignment consequence the lowerer relies on: with the stride-1 extent E ≡ 0
// (mod 4) and every loaded column base ≡ 0 (mod 4), a vec4 slot is either
// fully in-range or fully out-of-range in the column dimension - one
// slot-granular select per load fully replaces the scalar path's per-element
// masks (no partial slots can exist).
//
// Tag-only rebuild correctness: the uop arena interns the tag (hashNode mixes
// node.tag), so the re-tagged reduce is a NEW node and the rebuilt sink's
// index differs from the input's - the ActionSpace no-op filter sees a real
// transform.
func applyVec4Load(sink uop.UOp, bufs []schedule.Buffer) uop.UOp {
	reduce, ok := tilableMatmulReduce(sink, bufs)
	if !ok {
		return sink
	}
	ts, vec4, isTile := tileTagParse(reduce.Tag())
	if !isTile || vec4 || ts%4 != 0 {
		return sink
	}
	end := sink.Src(0)
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() == uop.OpRange && uop.RangeIsSymbolic(r) {
			return sink
		}
	}
	for i := 1; i < reduce.NSrc(); i++ {
		r := reduce.Src(i)
		if r.Op() == uop.OpRange && uop.RangeIsSymbolic(r) {
			return sink
		}
	}
	body := reduce.Src(0)
	for _, idx := range []uop.UOp{body.Src(0), body.Src(1)} {
		paramIdx := int(idx.Src(0).Arg().(int64))
		if !vec4LoadParamEligible(paramIdx, bufs) {
			return sink
		}
	}

	arena := sink.Arena()
	srcs := make([]uop.UOp, reduce.NSrc())
	for i := range srcs {
		srcs[i] = reduce.Src(i)
	}
	newReduce := arena.New(uop.OpReduce, reduce.DType(), srcs, reduce.Arg(),
		fmt.Sprintf("tile:%d%s", ts, vec4LoadTagSuffix))
	store := end.Src(0)
	newStore := arena.New(uop.OpStore, store.DType(), []uop.UOp{store.Src(0), newReduce}, store.Arg(), store.Tag())
	newEndSrcs := make([]uop.UOp, end.NSrc())
	newEndSrcs[0] = newStore
	for i := 1; i < end.NSrc(); i++ {
		newEndSrcs[i] = end.Src(i)
	}
	newEnd := arena.New(uop.OpEnd, end.DType(), newEndSrcs, end.Arg(), end.Tag())
	return arena.New(uop.OpSink, sink.DType(), []uop.UOp{newEnd}, sink.Arg(), sink.Tag())
}

// vec4LoadParamEligible reports whether the paramIdx-th kernel buffer can be
// bound as array<vec4<f32>>:
//
//   - an input (paramIdx >= 1 - the output store stays scalar in v1);
//   - dtype scalar Float32, not image storage (image dtypes already bind
//     vec4 with their own lane-select load path), not symbolic;
//   - 2-D shape (the tiled-reduce lowerer's operand layout) with the
//     stride-1 extent Shape[1] ≡ 0 (mod 4);
//   - total element count ≡ 0 (mod 4), so the f32 buffer's byte size is a
//     multiple of 16 and the array<vec4<f32>> binding view is exactly
//     Size/4 slots. (Implied by Shape[1] % 4 == 0 for a 2-D buffer, but
//     checked explicitly - it is the binding-validity invariant. Probed
//     empirically: gogpu/wgpu's Metal HAL does NOT reject a vec4 binding
//     over a non-multiple-of-16 buffer, naga's clamped bounds checks are
//     the only guard - so eligibility, not the runtime, is what keeps reads
//     inside floor(n/4) slots.)
func vec4LoadParamEligible(paramIdx int, bufs []schedule.Buffer) bool {
	if paramIdx < 1 || paramIdx >= len(bufs) {
		return false
	}
	buf := bufs[paramIdx]
	if buf.DType == nil || buf.DType.IsImage() || buf.DType.Scalar() != uop.Dtypes.Float32 {
		return false
	}
	if len(buf.Shape) != 2 {
		return false
	}
	for _, s := range buf.Shape {
		if s <= 0 { // 0 is the symbolic-dim sentinel
			return false
		}
	}
	return buf.Shape[1]%4 == 0 && buf.Size%4 == 0
}

// Vec4LoadParams returns the set of param indices that must bind as
// array<vec4<f32>> because OptVec4Load tagged the kernel's tiled reduce.
// Returns nil for any kernel without a ":vec4"-tagged tilable reduce. This is
// the single derivation point shared by the renderer (binding emission in
// wgsl.go) and tests; the lowerer reads the same tag via tileTagParse.
func Vec4LoadParams(sink uop.UOp) map[int]bool {
	if !sink.Valid() {
		return nil
	}
	reduce, ok := tilableMatmulReduce(sink, nil)
	if !ok {
		return nil
	}
	if _, vec4, isTile := tileTagParse(reduce.Tag()); !isTile || !vec4 {
		return nil
	}
	body := reduce.Src(0)
	return map[int]bool{
		int(body.Src(0).Src(0).Arg().(int64)): true,
		int(body.Src(1).Src(0).Arg().(int64)): true,
	}
}

// localSplitDivides reports whether OptLocal(axisIdx, localSize) on sink
// targets a concrete AxisLoop range whose extent localSize divides. Used by
// ActionSpace to pre-filter BEAM's OptLocal proposals: a non-divisible split
// is either refused by applyLocal (non-tilable kernels - the probe would
// no-op anyway) or, on tilable-matmul kernels, only correct when a later
// OptTile routes the kernel through the masked tiled-store path - a
// composition BEAM cannot guarantee, so it never proposes the padding split.
// Returns false when the axisIdx-th AxisLoop range is missing or symbolic
// (the symbolic bound cannot be divisibility-checked at search time).
func localSplitDivides(sink uop.UOp, axisIdx int, localSize int) bool {
	if sink.Op() != uop.OpSink || localSize <= 0 {
		return false
	}
	end := sink.Src(0)
	if end.Op() != uop.OpEnd {
		return false
	}
	currIdx := 0
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() != uop.OpRange {
			continue
		}
		if r.Arg().(uop.RangeArg).Type != uop.AxisLoop {
			continue
		}
		if currIdx == axisIdx {
			if uop.RangeIsSymbolic(r) {
				return false
			}
			return uop.RangeSize(r)%int64(localSize) == 0
		}
		currIdx++
	}
	return false
}

func applyLocal(sink uop.UOp, axisIdx int, localSize int) uop.UOp {
	return applyLocalBufs(sink, axisIdx, localSize, nil)
}

func applyLocalBufs(sink uop.UOp, axisIdx int, localSize int, bufs []schedule.Buffer) uop.UOp {
	if sink.Op() != uop.OpSink {
		return sink
	}
	arena := sink.Arena()
	end := sink.Src(0)
	if end.Op() != uop.OpEnd {
		return sink
	}

	// Find the target AxisLoop range
	var targetRange uop.UOp
	var targetIdx int
	currIdx := 0
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() == uop.OpRange {
			ra := r.Arg().(uop.RangeArg)
			if ra.Type == uop.AxisLoop {
				if currIdx == axisIdx {
					targetRange = r
					targetIdx = i
					break
				}
				currIdx++
			}
		}
	}

	if !targetRange.Valid() {
		return sink
	}

	ra := targetRange.Arg().(uop.RangeArg)
	L := int64(localSize)

	// Divisibility gate: a non-divisible split pads the iteration space
	// (W = ceil(S/L), W*L > S). The static store path indexes the output
	// with the padded strides and has no tail mask, so the kernel would
	// scatter values into a wrong layout. The only lowering that masks the
	// padding is the tiled-reduce path (emitTiledReduce bounds every load
	// and store by the real operand extents), so the non-divisible split is
	// allowed exactly when the kernel has the tilable Mul(Index, Index)
	// reduce shape OptTile accepts - the sanctioned OptLocal→OptTile
	// composition. Everything else refuses by returning sink unchanged, the
	// same inapplicability signal applyTile uses; ActionSpace's no-op filter
	// and spray-mode callers already treat that as "skip this kernel".
	// Symbolic bounds cannot be checked here; the L∤m constraint for sym
	// kernels remains documented in multidim_dispatch_local_test.go.
	if !uop.RangeIsSymbolic(targetRange) {
		if S := uop.RangeSize(targetRange); S%L != 0 {
			if _, ok := tilableMatmulReduce(sink, bufs); !ok {
				return sink
			}
		}
	}

	// Find max existing Range ID to pick unique ones for the new ranges
	maxID := -1
	for i := 0; i < arena.Len(); i++ {
		u := arena.At(uint32(i))
		if u.Op() == uop.OpRange {
			rid := u.Arg().(uop.RangeArg).ID
			if rid > maxID {
				maxID = rid
			}
		}
	}

	// Create new ranges. We reuse the original ID for the workgroup part.
	// Static path: workgroup bound is the concrete int64 ceil(S/L).
	// Symbolic path: workgroup bound is the UOp expression (boundUOp + (L-1)) IDiv L,
	// which boundExprFromUOp turns into a dispatch-time-evaluable BoundExpr.
	var wBoundUOp uop.UOp
	if uop.RangeIsSymbolic(targetRange) {
		boundUOp := targetRange.Src(0)
		lMinusOne := arena.New(uop.OpConst, uop.Dtypes.Index, nil, L-1, nil)
		sumNode := arena.New(uop.OpAdd, uop.Dtypes.Index, []uop.UOp{boundUOp, lMinusOne}, nil, nil)
		lConstForDiv := arena.New(uop.OpConst, uop.Dtypes.Index, nil, L, nil)
		wBoundUOp = arena.New(uop.OpIDiv, uop.Dtypes.Index, []uop.UOp{sumNode, lConstForDiv}, nil, nil)
	} else {
		S := uop.RangeSize(targetRange)
		W := (S + L - 1) / L
		wBoundUOp = arena.New(uop.OpConst, uop.Dtypes.Index, nil, W, nil)
	}
	rwg := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{wBoundUOp}, uop.RangeArg{
		ID:   ra.ID,
		Type: uop.AxisWorkgroup,
	}, nil)

	lBoundConst := arena.New(uop.OpConst, uop.Dtypes.Index, nil, L, nil)
	rloc := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{lBoundConst}, uop.RangeArg{
		ID:   maxID + 1,
		Type: uop.AxisLocal,
	}, nil)

	// Build the replacement expression: (rwg * L) + rloc
	lConst := arena.New(uop.OpConst, uop.Dtypes.Index, nil, L, nil)
	mul := arena.New(uop.OpMul, uop.Dtypes.Index, []uop.UOp{rwg, lConst}, nil, nil)
	add := arena.New(uop.OpAdd, uop.Dtypes.Index, []uop.UOp{mul, rloc}, nil, nil)

	// Rewrite the body (store.src[1])
	store := end.Src(0)
	cache := make(map[uint32]uop.UOp)
	newBody := rewriteBody(store.Src(1), targetRange, add, cache)

	// Rebuild STORE
	newStore := arena.New(uop.OpStore, store.DType(), []uop.UOp{store.Src(0), newBody}, store.Arg(), store.Tag())

	// Rebuild END with new range list
	newEndSrcs := make([]uop.UOp, end.NSrc()+1)
	newEndSrcs[0] = newStore
	dest := 1
	for i := 1; i < end.NSrc(); i++ {
		if i == targetIdx {
			newEndSrcs[dest] = rwg
			newEndSrcs[dest+1] = rloc
			dest += 2
		} else {
			newEndSrcs[dest] = end.Src(i)
			dest++
		}
	}
	newEnd := arena.New(uop.OpEnd, end.DType(), newEndSrcs, end.Arg(), end.Tag())

	// Rebuild SINK
	return arena.New(uop.OpSink, sink.DType(), []uop.UOp{newEnd}, sink.Arg(), sink.Tag())
}

func rewriteBody(u, old, new uop.UOp, cache map[uint32]uop.UOp) uop.UOp {
	if u == old {
		return new
	}
	if u.NSrc() == 0 {
		return u
	}
	if r, ok := cache[u.Index()]; ok {
		return r
	}

	changed := false
	srcs := make([]uop.UOp, u.NSrc())
	for i := 0; i < u.NSrc(); i++ {
		srcs[i] = rewriteBody(u.Src(i), old, new, cache)
		if srcs[i] != u.Src(i) {
			changed = true
		}
	}

	if !changed {
		cache[u.Index()] = u
		return u
	}

	res := u.Arena().New(u.Op(), u.DType(), srcs, u.Arg(), u.Tag())
	cache[u.Index()] = res
	return res
}

// containsGatherIdx reports whether the UOp subgraph rooted at u contains an
// OpGatherIdx node. Used by applyTile to skip tiling on reduce bodies whose
// index operands transitively read through an indirect index; the tiled
// lowerer assumes affine OpIndex chains and cannot hoist a gather load into
// a coalesced workgroup-tile copy.
//
// Uses a per-call seen map (kept local; applyTile is called per (axis, tile)
// candidate, not in a hot loop). For each (axis, tile) we walk both Mul
// operand subgraphs, which are small relative to the full kernel.
func containsGatherIdx(u uop.UOp) bool {
	seen := make(map[uint32]bool)
	var walk func(n uop.UOp) bool
	walk = func(n uop.UOp) bool {
		if !n.Valid() {
			return false
		}
		idx := n.Index()
		if seen[idx] {
			return false
		}
		seen[idx] = true
		if n.Op() == uop.OpGatherIdx {
			return true
		}
		for i := 0; i < n.NSrc(); i++ {
			if walk(n.Src(i)) {
				return true
			}
		}
		return false
	}
	return walk(u)
}

func applyTile(sink uop.UOp, axisIdx int, tileSize int) uop.UOp {
	return applyTileBufs(sink, axisIdx, tileSize, nil)
}

func applyTileBufs(sink uop.UOp, axisIdx int, tileSize int, bufs []schedule.Buffer) uop.UOp {
	if tileSize <= 0 {
		return sink
	}
	// Applicability gate (shared with applyLocalBufs's non-divisible escape
	// valve): only concrete 2D non-transposed row-major OpAdd matmuls without
	// indirect indices can be tiled. Return sink unchanged for anything else so
	// the no-op filter in ActionSpace correctly excludes it from the beam search
	// and the kernel stays correct under the elementwise lowering path.
	reduce, ok := tilableMatmulReduce(sink, bufs)
	if !ok {
		return sink
	}
	if _, _, isTile := tileTagParse(reduce.Tag()); isTile {
		return sink
	}
	arena := sink.Arena()
	end := sink.Src(0)
	store := end.Src(0)

	if axisIdx < 0 || axisIdx >= reduce.NSrc()-1 {
		return sink
	}

	targetRange := reduce.Src(axisIdx + 1)
	ra := targetRange.Arg().(uop.RangeArg)
	if uop.RangeIsSymbolic(targetRange) {
		return sink
	}

	TS := int64(tileSize)
	S := uop.RangeSize(targetRange)
	W := (S + TS - 1) / TS

	maxID := -1
	for i := 0; i < arena.Len(); i++ {
		u := arena.At(uint32(i))
		if u.Op() == uop.OpRange {
			rid := u.Arg().(uop.RangeArg).ID
			if rid > maxID {
				maxID = rid
			}
		}
	}

	// Split K into k_outer (AxisLoop/Reduce) and k_inner (AxisLoop/Reduce).
	// We use AxisReduce for both to signal sequential accumulation.
	wBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, W, nil)
	rk_outer := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{wBound}, uop.RangeArg{
		ID:   ra.ID,
		Type: uop.AxisReduce,
	}, nil)

	tsBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, TS, nil)
	rk_inner := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{tsBound}, uop.RangeArg{
		ID:   maxID + 1,
		Type: uop.AxisReduce,
	}, nil)

	tsConst := arena.New(uop.OpConst, uop.Dtypes.Index, nil, TS, nil)
	mul := arena.New(uop.OpMul, uop.Dtypes.Index, []uop.UOp{rk_outer, tsConst}, nil, nil)
	add := arena.New(uop.OpAdd, uop.Dtypes.Index, []uop.UOp{mul, rk_inner}, nil, nil)

	cache := make(map[uint32]uop.UOp)
	newBody := rewriteBody(reduce.Src(0), targetRange, add, cache)

	newReduceSrcs := make([]uop.UOp, reduce.NSrc()+1)
	newReduceSrcs[0] = newBody
	dest := 1
	for i := 1; i < reduce.NSrc(); i++ {
		if i == axisIdx+1 {
			newReduceSrcs[dest] = rk_outer
			newReduceSrcs[dest+1] = rk_inner
			dest += 2
		} else {
			newReduceSrcs[dest] = reduce.Src(i)
			dest++
		}
	}

	newReduce := arena.New(uop.OpReduce, reduce.DType(), newReduceSrcs, reduce.Arg(), fmt.Sprintf("tile:%d", tileSize))

	newStore := arena.New(uop.OpStore, store.DType(), []uop.UOp{store.Src(0), newReduce}, store.Arg(), store.Tag())

	// We also need to add the new range to the END node so Lower can find it.
	newEndSrcs := make([]uop.UOp, end.NSrc()+1)
	newEndSrcs[0] = newStore
	for i := 1; i < end.NSrc(); i++ {
		newEndSrcs[i] = end.Src(i)
	}
	newEndSrcs[end.NSrc()] = rk_inner
	newEnd := arena.New(uop.OpEnd, end.DType(), newEndSrcs, end.Arg(), end.Tag())

	return arena.New(uop.OpSink, sink.DType(), []uop.UOp{newEnd}, sink.Arg(), sink.Tag())
}

// applyUpcast splits the axisIdx-th eligible END-level parallel range (AxisWorkgroup,
// AxisLoop, or AxisLocal - whichever appears first, in END order, that does NOT
// already have an immediately-following AxisUpcast partner) into:
//   - outer range of size N/factor, keeping the original AxisType and ID
//   - inner range of size factor, with AxisType=AxisUpcast and a fresh ID
//
// The inner range is unrolled at lower time; each thread owns a factor-wide
// stripe in that dim. Reject AxisReduce targets (B3 invariant: reduce axes
// never become per-thread unrolled output stripes) and Symbolic ranges.
func applyUpcast(sink uop.UOp, axisIdx int, factor int) uop.UOp {
	if sink.Op() != uop.OpSink {
		return sink
	}
	if factor <= 1 {
		return sink
	}
	arena := sink.Arena()
	end := sink.Src(0)
	if end.Op() != uop.OpEnd {
		return sink
	}

	// Walk END.src[1:] looking for the axisIdx-th eligible parallel range.
	// Eligible = AxisLoop|AxisWorkgroup|AxisLocal AND the next sibling is NOT
	// AxisUpcast (so we skip already-upcasted axes).
	var targetRange uop.UOp
	var targetIdx int
	currIdx := 0
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() != uop.OpRange {
			continue
		}
		ra := r.Arg().(uop.RangeArg)
		if ra.Type == uop.AxisReduce || ra.Type == uop.AxisUpcast {
			continue
		}
		if ra.Type != uop.AxisLoop && ra.Type != uop.AxisWorkgroup && ra.Type != uop.AxisLocal {
			continue
		}
		// Skip if already has an AxisUpcast partner immediately following.
		if i+1 < end.NSrc() {
			nxt := end.Src(i + 1)
			if nxt.Op() == uop.OpRange {
				nra := nxt.Arg().(uop.RangeArg)
				if nra.Type == uop.AxisUpcast {
					continue
				}
			}
		}
		if currIdx == axisIdx {
			targetRange = r
			targetIdx = i
			break
		}
		currIdx++
	}

	if !targetRange.Valid() {
		return sink
	}

	ra := targetRange.Arg().(uop.RangeArg)
	if uop.RangeIsSymbolic(targetRange) {
		return sink
	}

	// Fail-loud guard: AxisUpcast lowering outside emitTiledReduce assigns the
	// upcast range the placeholder expression "0", so each thread silently
	// writes only lane 0 of its factor-wide stripe. emitTiledReduce only runs
	// when the kernel's OpReduce carries a "tile:" tag (set by OptTile). If
	// we're about to mutate a kernel that lacks that prerequisite, refuse
	// rather than producing silently-wrong outputs at runtime.
	//
	// ActionSpace pre-filters this case so BEAM never reaches the panic;
	// callers via direct ApplyOpt/ApplyOpts compose OptTile before OptUpcast.
	if !KernelHasTiledReduce(sink) {
		panic(fmt.Sprintf(
			"codegen: OptUpcast(axis=%d, factor=%d): kernel lacks an OptTile-tagged OpReduce; "+
				"AxisUpcast lowering outside emitTiledReduce silently drops lanes. "+
				"Compose OptTile before OptUpcast, or skip OptUpcast on this kernel.",
			axisIdx, factor))
	}

	F := int64(factor)
	S := uop.RangeSize(targetRange)
	W := (S + F - 1) / F

	// Find max existing Range ID to pick a unique one for the inner range.
	maxID := -1
	for i := 0; i < arena.Len(); i++ {
		u := arena.At(uint32(i))
		if u.Op() == uop.OpRange {
			rid := u.Arg().(uop.RangeArg).ID
			if rid > maxID {
				maxID = rid
			}
		}
	}

	// Outer keeps original ID and Type; inner is fresh AxisUpcast.
	wBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, W, nil)
	rOuter := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{wBound}, uop.RangeArg{
		ID:   ra.ID,
		Type: ra.Type,
	}, nil)
	fBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, F, nil)
	rInner := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{fBound}, uop.RangeArg{
		ID:   maxID + 1,
		Type: uop.AxisUpcast,
	}, nil)

	// Substitute body's references: oldRange → (rOuter * factor) + rInner.
	fConst := arena.New(uop.OpConst, uop.Dtypes.Index, nil, F, nil)
	mul := arena.New(uop.OpMul, uop.Dtypes.Index, []uop.UOp{rOuter, fConst}, nil, nil)
	add := arena.New(uop.OpAdd, uop.Dtypes.Index, []uop.UOp{mul, rInner}, nil, nil)

	store := end.Src(0)
	cache := make(map[uint32]uop.UOp)
	newBody := rewriteBody(store.Src(1), targetRange, add, cache)
	newStore := arena.New(uop.OpStore, store.DType(), []uop.UOp{store.Src(0), newBody}, store.Arg(), store.Tag())

	// Insert rInner immediately after rOuter in END's range list.
	newEndSrcs := make([]uop.UOp, end.NSrc()+1)
	newEndSrcs[0] = newStore
	dest := 1
	for i := 1; i < end.NSrc(); i++ {
		if i == targetIdx {
			newEndSrcs[dest] = rOuter
			newEndSrcs[dest+1] = rInner
			dest += 2
		} else {
			newEndSrcs[dest] = end.Src(i)
			dest++
		}
	}
	newEnd := arena.New(uop.OpEnd, end.DType(), newEndSrcs, end.Arg(), end.Tag())
	return arena.New(uop.OpSink, sink.DType(), []uop.UOp{newEnd}, sink.Arg(), sink.Tag())
}

// applyVectorize splits the axisIdx-th eligible END-level parallel range into:
//   - outer range of size ceil(N/width), keeping the original AxisType and ID
//   - inner range of size width, with AxisType=AxisVectorize and a fresh ID
//
// Eligibility rules (same guard as applyUpcast):
//   - AxisLoop | AxisWorkgroup | AxisLocal only; AxisReduce and AxisUpcast rejected.
//   - The range must NOT already have an AxisUpcast or AxisVectorize partner
//     immediately following it.
//   - Symbolic ranges are rejected.
//
// The body is rewritten: oldRange → (outer * width) + inner.
// The inner (AxisVectorize) range is added to END.src[] immediately after the outer.
//
// Boundary: if N is not divisible by width, outer size = ceil(N/width). The lowerer
// emits per-component scalar guard checks for out-of-range elements. The outer range's
// effective bound extends to cover the padded tile; guards prevent OOB memory access.
func applyVectorize(sink uop.UOp, axisIdx int, width int) uop.UOp {
	if sink.Op() != uop.OpSink {
		return sink
	}
	if width <= 1 {
		return sink
	}
	arena := sink.Arena()
	end := sink.Src(0)
	if end.Op() != uop.OpEnd {
		return sink
	}

	var targetRange uop.UOp
	var targetIdx int
	currIdx := 0
	for i := 1; i < end.NSrc(); i++ {
		r := end.Src(i)
		if r.Op() != uop.OpRange {
			continue
		}
		ra := r.Arg().(uop.RangeArg)
		// Reject reduce and upcast axes.
		if ra.Type == uop.AxisReduce || ra.Type == uop.AxisUpcast || ra.Type == uop.AxisVectorize {
			continue
		}
		if ra.Type != uop.AxisLoop && ra.Type != uop.AxisWorkgroup && ra.Type != uop.AxisLocal {
			continue
		}
		// Skip if already has an AxisUpcast or AxisVectorize partner immediately after.
		if i+1 < end.NSrc() {
			nxt := end.Src(i + 1)
			if nxt.Op() == uop.OpRange {
				nra := nxt.Arg().(uop.RangeArg)
				if nra.Type == uop.AxisUpcast || nra.Type == uop.AxisVectorize {
					continue
				}
			}
		}
		if currIdx == axisIdx {
			targetRange = r
			targetIdx = i
			break
		}
		currIdx++
	}

	if !targetRange.Valid() {
		return sink
	}
	ra := targetRange.Arg().(uop.RangeArg)
	if uop.RangeIsSymbolic(targetRange) {
		return sink
	}

	// Fail-loud guard: AxisVectorize lowering relies on the vecTileActive
	// machinery set inside emitTiledReduce. Without an OptTile-tagged
	// OpReduce, the WGSL store path for an AxisVectorize range silently
	// loses 3 of the 4 lanes (vec4 packaging falls through the placeholder
	// "0" expression). Mirrors the OptUpcast guard in applyUpcast; same
	// predicate, same composition requirement.
	if !KernelHasTiledReduce(sink) {
		panic(fmt.Sprintf(
			"codegen: OptVectorize(axis=%d, width=%d): kernel lacks an OptTile-tagged OpReduce; "+
				"AxisVectorize lowering outside emitTiledReduce silently drops lanes. "+
				"Compose OptTile (and typically OptUpcast) before OptVectorize, or skip OptVectorize on this kernel.",
			axisIdx, width))
	}

	W := int64(width)
	S := uop.RangeSize(targetRange)
	outer := (S + W - 1) / W

	maxID := -1
	for i := 0; i < arena.Len(); i++ {
		u := arena.At(uint32(i))
		if u.Op() == uop.OpRange {
			rid := u.Arg().(uop.RangeArg).ID
			if rid > maxID {
				maxID = rid
			}
		}
	}

	outerBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, outer, nil)
	rOuter := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{outerBound}, uop.RangeArg{
		ID:   ra.ID,
		Type: ra.Type,
	}, nil)
	wBound := arena.New(uop.OpConst, uop.Dtypes.Index, nil, W, nil)
	rInner := arena.New(uop.OpRange, uop.Dtypes.Index, []uop.UOp{wBound}, uop.RangeArg{
		ID:   maxID + 1,
		Type: uop.AxisVectorize,
	}, nil)

	wConst := arena.New(uop.OpConst, uop.Dtypes.Index, nil, W, nil)
	mul := arena.New(uop.OpMul, uop.Dtypes.Index, []uop.UOp{rOuter, wConst}, nil, nil)
	add := arena.New(uop.OpAdd, uop.Dtypes.Index, []uop.UOp{mul, rInner}, nil, nil)

	store := end.Src(0)
	cache := make(map[uint32]uop.UOp)
	newBody := rewriteBody(store.Src(1), targetRange, add, cache)
	newStore := arena.New(uop.OpStore, store.DType(), []uop.UOp{store.Src(0), newBody}, store.Arg(), store.Tag())

	newEndSrcs := make([]uop.UOp, end.NSrc()+1)
	newEndSrcs[0] = newStore
	dest := 1
	for i := 1; i < end.NSrc(); i++ {
		if i == targetIdx {
			newEndSrcs[dest] = rOuter
			newEndSrcs[dest+1] = rInner
			dest += 2
		} else {
			newEndSrcs[dest] = end.Src(i)
			dest++
		}
	}
	newEnd := arena.New(uop.OpEnd, end.DType(), newEndSrcs, end.Arg(), end.Tag())
	return arena.New(uop.OpSink, sink.DType(), []uop.UOp{newEnd}, sink.Arg(), sink.Tag())
}

// ApplyOpts applies a sequence of optimizations to a kernel's AST. When any
// opt changes the AST, the item's pre-rendered WGSL and the other
// render-derived fields are invalidated (via ExecItem.SetAst) so executors
// re-render from the opted AST instead of running the stale schedule-cache
// pre-render; an all-no-op sequence keeps the cached render intact.
func ApplyOpts(item schedule.ExecItem, opts []Opt) schedule.ExecItem {
	if !item.Ast.Valid() {
		return item
	}
	ast := item.Ast
	for _, opt := range opts {
		ast = ApplyOptBufs(ast, opt, item.Bufs)
	}
	item.SetAst(ast)
	return item
}
