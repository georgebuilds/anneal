package codegen

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

func init() {
	// Wire the WGSL renderer into the schedule cache so cacheStore can pre-render
	// and zero Ast, releasing the arena reference before storing.
	schedule.WGSLRenderFunc = RenderWGSL
}

// kernelUsesF16 reports whether any buffer in the kernel has an f16 element type.
func kernelUsesF16(item schedule.ExecItem) bool {
	for _, buf := range item.Bufs {
		if buf.DType != nil && buf.DType.Scalar() == uop.Dtypes.Float16 {
			return true
		}
	}
	return false
}

// outputStoreScalar returns the scalar dtype of the kernel's written buffer
// (data0), or nil. Only data0 is written by InstrStore, so the output buffer
// alone determines which narrowing prelude (bf16 / fp8) the kernel needs;
// gating on it keeps kernels that don't store a narrow dtype slim.
func outputStoreScalar(item schedule.ExecItem) *uop.DType {
	if len(item.Bufs) == 0 || item.Bufs[0].DType == nil {
		return nil
	}
	return item.Bufs[0].DType.Scalar()
}

// bf16RTNEPrelude is the WGSL helper that narrows an f32 to bf16 storage bits
// (bf16 occupies the upper 16 bits of a u32 storage word; the low 16 are 0)
// using round-to-nearest-even. Mirrors uop.Float32ToBFloat16 and PyTorch's
// c10::detail::round_to_nearest_even. The NaN guard returns canonical qNaN
// in the storage layout (0x7FC00000 = qNaN bf16 bits 0x7FC0 in the upper
// 16). The bias formula ((u>>16)&1)+0x7FFF rounds halfways to even.
const bf16RTNEPrelude = `fn _bf16_rtne_bits(x: f32) -> u32 {
  if (x != x) { return 0x7FC00000u; }
  let u = bitcast<u32>(x);
  let bias = ((u >> 16u) & 1u) + 0x7FFFu;
  return (u + bias) & 0xFFFF0000u;
}
`

// fp8E4M3RTNEPrelude narrows an f32 to the fp8 e4m3fn grid and returns the
// quantized value's full f32 bit pattern (decoded storage, the fp8 analogue
// of bf16's upper-16-bits scheme: the storage word is bitcast<f32>-loadable).
// Mirrors uop.Float32ToFP8E4M3 instruction for instruction - RTNE rounding,
// finite overflow and ±Inf saturate to ±448 (CUDA satfinite convention),
// NaN canonicalizes to f32 qNaN. _fp8e4m3_val_bits reconstructs the f32 bits
// of an unsigned 8-bit magnitude code (mirrors uop.FP8E4M3ToFloat32).
const fp8E4M3RTNEPrelude = `fn _fp8e4m3_val_bits(code: u32) -> u32 {
  let ef = (code >> 3u) & 0xFu;
  let man = code & 7u;
  if (ef == 0u) {
    if (man == 0u) { return 0u; }
    return bitcast<u32>(ldexp(f32(man), -9));
  }
  return ((ef + 120u) << 23u) | (man << 20u);
}
fn _fp8e4m3_rtne_bits(x: f32) -> u32 {
  if (x != x) { return 0x7FC00000u; }
  let u = bitcast<u32>(x);
  let sign = u & 0x80000000u;
  let e = i32((u >> 23u) & 0xFFu) - 127;
  let frac = u & 0x7FFFFFu;
  if (e == 128) { return sign | 0x43E00000u; }
  if (e < -6) {
    let t = u32(20 + (-6 - e));
    if (t > 24u) { return sign; }
    let m = frac | 0x800000u;
    var mr = m >> (t - 1u);
    if ((mr & 1u) != 0u && ((mr & 2u) != 0u || (m & ((1u << (t - 1u)) - 1u)) != 0u)) { mr = mr + 2u; }
    return sign | _fp8e4m3_val_bits(mr >> 1u);
  }
  var mr = frac >> 19u;
  if ((mr & 1u) != 0u && ((mr & 2u) != 0u || (frac & 0x7FFFFu) != 0u)) { mr = mr + 2u; }
  var man = mr >> 1u;
  var ef = e + 7;
  if ((man & 8u) != 0u) { man = 0u; ef = ef + 1; }
  let code = (u32(ef) << 3u) | man;
  if (code > 0x7Eu) { return sign | 0x43E00000u; }
  return sign | _fp8e4m3_val_bits(code);
}
`

// fp8E5M2RTNEPrelude is the e5m2 sibling of fp8E4M3RTNEPrelude. Mirrors
// uop.Float32ToFP8E5M2: RTNE rounding, overflow and ±Inf round to ±Inf
// (e5m2 represents infinity), NaN canonicalizes to f32 qNaN.
const fp8E5M2RTNEPrelude = `fn _fp8e5m2_val_bits(code: u32) -> u32 {
  let ef = (code >> 2u) & 0x1Fu;
  let man = code & 3u;
  if (ef == 0u) {
    if (man == 0u) { return 0u; }
    return bitcast<u32>(ldexp(f32(man), -16));
  }
  return ((ef + 112u) << 23u) | (man << 21u);
}
fn _fp8e5m2_rtne_bits(x: f32) -> u32 {
  if (x != x) { return 0x7FC00000u; }
  let u = bitcast<u32>(x);
  let sign = u & 0x80000000u;
  let e = i32((u >> 23u) & 0xFFu) - 127;
  let frac = u & 0x7FFFFFu;
  if (e == 128) { return sign | 0x7F800000u; }
  if (e < -14) {
    let t = u32(21 + (-14 - e));
    if (t > 24u) { return sign; }
    let m = frac | 0x800000u;
    var mr = m >> (t - 1u);
    if ((mr & 1u) != 0u && ((mr & 2u) != 0u || (m & ((1u << (t - 1u)) - 1u)) != 0u)) { mr = mr + 2u; }
    return sign | _fp8e5m2_val_bits(mr >> 1u);
  }
  var mr = frac >> 20u;
  if ((mr & 1u) != 0u && ((mr & 2u) != 0u || (frac & 0xFFFFFu) != 0u)) { mr = mr + 2u; }
  var man = mr >> 1u;
  var ef = e + 15;
  if ((man & 4u) != 0u) { man = 0u; ef = ef + 1; }
  let code = (u32(ef) << 2u) | man;
  if (code > 0x7Bu) { return sign | 0x7F800000u; }
  return sign | _fp8e5m2_val_bits(code);
}
`

// erfPrelude is the WGSL helper implementing the Gauss error function via the
// Abramowitz-Stegun 7.1.26 polynomial approximation. Max abs error 1.5e-7;
// matches Python math.erf within float32 precision over the empirical range
// |x| <= 4 (beyond that magnitude erf(x) saturates to ±1 within float32 ulps).
// WGSL has no stdlib erf, so we inject this helper as a module-scope function;
// aluExpr lowers OpErf to `erf_anneal(<arg>)`.
const erfPrelude = `fn erf_anneal(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return select(-y, y, x >= 0.0);
}
`

// kernelUsesErf reports whether any InstrLet expression in instrs references
// the erf_anneal helper. Gates the erf prelude emission so kernels that don't
// call Erf stay slim.
func kernelUsesErf(instrs []Instr) bool {
	for _, ins := range instrs {
		if strings.Contains(ins.Expr, "erf_anneal(") {
			return true
		}
	}
	return false
}

// CompileWGSL converts a kernel's SINK AST to WGSL.
func CompileWGSL(item schedule.ExecItem) (schedule.RenderResult, error) {
	instrs, ws, wc, sd := Lower(item)
	return schedule.RenderResult{WGSL: renderInstrs(instrs, item, ws, wc), LocalSize: ws, WorkgroupCount: wc, SymDispatch: sd}, nil
}

// RenderWGSL converts a kernel's SINK AST to a WGSL compute shader string.
func RenderWGSL(item schedule.ExecItem) schedule.RenderResult {
	instrs, ws, wc, sd := Lower(item)
	return schedule.RenderResult{WGSL: renderInstrs(instrs, item, ws, wc), LocalSize: ws, WorkgroupCount: wc, SymDispatch: sd}
}

func renderInstrs(instrs []Instr, item schedule.ExecItem, ws [3]int, wc [3]int) string {
	var b strings.Builder

	// WGSL f16 extension
	if kernelUsesF16(item) {
		b.WriteString("enable f16;\n\n")
	}

	// Detect whether any range or buffer stride uses symbolic variables.
	symVarNames := kernelSymVarNames(item)
	hasSymDim := len(symVarNames) > 0
	if !hasSymDim {
		for _, ins := range instrs {
			if ins.Symbolic && (ins.Kind == InstrBoundsCheck || ins.Kind == InstrGIDVar || ins.Kind == InstrLoopBegin) {
				hasSymDim = true
				break
			}
		}
	}

	// ── storage buffer bindings ────────────────────────────────────────────
	ki := item.Ast.Arg().(uop.KernelInfo)
	// OptVec4Load: params converted by the ":vec4" reduce tag bind as
	// array<vec4<f32>> so tile loads become genuine 128-bit loads.
	// Vec4LoadParams (opt.go) is the single derivation point; the dtype-level
	// element type (WGSLTypeInfoFor, image precedent) stays untouched - this
	// is a per-param opt-driven override at the binding-emission seam.
	vec4Params := Vec4LoadParams(item.Ast)
	for i := 0; i < ki.NumParams; i++ {
		access := "read"
		if i == 0 {
			access = "read_write"
		}
		elemType := "f32"
		if i < len(item.Bufs) && item.Bufs[i].DType != nil {
			elemType = wgslBufferElemType(item.Bufs[i].DType)
		}
		if vec4Params[i] {
			elemType = "vec4<f32>"
		}
		fmt.Fprintf(&b, "@group(0) @binding(%d) var<storage, %s> data%d: array<%s>;\n",
			i, access, i, elemType)
	}
	if hasSymDim {
		// Field count is rounded up to a multiple of 4 so that the struct natural
		// size stays a multiple of 16 bytes (WGSL's uniform-buffer alignment rule
		// for var<uniform>). N=1 emits 4 fields → byte-identical to Slice 1.
		nVars := len(symVarNames)
		if nVars == 0 {
			nVars = len(uop.VariablesOf(item.Ast))
		}
		nFields := ((nVars + 3) / 4) * 4
		if nFields < 4 {
			nFields = 4
		}
		fieldStrs := make([]string, nFields)
		for i := 0; i < nFields; i++ {
			fieldStrs[i] = fmt.Sprintf("n%d: u32", i)
		}
		fmt.Fprintf(&b, "struct ParamsN { %s };\n", strings.Join(fieldStrs, ", "))
		fmt.Fprintf(&b, "@group(0) @binding(%d) var<uniform> params_n: ParamsN;\n",
			ki.NumParams)
	}

	b.WriteString("\n")

	// Declare workgroup variables at module scope (must precede the @compute
	// annotation since that annotation decorates the next function).
	for _, ins := range instrs {
		if ins.Kind == InstrDefineLocal {
			fmt.Fprintf(&b, "var<workgroup> %s: array<%s, %d>;\n",
				ins.LocalName, wgslDType(ins.DType), ins.LocalSize)
		}
	}

	// Emit module-scope helper functions before the @compute annotation so
	// the annotation lands on fn main rather than the helper.
	switch outputStoreScalar(item) {
	case uop.Dtypes.BFloat16:
		b.WriteString(bf16RTNEPrelude)
	case uop.Dtypes.FP8E4M3:
		b.WriteString(fp8E4M3RTNEPrelude)
	case uop.Dtypes.FP8E5M2:
		b.WriteString(fp8E5M2RTNEPrelude)
	}
	if kernelUsesErf(instrs) {
		b.WriteString(erfPrelude)
	}

	// Global flat index for symbolic/large grids.
	// WC and WS components are used to compute the stride of each dimension.
	// For B1, we spread components into Y and Z if X overflows.
	fmt.Fprintf(&b, "@compute @workgroup_size(%d, %d, %d)\n", ws[0], ws[1], ws[2])

	b.WriteString("fn main(\n")
	b.WriteString("  @builtin(global_invocation_id) gid: vec3<u32>,\n")
	b.WriteString("  @builtin(workgroup_id) wid: vec3<u32>,\n")
	b.WriteString("  @builtin(local_invocation_id) lid: vec3<u32>\n")
	b.WriteString(") {\n")

	// Detect if Dimension 0 was spread into Y/Z.
	// This happens in lowerSink if dim 1 and 2 were originally unused.
	// We check if Dimension 1 was used by any GIDVar.
	dim1Used := false
	dim2Used := false
	for _, ins := range instrs {
		if ins.Kind == InstrGIDVar {
			if ins.Component == 1 {
				dim1Used = true
			}
			if ins.Component == 2 {
				dim2Used = true
			}
		}
	}

	// Compute flattened component IDs.
	// If dim1/dim2 are unused by the IR, then gid.y/z are for spreading dim 0.
	dimX := int64(wc[0] * ws[0])
	dimY := int64(wc[1] * ws[1])

	if !dim1Used && !dim2Used {
		fmt.Fprintf(&b, "  let flat_gid_x = gid.x + (gid.y * %du) + (gid.z * %du);\n", dimX, dimX*dimY)
		fmt.Fprintf(&b, "  let flat_wid_x = wid.x + (wid.y * %du) + (wid.z * %du);\n", wc[0], wc[0]*wc[1])
	} else {
		b.WriteString("  let flat_gid_x = gid.x;\n")
		b.WriteString("  let flat_wid_x = wid.x;\n")
	}
	b.WriteString("  let flat_gid_y = gid.y;\n")
	b.WriteString("  let flat_wid_y = wid.y;\n")
	b.WriteString("  let flat_gid_z = gid.z;\n")
	b.WriteString("  let flat_wid_z = wid.z;\n")

	// gid_x is always the full linear index for stores and symbolic bounds.
	fmt.Fprintf(&b, "  let gid_x = gid.x + (gid.y * %du) + (gid.z * %du);\n", dimX, dimX*dimY)

	depth := 1
	indent := func() string { return strings.Repeat("  ", depth) }

	for _, ins := range instrs {
		switch ins.Kind {
		case InstrBoundsCheck:
			if ins.Symbolic {
				// Slice 7b: lowerSink always populates SymBoundExpr with the
				// full trailing product (a possibly multi-sym WGSL u32 expr),
				// dropping the old `<symBound> * <concreteTrailing>u` split.
				fmt.Fprintf(&b, "%sif (gid_x >= %s) { return; }\n", indent(), ins.SymBoundExpr)
			}

		case InstrGIDVar:
			comp := [...]string{"x", "y", "z"}[ins.Component]
			level := [...]string{"gid", "wid", "lid"}[ins.Level]
			base := fmt.Sprintf("%s.%s", level, comp)
			if level != "lid" {
				base = fmt.Sprintf("flat_%s_%s", level, comp)
			}

			// Slice 7b: when ins.StrideExpr is non-empty, the stride is a
			// symbolic WGSL u32 expression (non-outermost sym dim case);
			// otherwise the int64 Stride path emits byte-identical Slice 1-7a.
			// For symbolic INNER ranges, ins.SymBoundExpr carries the rendered
			// sym bound to mod against - the outermost-sym path leaves it
			// empty (the trailingProduct bound guarantees the quotient is
			// already in range).
			var divided string
			if ins.StrideExpr != "" {
				divided = fmt.Sprintf("%s / %s", base, ins.StrideExpr)
			} else if ins.Stride == 1 {
				divided = base
			} else {
				divided = fmt.Sprintf("%s / %du", base, ins.Stride)
			}
			var expr string
			if ins.Symbolic {
				if ins.SymBoundExpr != "" {
					if ins.StrideExpr == "" && ins.Stride == 1 {
						// divided is a bare identifier - no precedence wrap needed.
						expr = fmt.Sprintf("i32(%s %% %s)", divided, ins.SymBoundExpr)
					} else {
						expr = fmt.Sprintf("i32((%s) %% %s)", divided, ins.SymBoundExpr)
					}
				} else if ins.StrideExpr == "" && ins.Stride == 1 {
					// Outermost-sym single-dim path - avoid extra parens around base.
					expr = fmt.Sprintf("i32(%s)", base)
				} else {
					expr = fmt.Sprintf("i32(%s)", divided)
				}
			} else if ins.Stride == 1 {
				expr = fmt.Sprintf("i32(%s %% %du)", base, ins.RangeSize)
			} else if ins.StrideExpr != "" {
				expr = fmt.Sprintf("i32((%s) %% %du)", divided, ins.RangeSize)
			} else {
				expr = fmt.Sprintf("i32((%s / %du) %% %du)", base, ins.Stride, ins.RangeSize)
			}
			fmt.Fprintf(&b, "%slet r%d: i32 = %s;\n", indent(), ins.RangeID, expr)
			// Axis guard: mask out threads in the padding of a workgroup dimension.
			// Static path uses the literal RangeSize; symbolic multi-dim path uses
			// the rendered WGSL bound expression carried in AxisGuardExpr.
			if ins.Symbolic && ins.AxisGuardExpr != "" {
				fmt.Fprintf(&b, "%sif (r%d >= i32(%s)) { return; }\n", indent(), ins.RangeID, ins.AxisGuardExpr)
			} else if !ins.Symbolic && ins.RangeSize > 1 {
				fmt.Fprintf(&b, "%sif (r%d >= %d) { return; }\n", indent(), ins.RangeID, ins.RangeSize)
			}

		case InstrLoopBegin:
			if ins.Symbolic {
				var symBound string
				if ins.SymBoundExpr != "" {
					symBound = ins.SymBoundExpr
				} else {
					symBound = fmt.Sprintf("params_n.n%d", ins.SymParamIdx)
				}
				if ins.Int64Downgraded {
					// SPEC §10 vmax-driven dtype: IndexDtypeForBound selected
					// Int64 for this bound; WGSL has no i64, so render i32 and
					// document the downgrade (tinygrad PR #8268 edge case).
					fmt.Fprintf(&b, "%s// note: bound vmax exceeds int32; WGSL has no i64 - rendering as i32 (tinygrad #8268)\n", indent())
				}
				fmt.Fprintf(&b, "%sfor (var r%d: i32 = 0; r%d < i32(%s); r%d++) {\n",
					indent(), ins.RangeID, ins.RangeID, symBound, ins.RangeID)
			} else {
				fmt.Fprintf(&b, "%sfor (var r%d: i32 = 0; r%d < %d; r%d++) {\n",
					indent(), ins.RangeID, ins.RangeID, ins.RangeSize, ins.RangeID)
			}
			depth++

		case InstrLoopEnd:
			depth--
			fmt.Fprintf(&b, "%s}\n", indent())

		case InstrAccInit:
			fmt.Fprintf(&b, "%svar acc%d: %s = %s;\n",
				indent(), ins.AccIdx, ins.WGSLType, ins.Identity)

		case InstrAccUpdate:
			upd := accUpdateExpr(ins.AccOp, fmt.Sprintf("acc%d", ins.AccIdx), ins.Expr)
			fmt.Fprintf(&b, "%sacc%d = %s;\n", indent(), ins.AccIdx, upd)

		case InstrLet:
			wt := wgslDType(ins.DType)
			if ins.WGSLType != "" {
				wt = ins.WGSLType
			}
			if ins.Name != "" {
				fmt.Fprintf(&b, "%slet %s: %s = %s;\n", indent(), ins.Name, wt, ins.Expr)
			} else {
				fmt.Fprintf(&b, "%slet t%d: %s = %s;\n", indent(), ins.NodeIdx, wt, ins.Expr)
			}

		case InstrDefineLocal:
			// already rendered at module scope

		case InstrBarrier:
			fmt.Fprintf(&b, "%sworkgroupBarrier();\n", indent())

		case InstrIf:
			fmt.Fprintf(&b, "%sif (%s) {\n", indent(), ins.Expr)
			depth++

		case InstrEndIf:
			depth--
			fmt.Fprintf(&b, "%s}\n", indent())

		case InstrAssign:
			fmt.Fprintf(&b, "%s%s = %s;\n", indent(), ins.IndexExpr, ins.Expr)

		case InstrImgLaneBegin:
			// Image slot dispatch: this thread owns one whole vec4 output slot
			// (gid_x) and is its only writer, which removes the per-lane store
			// race by construction. Tail lanes (flat logical index >= numel)
			// are masked by the _img_flat guard: the body - and every load in
			// it - is skipped and the component keeps its 0.0 initialization;
			// the allocator pads image buffers to whole slots (BufferByteSize),
			// so the full-slot store in InstrImgLaneEnd stays in bounds.
			numSlots := (ins.TotalN + 3) / 4
			fmt.Fprintf(&b, "%sif (gid_x >= %du) { return; }\n", indent(), numSlots)
			fmt.Fprintf(&b, "%svar _img_out: vec4<f32> = vec4<f32>(0.0);\n", indent())
			fmt.Fprintf(&b, "%sfor (var _img_lane: u32 = 0u; _img_lane < 4u; _img_lane++) {\n", indent())
			depth++
			fmt.Fprintf(&b, "%slet _img_flat = gid_x * 4u + _img_lane;\n", indent())
			fmt.Fprintf(&b, "%sif (_img_flat < %du) {\n", indent(), ins.TotalN)
			depth++

		case InstrImgLaneStore:
			// Static-swizzle cascade into the thread-private accumulator;
			// dynamic component indexing (_img_out[_img_lane]) is avoided for
			// the same naga WGSL→MSL portability reason as the storage path.
			ind := indent()
			fmt.Fprintf(&b, "%slet _img_val = %s;\n", ind, ins.Expr)
			fmt.Fprintf(&b, "%sif (_img_lane == 0u) { _img_out.x = _img_val; }\n", ind)
			fmt.Fprintf(&b, "%selse if (_img_lane == 1u) { _img_out.y = _img_val; }\n", ind)
			fmt.Fprintf(&b, "%selse if (_img_lane == 2u) { _img_out.z = _img_val; }\n", ind)
			fmt.Fprintf(&b, "%selse { _img_out.w = _img_val; }\n", ind)

		case InstrImgLaneEnd:
			depth--
			fmt.Fprintf(&b, "%s}\n", indent())
			depth--
			fmt.Fprintf(&b, "%s}\n", indent())
			fmt.Fprintf(&b, "%sdata0[gid_x] = _img_out;\n", indent())

		case InstrStore:
			idxExpr := ins.IndexExpr
			switch {
			case ins.DType != nil && ins.DType.IsImage():
				// Image storage, legacy per-lane path - reached only by
				// SYMBOLIC image kernels (static ones take the vec4 slot
				// dispatch via InstrImgLane*; lower.go keys on the output
				// dtype). Buffer is bound as array<vec4<f32>>; logical
				// element idx lives at data0[idx / 4u].{x,y,z,w}. We avoid
				// runtime-indexed component writes (data0[slot][lane] = expr)
				// because the naga WGSL→MSL pipeline silently degrades them
				// to writing only static lane 0. Carried constraint on this
				// path only: output row stride must be a multiple of 4, or
				// sibling threads race on the slot under naga's Metal
				// lowering (LIMITATIONS.md).
				ind := indent()
				fmt.Fprintf(&b, "%s{\n", ind)
				fmt.Fprintf(&b, "%s  let _img_slot = u32(%s) / 4u;\n", ind, idxExpr)
				fmt.Fprintf(&b, "%s  let _img_lane = u32(%s) %% 4u;\n", ind, idxExpr)
				fmt.Fprintf(&b, "%s  let _img_val = %s;\n", ind, ins.Expr)
				fmt.Fprintf(&b, "%s  if (_img_lane == 0u) { data0[_img_slot].x = _img_val; }\n", ind)
				fmt.Fprintf(&b, "%s  else if (_img_lane == 1u) { data0[_img_slot].y = _img_val; }\n", ind)
				fmt.Fprintf(&b, "%s  else if (_img_lane == 2u) { data0[_img_slot].z = _img_val; }\n", ind)
				fmt.Fprintf(&b, "%s  else { data0[_img_slot].w = _img_val; }\n", ind)
				fmt.Fprintf(&b, "%s}\n", ind)
			case ins.DType != nil && ins.DType.Scalar() == uop.Dtypes.BFloat16:
				fmt.Fprintf(&b, "%sdata0[%s] = _bf16_rtne_bits(%s);\n", indent(), idxExpr, ins.Expr)
			case ins.DType != nil && ins.DType.Scalar() == uop.Dtypes.FP8E4M3:
				fmt.Fprintf(&b, "%sdata0[%s] = _fp8e4m3_rtne_bits(%s);\n", indent(), idxExpr, ins.Expr)
			case ins.DType != nil && ins.DType.Scalar() == uop.Dtypes.FP8E5M2:
				fmt.Fprintf(&b, "%sdata0[%s] = _fp8e5m2_rtne_bits(%s);\n", indent(), idxExpr, ins.Expr)
			case ins.DType != nil && ins.DType.Scalar() == uop.Dtypes.Bool:
				fmt.Fprintf(&b, "%sdata0[%s] = select(0u, 1u, %s);\n", indent(), idxExpr, ins.Expr)
			default:
				fmt.Fprintf(&b, "%sdata0[%s] = %s;\n", indent(), idxExpr, ins.Expr)
			}
		}
	}

	b.WriteString("}\n")
	return b.String()
}

func accUpdateExpr(op uop.Op, accName, elemExpr string) string {
	switch op {
	case uop.OpAdd:
		return fmt.Sprintf("%s + %s", accName, elemExpr)
	case uop.OpMul:
		return fmt.Sprintf("%s * %s", accName, elemExpr)
	case uop.OpMax:
		return fmt.Sprintf("max(%s, %s)", accName, elemExpr)
	case uop.OpMin:
		return fmt.Sprintf("min(%s, %s)", accName, elemExpr)
	default:
		return fmt.Sprintf("%s + %s", accName, elemExpr)
	}
}

func aluExpr(op uop.Op, srcs []string, dtype *uop.DType) string {
	switch op {
	case uop.OpExp2:
		return fmt.Sprintf("exp2(%s)", srcs[0])
	case uop.OpLog2:
		return fmt.Sprintf("log2(%s)", srcs[0])
	case uop.OpSin:
		return fmt.Sprintf("sin(%s)", srcs[0])
	case uop.OpSqrt:
		return fmt.Sprintf("sqrt(%s)", srcs[0])
	case uop.OpReciprocal:
		return fmt.Sprintf("(1.0 / %s)", srcs[0])
	case uop.OpNeg:
		return fmt.Sprintf("(-%s)", srcs[0])
	case uop.OpTrunc:
		return fmt.Sprintf("trunc(%s)", srcs[0])
	case uop.OpErf:
		return fmt.Sprintf("erf_anneal(%s)", srcs[0])
	case uop.OpAdd:
		return fmt.Sprintf("(%s + %s)", srcs[0], srcs[1])
	case uop.OpSub:
		return fmt.Sprintf("(%s - %s)", srcs[0], srcs[1])
	case uop.OpMul:
		return fmt.Sprintf("(%s * %s)", srcs[0], srcs[1])
	case uop.OpFDiv:
		return fmt.Sprintf("(%s / %s)", srcs[0], srcs[1])
	case uop.OpIDiv:
		return fmt.Sprintf("(%s / %s)", srcs[0], srcs[1])
	case uop.OpMod:
		return fmt.Sprintf("(%s %% %s)", srcs[0], srcs[1])
	case uop.OpMax:
		return fmt.Sprintf("max(%s, %s)", srcs[0], srcs[1])
	case uop.OpMin:
		return fmt.Sprintf("min(%s, %s)", srcs[0], srcs[1])
	case uop.OpShl:
		return fmt.Sprintf("(%s << u32(%s))", srcs[0], srcs[1])
	case uop.OpShr:
		return fmt.Sprintf("(%s >> u32(%s))", srcs[0], srcs[1])
	case uop.OpAnd:
		return fmt.Sprintf("(%s & %s)", srcs[0], srcs[1])
	case uop.OpOr:
		return fmt.Sprintf("(%s | %s)", srcs[0], srcs[1])
	case uop.OpXor:
		if dtype != nil && dtype.IsBool() {
			return fmt.Sprintf("(%s != %s)", srcs[0], srcs[1])
		}
		return fmt.Sprintf("(%s ^ %s)", srcs[0], srcs[1])
	case uop.OpCmpLt:
		return fmt.Sprintf("(%s < %s)", srcs[0], srcs[1])
	case uop.OpCmpNe:
		return fmt.Sprintf("(%s != %s)", srcs[0], srcs[1])
	case uop.OpCmpEq:
		return fmt.Sprintf("(%s == %s)", srcs[0], srcs[1])
	case uop.OpPow:
		return fmt.Sprintf("pow(%s, %s)", srcs[0], srcs[1])
	case uop.OpWhere:
		return fmt.Sprintf("select(%s, %s, %s)", srcs[2], srcs[1], srcs[0])
	case uop.OpMulAcc:
		return fmt.Sprintf("((%s * %s) + %s)", srcs[0], srcs[1], srcs[2])
	case uop.OpCast:
		return fmt.Sprintf("%s(%s)", wgslDType(dtype), srcs[0])
	case uop.OpBitcast:
		return fmt.Sprintf("bitcast<%s>(%s)", wgslDType(dtype), srcs[0])
	default:
		panic(fmt.Sprintf("codegen: unhandled ALU op %s", op))
	}
}

func constLiteral(u uop.UOp) string {
	dtype := u.DType()
	isF16 := dtype != nil && dtype.Scalar() == uop.Dtypes.Float16
	switch v := u.Arg().(type) {
	case float64:
		if math.IsInf(v, -1) {
			if isF16 {
				return "bitcast<f16>(0xFBFFu)"
			}
			return "bitcast<f32>(0xff7fffffu)"
		}
		if math.IsInf(v, 1) {
			if isF16 {
				return "bitcast<f16>(0x7BFFu)"
			}
			return "bitcast<f32>(0x7f7fffffu)"
		}
		if math.IsNaN(v) {
			if isF16 {
				return "bitcast<f16>(0x7E00u)"
			}
			return "bitcast<f32>(0x7fc00000u)"
		}
		s := strconv.FormatFloat(v, 'f', -1, 32)
		if !strings.Contains(s, ".") {
			s += ".0"
		}
		if isF16 {
			return fmt.Sprintf("f16(%s)", s)
		}
		return s
	case int64:
		return strconv.FormatInt(v, 10)
	case bool:
		if v {
			return "true"
		}
		return "false"
	default:
		return "0"
	}
}

func reduceIdentity(op uop.Op, dtype *uop.DType) string {
	isF16 := dtype != nil && dtype.Scalar() == uop.Dtypes.Float16
	switch op {
	case uop.OpAdd:
		if dtype.IsFloat() {
			if isF16 {
				return "f16(0.0)"
			}
			return "0.0"
		}
		return "0"
	case uop.OpMul:
		if dtype.IsFloat() {
			if isF16 {
				return "f16(1.0)"
			}
			return "1.0"
		}
		return "1"
	case uop.OpMax:
		if dtype.IsFloat() {
			if isF16 {
				return "bitcast<f16>(0xFBFFu)"
			}
			return "bitcast<f32>(0xff7fffffu)"
		}
		if dtype.IsUnsigned() {
			return "0u"
		}
		return "-2147483648"
	case uop.OpMin:
		if dtype.IsFloat() {
			if isF16 {
				return "bitcast<f16>(0x7BFFu)"
			}
			return "bitcast<f32>(0x7f7fffffu)"
		}
		if dtype.IsUnsigned() {
			return "4294967295u"
		}
		return "2147483647"
	default:
		if dtype.IsFloat() {
			if isF16 {
				return "f16(0.0)"
			}
			return "0.0"
		}
		return "0"
	}
}

func wgslDType(d *uop.DType) string {
	return WGSLTypeInfoFor(d).Scalar
}

func wgslBufferElemType(d *uop.DType) string {
	return WGSLTypeInfoFor(d).BufferElem
}
