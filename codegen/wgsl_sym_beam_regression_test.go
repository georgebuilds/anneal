package codegen_test

import (
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/georgebuilds/anneal/codegen"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

func TestRenderWGSLMulAccOperandOrder(t *testing.T) {
	// Build a minimal 1-element kernel computing OpMulAcc(a, b, c) where
	// a = data1[0], b = data2[0], c = data3[0].
	// OpMulAcc(a, b, c) is defined across anneal as (a * b) + c, NOT a + (b * c).
	a := uop.NewArena(128)
	b0 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{1}, nil)
	b1 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{1}, nil)
	b2 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{1}, nil)
	m := a.New(uop.OpMulAcc, uop.Dtypes.Float32, []uop.UOp{b0, b1, b2}, nil, nil)
	contig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{m}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{contig}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	if len(items) != 1 {
		t.Fatalf("len(items) = %d, want 1", len(items))
	}
	res := codegen.RenderWGSL(items[0])
	goodMulAcc := regexp.MustCompile(`\(\(t\d+ \* t\d+\) \+ t\d+\)`)
	badMulAcc := regexp.MustCompile(`\(t\d+ \+ \(t\d+ \* t\d+\)\)`)
	if !goodMulAcc.MatchString(res.WGSL) {
		t.Errorf("OpMulAcc WGSL missing ((a * b) + c) pattern:\n%s", res.WGSL)
	}
	if badMulAcc.MatchString(res.WGSL) {
		t.Errorf("OpMulAcc WGSL emitted scrambled (a + (b * c)):\n%s", res.WGSL)
	}
}

func TestRenderWGSLStaticLoopOverSymbolicStridedBuffer(t *testing.T) {
	// Static output range [2, 1, 4] reading from symbolic-strided input [2, n, 4]
	// must NOT panic in paramDimFactor and MUST emit struct ParamsN + var<uniform> params_n.
	a := uop.NewArena(256)
	_ = a.DefineVar("n", 2, 8)
	inBuf := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, uop.ShapeSintArg{
		{V: 2},
		{Sym: true, VarName: "n", Mul: 1},
		{V: 4},
	}, nil)
	shrunk := a.New(uop.OpShrink, uop.Dtypes.Float32, []uop.UOp{inBuf}, [][2]int64{
		{0, 2},
		{0, 1},
		{0, 4},
	}, nil)
	one := a.New(uop.OpConst, uop.Dtypes.Float32, nil, float64(1.0), nil)
	expOne := a.New(uop.OpReshape, uop.Dtypes.Float32, []uop.UOp{one}, []int64{1, 1, 1}, nil)
	expOne = a.New(uop.OpExpand, uop.Dtypes.Float32, []uop.UOp{expOne}, []int64{2, 1, 4}, nil)
	out := a.New(uop.OpAdd, uop.Dtypes.Float32, []uop.UOp{shrunk, expOne}, nil, nil)
	contig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{out}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{contig}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	if len(items) != 1 {
		t.Fatalf("len(items) = %d, want 1", len(items))
	}
	res := codegen.RenderWGSL(items[0])
	if !strings.Contains(res.WGSL, "params_n.n0") {
		t.Errorf("expected WGSL index expression to reference params_n.n0:\n%s", res.WGSL)
	}
	if !strings.Contains(res.WGSL, "var<uniform> params_n: ParamsN;") {
		t.Errorf("WGSL references params_n without declaring uniform params_n:\n%s", res.WGSL)
	}
}

func TestBeamApplyToItemsCacheHitPreservesSymDispatch(t *testing.T) {
	_ = os.Unsetenv("ANNEAL_BEAM")
	codegen.BeamDiskCacheReset()
	defer codegen.BeamDiskCacheReset()

	// Symbolic batch [n, 32] reduced overconcrete axis 1 (size 32) -> [n].
	// OptVec4Load (or any valid opt/no-opt rendered item) on a symbolic reduce kernel
	// carries non-empty SymDispatch[0].SymBounds.
	a := uop.NewArena(256)
	_ = a.DefineVar("n", 1, 16)
	xBuf := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, uop.ShapeSintArg{
		{Sym: true, VarName: "n", Mul: 1},
		{V: 32},
	}, nil)
	red := a.New(uop.OpReduceAxis, uop.Dtypes.Float32, []uop.UOp{xBuf}, uop.ReduceArg{
		Op:   uop.OpAdd,
		Axes: []int{1},
	}, nil)
	contig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{red}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{contig}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	if len(items) != 1 {
		t.Fatalf("len(items) = %d, want 1", len(items))
	}
	item := items[0]
	// OptVec4Load is allowed on symbolic outer batch with static inner reduce axis 32 (divisible by 4).
	opts := []codegen.Opt{{Kind: codegen.OptVec4Load, Axis: 0, Arg: 4}}
	opted := codegen.ApplyOpts(item, opts)
	rendered := codegen.RenderWGSL(opted)
	if len(rendered.SymDispatch[0].SymBounds) == 0 {
		t.Fatalf("expected symbolic kernel to have non-empty rendered.SymDispatch[0].SymBounds")
	}
	hash := codegen.BeamWGSLHash(rendered.WGSL)
	sk := codegen.KernelSK(item)
	codegen.BeamDiskCacheInject(sk, opts, hash)

	got := codegen.BeamApplyToItems([]schedule.ExecItem{item}, nil, nil)
	if len(got[0].SymDispatch[0].SymBounds) == 0 {
		t.Errorf("BeamApplyToItems cache hit dropped SymDispatch: got %+v, want %+v", got[0].SymDispatch, rendered.SymDispatch)
	}
}
