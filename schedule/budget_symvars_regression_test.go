package schedule

import (
	"testing"

	"github.com/georgebuilds/anneal/uop"
)

func TestCandidateSizeMultiSymbolicDoesNotOverflowToZero(t *testing.T) {
	a := uop.NewArena(64)
	_ = a.DefineVar("n", 1, 16)
	_ = a.DefineVar("m", 1, 16)
	_ = a.DefineVar("k", 1, 16)
	// 2D symbolic shape [n, m] previously multiplied (1<<40)*(1<<40) == 0 in int64,
	// making multi-symbolic tensors appear smaller than scalar size 1!
	buf2D := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, uop.ShapeSintArg{
		{Sym: true, VarName: "n", Mul: 1},
		{Sym: true, VarName: "m", Mul: 1},
	}, nil)
	buf3D := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, uop.ShapeSintArg{
		{Sym: true, VarName: "n", Mul: 1},
		{Sym: true, VarName: "m", Mul: 1},
		{Sym: true, VarName: "k", Mul: 1},
	}, nil)
	scalar := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{16}, nil)

	sz2D := candidateSize(buf2D)
	sz3D := candidateSize(buf3D)
	szScalar := candidateSize(scalar)
	if sz2D <= szScalar {
		t.Errorf("2D symbolic candidateSize = %d, want > concrete size %d (overflowed!)", sz2D, szScalar)
	}
	if sz3D <= szScalar {
		t.Errorf("3D symbolic candidateSize = %d, want > concrete size %d (overflowed!)", sz3D, szScalar)
	}
}

func TestLinearToScheduleCollectsBufferOnlySymVars(t *testing.T) {
	// Shrinking a 3D tensor [2, n, 4] along dim 1 to [2, 1, 4] and adding a
	// constant produces a static-range output kernel [2, 1, 4] whose input
	// buffer still has symbolic dim 1 (stride over dim 0 requires params_n.n0 * 4).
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

	items := CreateSchedule(sink, "webgpu")
	if len(items) != 1 {
		t.Fatalf("len(items) = %d, want 1", len(items))
	}
	if len(items[0].SymVars) != 1 || items[0].SymVars[0] != "n" {
		t.Errorf("items[0].SymVars = %v, want [\"n\"] for static-loop kernel reading symbolic-strided input buffer", items[0].SymVars)
	}
}
