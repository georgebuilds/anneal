package webgpu_test

import (
	"testing"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

func TestMulAccValueOracleWebGPUMatchesCPU(t *testing.T) {
	dev := requireDevice(t)
	cpuDev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}

	a := uop.NewArena(128)
	b0 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{3}, nil)
	b1 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{3}, nil)
	b2 := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{3}, nil)
	m := a.New(uop.OpMulAcc, uop.Dtypes.Float32, []uop.UOp{b0, b1, b2}, nil, nil)
	contig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{m}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{contig}, nil, nil)

	itemsGPU := schedule.CreateSchedule(sink, "webgpu")
	itemsCPU := schedule.CreateSchedule(sink, "cpu")
	inputs := map[uint32][]float32{
		b0.Index(): {2, -4, 0.5},
		b1.Index(): {3, 5, 8},
		b2.Index(): {7, 1, -2},
	}

	gotGPU, err := dev.Run(itemsGPU, inputs)
	if err != nil {
		t.Fatalf("WebGPU Run: %v", err)
	}
	gotCPU, err := cpuDev.Run(itemsCPU, inputs)
	if err != nil {
		t.Fatalf("CPU Run: %v", err)
	}
	outGPU := gotGPU[itemsGPU[0].Bufs[0].UOpIdx]
	outCPU := gotCPU[itemsCPU[0].Bufs[0].UOpIdx]
	want := []float32{13, -19, 2} // (a * b) + c
	if len(outGPU) != len(want) || len(outCPU) != len(want) {
		t.Fatalf("output lengths GPU=%d CPU=%d, want %d", len(outGPU), len(outCPU), len(want))
	}
	for i, w := range want {
		if outCPU[i] != w {
			t.Errorf("CPU[%d] = %v, want %v", i, outCPU[i], w)
		}
		if outGPU[i] != outCPU[i] {
			t.Errorf("WebGPU[%d] = %v != CPU[%d] = %v (want %v)", i, outGPU[i], i, outCPU[i], w)
		}
	}
}

func TestStaticLoopOverSymbolicStridedBufferE2E(t *testing.T) {
	dev := requireDevice(t)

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
	one := a.New(uop.OpConst, uop.Dtypes.Float32, nil, float64(10.0), nil)
	expOne := a.New(uop.OpReshape, uop.Dtypes.Float32, []uop.UOp{one}, []int64{1, 1, 1}, nil)
	expOne = a.New(uop.OpExpand, uop.Dtypes.Float32, []uop.UOp{expOne}, []int64{2, 1, 4}, nil)
	out := a.New(uop.OpAdd, uop.Dtypes.Float32, []uop.UOp{shrunk, expOne}, nil, nil)
	contig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{out}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{contig}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	outIdx := items[0].Bufs[0].UOpIdx
	for _, n := range []int64{3, 5} {
		data := make([]float32, 2*n*4)
		for i := range data {
			data[i] = float32(i)
		}
		outs, err := dev.RunSymbolic(items, map[uint32][]float32{inBuf.Index(): data}, map[string]int64{"n": n})
		if err != nil {
			t.Fatalf("RunSymbolic(n=%d): %v", n, err)
		}
		got := outs[outIdx]
		if len(got) != 8 {
			t.Fatalf("RunSymbolic(n=%d) output len = %d, want 8", n, len(got))
		}
		// Slice [0:2, 0:1, 0:4] reads indices [0..3] from slice 0 and [n*4 .. n*4+3] from slice 1, plus 10.
		for k := 0; k < 4; k++ {
			if got[k] != float32(k)+10 {
				t.Errorf("n=%d got[%d] = %v, want %v", n, k, got[k], float32(k)+10)
			}
			wantSecond := float32(int(n)*4+k) + 10
			if got[4+k] != wantSecond {
				t.Errorf("n=%d got[%d] = %v, want %v", n, 4+k, got[4+k], wantSecond)
			}
		}
	}
}
