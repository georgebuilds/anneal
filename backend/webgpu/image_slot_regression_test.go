package webgpu_test

import (
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

func TestImageIntermediateNonMultipleOf4Allocation(t *testing.T) {
	dev := requireDevice(t)

	// Kernel 1 writes an ImageFloat32 intermediate of 5 elements (requires 2 vec4 slots = 32 bytes,
	// whereas elems*4 allocated only 20 bytes and failed WebGPU BindGroup / storage bounds!).
	// Kernel 2 reads that 5-element ImageFloat32 intermediate into a Float32 output.
	a := uop.NewArena(256)
	in := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{5}, nil)
	c1 := a.New(uop.OpConst, uop.Dtypes.Float32, nil, float64(2.0), nil)
	c1e := a.New(uop.OpReshape, uop.Dtypes.Float32, []uop.UOp{c1}, []int64{1}, nil)
	c1e = a.New(uop.OpExpand, uop.Dtypes.Float32, []uop.UOp{c1e}, []int64{5}, nil)
	mul := a.New(uop.OpMul, uop.Dtypes.Float32, []uop.UOp{in, c1e}, nil, nil)
	img := a.New(uop.OpCast, uop.Dtypes.ImageFloat32, []uop.UOp{mul}, nil, nil)
	imgContig := a.New(uop.OpContiguous, uop.Dtypes.ImageFloat32, []uop.UOp{img}, nil, nil)
	backF32 := a.New(uop.OpCast, uop.Dtypes.Float32, []uop.UOp{imgContig}, nil, nil)
	c2 := a.New(uop.OpConst, uop.Dtypes.Float32, nil, float64(1.0), nil)
	c2e := a.New(uop.OpReshape, uop.Dtypes.Float32, []uop.UOp{c2}, []int64{1}, nil)
	c2e = a.New(uop.OpExpand, uop.Dtypes.Float32, []uop.UOp{c2e}, []int64{5}, nil)
	out := a.New(uop.OpAdd, uop.Dtypes.Float32, []uop.UOp{backF32, c2e}, nil, nil)
	outContig := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{out}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{outContig}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	if len(items) < 2 {
		t.Fatalf("expected >= 2 kernels for intermediate test, got %d", len(items))
	}
	for i, it := range items {
		if it.Bufs[0].DType != nil && it.Bufs[0].DType.IsImage() && it.Bufs[0].Slot != -1 {
			t.Errorf("kernel %d image output buffer assigned shared Slot=%d, want dedicated Slot=-1", i, it.Bufs[0].Slot)
		}
	}
	inputs := map[uint32][]float32{in.Index(): {1, 2, 3, 4, 5}}

	// 1. Stateless Run (uses AllocSlot for slotted intermediate).
	res1, err := dev.Run(items, inputs)
	if err != nil {
		t.Fatalf("stateless Run with 5-elem ImageFloat32 intermediate failed: %v", err)
	}
	// 2. Stateful Run (uses allocCachedIntermediateLocked).
	dev.BeginRealizeScope(a.RealizeID(), a.RealizeGen())
	res2, err := dev.Run(items, inputs)
	if err != nil {
		t.Fatalf("stateful Run with 5-elem ImageFloat32 intermediate failed: %v", err)
	}

	outIdx := items[len(items)-1].Bufs[0].UOpIdx
	want := []float32{3, 5, 7, 9, 11}
	for i, w := range want {
		if res1[outIdx][i] != w {
			t.Errorf("stateless[%d] = %v, want %v", i, res1[outIdx][i], w)
		}
		if res2[outIdx][i] != w {
			t.Errorf("stateful[%d] = %v, want %v", i, res2[outIdx][i], w)
		}
	}
}
