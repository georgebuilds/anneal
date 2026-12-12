package webgpu_test

import (
	"slices"
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestStatefulRunRetriesFailedUpload(t *testing.T) {
	dev := requireDevice(t)
	a := uop.NewArena(256)
	x := tensor.NewLeaf(a, []int64{2}, uop.Dtypes.Float32, "webgpu")
	y := x.Add(x).Contiguous()
	z := y.Mul(y)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{z.Node()}, nil, nil)
	items, outputs := schedule.CreateScheduleWithOutputs(sink, "webgpu")
	if len(items) != 2 || items[0].Bufs[0].Slot < 0 {
		t.Fatalf("expected a slotted producer and a consumer, got %v", items)
	}

	dev.BeginRealizeScope(a.RealizeID(), a.RealizeGen())
	if _, err := dev.Run(items, map[uint32][]float32{x.Node().Index(): make([]float32, 32)}); err == nil {
		t.Fatal("oversized upload unexpectedly succeeded")
	}
	dev.BeginRealizeScope(a.RealizeID(), a.RealizeGen())
	values, err := dev.Run(items, map[uint32][]float32{x.Node().Index(): {2, 3}})
	if err != nil {
		t.Fatal(err)
	}
	if got := values[outputs[0]]; !slices.Equal(got, []float32{16, 36}) {
		t.Fatalf("retry output = %v, want [16 36]", got)
	}
}

func TestWebGPUReturnsRequestedIntermediate(t *testing.T) {
	dev := requireDevice(t)
	a := uop.NewArena(256)
	x := tensor.NewSymbolicInput(a, "n", 1, 8, uop.Dtypes.Float32, "webgpu")
	y := x.Add(x).Contiguous()
	z := y.Mul(y)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{z.Node(), y.Node()}, nil, nil)
	items, outputs := schedule.CreateScheduleWithOutputs(sink, "webgpu")
	values, err := dev.RunSymbolic(items, map[uint32][]float32{x.Node().Index(): {2, 3}}, map[string]int64{"n": 2})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(values[outputs[0]], []float32{16, 36}) || !slices.Equal(values[outputs[1]], []float32{4, 6}) {
		t.Fatalf("outputs = %v and %v, want [16 36] and [4 6]", values[outputs[0]], values[outputs[1]])
	}
}
