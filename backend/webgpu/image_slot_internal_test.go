package webgpu

import (
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

func TestMemoryPlanKeepsImageIntermediatesUnaliasedWithoutGPU(t *testing.T) {
	a := uop.NewArena(256)
	in := a.New(uop.OpBuffer, uop.Dtypes.Float32, nil, []int64{5}, nil)
	img := a.New(uop.OpCast, uop.Dtypes.ImageFloat32, []uop.UOp{in}, nil, nil)
	imgContig := a.New(uop.OpContiguous, uop.Dtypes.ImageFloat32, []uop.UOp{img}, nil, nil)
	back := a.New(uop.OpCast, uop.Dtypes.Float32, []uop.UOp{imgContig}, nil, nil)
	out := a.New(uop.OpContiguous, uop.Dtypes.Float32, []uop.UOp{back}, nil, nil)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{out}, nil, nil)

	items := schedule.CreateSchedule(sink, "webgpu")
	foundImg := false
	for i, it := range items {
		if it.Bufs[0].DType != nil && it.Bufs[0].DType.IsImage() {
			foundImg = true
			if it.Bufs[0].Slot != -1 {
				t.Errorf("kernel %d ImageFloat32 intermediate assigned Slot=%d, want -1", i, it.Bufs[0].Slot)
			}
		}
	}
	if !foundImg {
		t.Fatal("expected an ImageFloat32 intermediate kernel in schedule")
	}

	// Also verify boundByteSize honours recorded byteSize before falling back to elems/dt.
	db := &deviceBuffer{elems: 5, dt: nil, byteSize: 32}
	if got := db.boundByteSize(); got != 32 {
		t.Errorf("boundByteSize() = %d, want 32", got)
	}
}

func TestSlottedImageByteSizeRoundsUpToVec4Stride(t *testing.T) {
	dev, err := Open()
	if err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	}
	defer dev.Close()
	alloc := newAllocator(dev)
	defer alloc.Reset()

	// Hand-built schedule where a 6-element Float32 intermediate (24B) and a
	// 5-element ImageFloat32 intermediate (ceil(5/4)*16 = 32B) share Slot 0.
	items := []schedule.ExecItem{
		{
			Bufs: []schedule.Buffer{
				{UOpIdx: 10, Size: 6, DType: uop.Dtypes.Float32, Slot: 0},
			},
		},
		{
			Bufs: []schedule.Buffer{
				{UOpIdx: 11, Size: 5, DType: uop.Dtypes.ImageFloat32, Slot: 0},
				{UOpIdx: 10, Size: 6, DType: uop.Dtypes.Float32, Slot: -1},
			},
		},
		{
			Bufs: []schedule.Buffer{
				{UOpIdx: 12, Size: 5, DType: uop.Dtypes.Float32, Slot: -1},
				{UOpIdx: 11, Size: 5, DType: uop.Dtypes.ImageFloat32, Slot: -1},
			},
		},
	}

	var bufs map[uint32]*deviceBuffer
	err = dev.onGPU(func() error {
		gpuBufs, aerr := dev.allocateBuffers(items, alloc, staticElems{}, "", false)
		if aerr != nil {
			return aerr
		}
		bufs = make(map[uint32]*deviceBuffer, len(gpuBufs))
		for k, v := range gpuBufs {
			bufs[k] = v.(*deviceBuffer)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("allocateBuffers: %v", err)
	}
	if got := bufs[11].boundByteSize(); got != 32 {
		t.Errorf("slotted 5-elem ImageFloat32 boundByteSize = %d, want 32", got)
	}
}
