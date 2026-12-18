package onnx

import (
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/shape"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestHandleSoftmax_SymbolicDims(t *testing.T) {
	t.Run("opset13_symbolic_batch", func(t *testing.T) {
		arena := uop.NewArena(1 << 14)
		x := tensor.NewSymbolicBatchInput(arena, "B", 1, 8, []int64{4}, uop.Dtypes.Float32, "webgpu")
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "webgpu",
			Opset:  13,
			Node:   &Node{OpType: "Softmax", Attrs: map[string]Attr{"axis": {Kind: AttrInt, I: -1}}},
			Inputs: []Value{Device(x)},
		}
		out, err := handleSoftmax(ctx)
		if err != nil {
			t.Fatalf("handleSoftmax(symbolic opset 13) err = %v", err)
		}
		y := out[0].Tensor()
		if !shape.SintShapesEqual(y.ShapeSints(), x.ShapeSints()) {
			t.Fatalf("output shape = %v, want %v", y.ShapeSints(), x.ShapeSints())
		}
		sink := arena.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{y.Node()}, nil, nil)
		items := schedule.CreateSchedule(sink, "webgpu")
		if len(items) == 0 {
			t.Fatal("expected non-empty schedule for symbolic opset 13 Softmax")
		}
	})

	t.Run("opset13_symbolic_batch_3d_mid_axis", func(t *testing.T) {
		arena := uop.NewArena(1 << 14)
		x := tensor.NewSymbolicBatchInput(arena, "B", 1, 8, []int64{3, 4}, uop.Dtypes.Float32, "webgpu")
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "webgpu",
			Opset:  13,
			Node:   &Node{OpType: "Softmax", Attrs: map[string]Attr{"axis": {Kind: AttrInt, I: 1}}},
			Inputs: []Value{Device(x)},
		}
		out, err := handleSoftmax(ctx)
		if err != nil {
			t.Fatalf("handleSoftmax(symbolic opset 13 3D) err = %v", err)
		}
		y := out[0].Tensor()
		if !shape.SintShapesEqual(y.ShapeSints(), x.ShapeSints()) {
			t.Fatalf("output shape = %v, want %v", y.ShapeSints(), x.ShapeSints())
		}
		sink := arena.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{y.Node()}, nil, nil)
		items := schedule.CreateSchedule(sink, "webgpu")
		if len(items) == 0 {
			t.Fatal("expected non-empty schedule for symbolic opset 13 3D Softmax")
		}
	})

	t.Run("opset11_symbolic_batch_2d", func(t *testing.T) {
		arena := uop.NewArena(1 << 14)
		x := tensor.NewSymbolicBatchInput(arena, "B", 1, 8, []int64{4}, uop.Dtypes.Float32, "webgpu")
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "webgpu",
			Opset:  11,
			Node:   &Node{OpType: "Softmax", Attrs: map[string]Attr{"axis": {Kind: AttrInt, I: 1}}},
			Inputs: []Value{Device(x)},
		}
		out, err := handleSoftmax(ctx)
		if err != nil {
			t.Fatalf("handleSoftmax(symbolic opset 11) err = %v", err)
		}
		y := out[0].Tensor()
		if !shape.SintShapesEqual(y.ShapeSints(), x.ShapeSints()) {
			t.Fatalf("output shape = %v, want %v", y.ShapeSints(), x.ShapeSints())
		}
		sink := arena.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{y.Node()}, nil, nil)
		items := schedule.CreateSchedule(sink, "webgpu")
		if len(items) == 0 {
			t.Fatal("expected non-empty schedule for symbolic opset 11 Softmax")
		}
	})
}

func TestHandleClip_HostAndComputedBounds(t *testing.T) {
	t.Run("host_int64_bounds", func(t *testing.T) {
		arena := uop.NewArena(1 << 12)
		x := tensor.NewLeaf(arena, []int64{4}, uop.Dtypes.Float32, "cpu")
		x.SetData([]float32{-2, 0, 2, 7})
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), HostInt64(0), HostInt64(5)},
		}
		out, err := handleClip(ctx)
		if err != nil {
			t.Fatalf("handleClip(HostInt64) err = %v", err)
		}
		got, _, _ := cpuEval(out[0].Tensor())
		want := []float32{0, 0, 2, 5}
		if !allClose(got, want, 1e-5) {
			t.Fatalf("Clip(HostInt64 0..5) = %v, want %v", got, want)
		}
	})

	t.Run("host_float64_bounds", func(t *testing.T) {
		arena := uop.NewArena(1 << 12)
		x := tensor.NewLeaf(arena, []int64{4}, uop.Dtypes.Float32, "cpu")
		x.SetData([]float32{-2, 0, 2, 7})
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), HostFloat64(-0.5), HostFloat64(2.5)},
		}
		out, err := handleClip(ctx)
		if err != nil {
			t.Fatalf("handleClip(HostFloat64) err = %v", err)
		}
		got, _, _ := cpuEval(out[0].Tensor())
		want := []float32{-0.5, 0, 2, 2.5}
		if !allClose(got, want, 1e-5) {
			t.Fatalf("Clip(HostFloat64 -0.5..2.5) = %v, want %v", got, want)
		}
	})

	t.Run("non_leaf_computed_device_bounds", func(t *testing.T) {
		arena := uop.NewArena(1 << 12)
		x := tensor.NewLeaf(arena, []int64{4}, uop.Dtypes.Float32, "cpu")
		x.SetData([]float32{-2, 0, 2, 7})
		a := tensor.NewLeaf(arena, []int64{}, uop.Dtypes.Float32, "cpu")
		a.SetData([]float32{-1})
		b := tensor.NewLeaf(arena, []int64{}, uop.Dtypes.Float32, "cpu")
		b.SetData([]float32{1.5})
		// Non-leaf computed scalar device tensors: Data() == nil.
		minT := a.Add(b) // 0.5
		maxT := b.Add(b) // 3.0
		if minT.Data() != nil || maxT.Data() != nil {
			t.Fatal("expected computed bounds to have nil Data()")
		}
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), Device(minT), Device(maxT)},
		}
		out, err := handleClip(ctx)
		if err != nil {
			t.Fatalf("handleClip(computed Device) err = %v", err)
		}
		got, _, _ := cpuEval(out[0].Tensor())
		want := []float32{0.5, 0.5, 2, 3}
		if !allClose(got, want, 1e-5) {
			t.Fatalf("Clip(computed 0.5..3.0) = %v, want %v", got, want)
		}
	})

	t.Run("optional_absent_min_only_max", func(t *testing.T) {
		arena := uop.NewArena(1 << 12)
		x := tensor.NewLeaf(arena, []int64{4}, uop.Dtypes.Float32, "cpu")
		x.SetData([]float32{-2, 0, 2, 7})
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), {}, HostFloat64(3)},
		}
		out, err := handleClip(ctx)
		if err != nil {
			t.Fatalf("handleClip(max only) err = %v", err)
		}
		got, _, _ := cpuEval(out[0].Tensor())
		want := []float32{-2, 0, 2, 3}
		if !allClose(got, want, 1e-5) {
			t.Fatalf("Clip(max=3) = %v, want %v", got, want)
		}
	})

	t.Run("non_scalar_bound_errors", func(t *testing.T) {
		arena := uop.NewArena(1 << 12)
		x := tensor.NewLeaf(arena, []int64{4}, uop.Dtypes.Float32, "cpu")
		x.SetData([]float32{-2, 0, 2, 7})
		bad := tensor.NewLeaf(arena, []int64{2}, uop.Dtypes.Float32, "cpu")
		ctx := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), Device(bad)},
		}
		if _, err := handleClip(ctx); err == nil {
			t.Fatal("expected error for non-scalar device Clip bound")
		}
		ctxHost := &HandlerCtx{
			Arena:  arena,
			Device: "cpu",
			Opset:  13,
			Node:   &Node{OpType: "Clip"},
			Inputs: []Value{Device(x), HostInts([]int64{0, 1})},
		}
		if _, err := handleClip(ctxHost); err == nil {
			t.Fatal("expected error for non-scalar host Clip bound")
		}
	})
}
