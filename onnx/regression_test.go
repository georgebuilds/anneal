package onnx_test

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/codegen"
	"github.com/georgebuilds/anneal/onnx"
	onnxpb "github.com/georgebuilds/anneal/onnx/onnxpb"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func buildONNXModelBytes(t *testing.T, g *onnxpb.GraphProto) []byte {
	t.Helper()
	m := &onnxpb.ModelProto{
		IrVersion:   8,
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: "", Version: 17}},
		Graph:       g,
	}
	b, err := proto.Marshal(m)
	if err != nil {
		t.Fatalf("proto.Marshal: %v", err)
	}
	return b
}

func viFloat(name string, dims ...int64) *onnxpb.ValueInfoProto {
	return viTyped(name, onnxpb.TensorProto_FLOAT, dims...)
}

func viTyped(name string, dt onnxpb.TensorProto_DataType, dims ...int64) *onnxpb.ValueInfoProto {
	ds := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		ds[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}
	return &onnxpb.ValueInfoProto{
		Name: name,
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: int32(dt),
					Shape:    &onnxpb.TensorShapeProto{Dim: ds},
				},
			},
		},
	}
}

func TestONNXGatherIntegerInitializerRealizesOnRealBackend(t *testing.T) {
	cpuDev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = cpuDev
	defer func() { tensor.DefaultExecutor = prev }()

	// Embedding table [3, 2] indexed by INT64 initializer [2, 0, 1].
	// Previously INT64 initializer stored float32(1.0) = 0x3f800000 = 1065353216,
	// failing real backend execution!
	modelBytes := buildONNXModelBytes(t, &onnxpb.GraphProto{
		Name: "gather_init",
		Initializer: []*onnxpb.TensorProto{
			{
				Name:      "table",
				Dims:      []int64{3, 2},
				DataType:  int32(onnxpb.TensorProto_FLOAT),
				FloatData: []float32{10, 11, 20, 21, 30, 31},
			},
			{
				Name:      "idx",
				Dims:      []int64{3},
				DataType:  int32(onnxpb.TensorProto_INT64),
				Int64Data: []int64{2, 0, 1},
			},
		},
		Output: []*onnxpb.ValueInfoProto{viFloat("y", 3, 2)},
		Node: []*onnxpb.NodeProto{
			{
				OpType: "Gather",
				Input:  []string{"table", "idx"},
				Output: []string{"y"},
			},
		},
	})

	a := uop.NewArena(512)
	r, err := onnx.Import(modelBytes, a, "cpu")
	if err != nil {
		t.Fatalf("onnx.Import: %v", err)
	}
	outs, err := r.Run(nil)
	if err != nil {
		t.Fatalf("r.Run: %v", err)
	}
	y := outs["y"]
	if err := tensor.Realize(y); err != nil {
		t.Fatalf("Realize(y): %v", err)
	}
	want := []float32{30, 31, 10, 11, 20, 21}
	got := y.Data()
	for i, w := range want {
		if got[i] != w {
			t.Errorf("Gather output[%d] = %v, want %v (full=%v)", i, got[i], w, got)
		}
	}
}

func TestONNXLessOrEqualRendersValidBoolWGSLAndRealizes(t *testing.T) {
	cpuDev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = cpuDev
	defer func() { tensor.DefaultExecutor = prev }()

	modelBytes := buildONNXModelBytes(t, &onnxpb.GraphProto{
		Name:   "le_test",
		Input:  []*onnxpb.ValueInfoProto{viFloat("a", 4), viFloat("b", 4)},
		Output: []*onnxpb.ValueInfoProto{viTyped("y", onnxpb.TensorProto_BOOL, 4)},
		Node: []*onnxpb.NodeProto{
			{
				OpType: "LessOrEqual",
				Input:  []string{"a", "b"},
				Output: []string{"y"},
			},
		},
	})

	a := uop.NewArena(512)
	r, err := onnx.Import(modelBytes, a, "cpu")
	if err != nil {
		t.Fatalf("onnx.Import: %v", err)
	}
	inA := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Float32, "cpu")
	inB := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Float32, "cpu")
	inA.SetData([]float32{1, 3, 5, 2})
	inB.SetData([]float32{2, 3, 4, 2})

	outs, err := r.Run(map[string]*tensor.Tensor{"a": inA, "b": inB})
	if err != nil {
		t.Fatalf("r.Run: %v", err)
	}
	y := outs["y"]
	if err := tensor.Realize(y); err != nil {
		t.Fatalf("Realize(LessOrEqual) on CPU: %v", err)
	}
	want := []uint32{1, 1, 0, 1}
	for i, w := range want {
		if got := math.Float32bits(y.Data()[i]); got != w {
			t.Errorf("LessOrEqual[%d] = %d, want %d", i, got, w)
		}
	}

	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{y.Node()}, nil, nil)
	items := schedule.CreateSchedule(sink, "webgpu")
	rendered := codegen.RenderWGSL(items[0])
	if strings.Contains(rendered.WGSL, ": bool = 1") || strings.Contains(rendered.WGSL, " - (") {
		t.Errorf("LessOrEqual emitted invalid Bool WGSL (int literal or bool subtraction):\n%s", rendered.WGSL)
	}
}

func TestONNXConstantOfShapeDecodesRawDataFloat(t *testing.T) {
	cpuDev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = cpuDev
	defer func() { tensor.DefaultExecutor = prev }()

	raw := make([]byte, 4)
	binary.LittleEndian.PutUint32(raw, math.Float32bits(3.5))
	modelBytes := buildONNXModelBytes(t, &onnxpb.GraphProto{
		Name: "cos_raw",
		Initializer: []*onnxpb.TensorProto{
			{
				Name:      "sh",
				Dims:      []int64{2},
				DataType:  int32(onnxpb.TensorProto_INT64),
				Int64Data: []int64{2, 2},
			},
		},
		Output: []*onnxpb.ValueInfoProto{viFloat("y", 2, 2)},
		Node: []*onnxpb.NodeProto{
			{
				OpType: "ConstantOfShape",
				Input:  []string{"sh"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{
						Name: "value",
						Type: onnxpb.AttributeProto_TENSOR,
						T: &onnxpb.TensorProto{
							Dims:     []int64{1},
							DataType: int32(onnxpb.TensorProto_FLOAT),
							RawData:  raw,
						},
					},
				},
			},
		},
	})

	a := uop.NewArena(256)
	r, err := onnx.Import(modelBytes, a, "cpu")
	if err != nil {
		t.Fatalf("onnx.Import: %v", err)
	}
	outs, err := r.Run(nil)
	if err != nil {
		t.Fatalf("r.Run: %v", err)
	}
	y := outs["y"]
	if err := tensor.Realize(y); err != nil {
		t.Fatalf("Realize(ConstantOfShape): %v", err)
	}
	for i, v := range y.Data() {
		if v != 3.5 {
			t.Errorf("ConstantOfShape(raw_data=3.5)[%d] = %v, want 3.5", i, v)
		}
	}
}

func TestONNXHostRangeCapRejectsHugeAllocation(t *testing.T) {
	intConstNode := func(outName string, val int64) *onnxpb.NodeProto {
		return &onnxpb.NodeProto{
			OpType: "Constant",
			Output: []string{outName},
			Attribute: []*onnxpb.AttributeProto{
				{
					Name: "value",
					Type: onnxpb.AttributeProto_TENSOR,
					T: &onnxpb.TensorProto{
						Dims:      []int64{},
						DataType:  int32(onnxpb.TensorProto_INT64),
						Int64Data: []int64{val},
					},
				},
			},
		}
	}
	modelBytes := buildONNXModelBytes(t, &onnxpb.GraphProto{
		Name:   "huge_range",
		Output: []*onnxpb.ValueInfoProto{viFloat("y", 4)},
		Node: []*onnxpb.NodeProto{
			intConstNode("s", 0),
			intConstNode("l", 1<<30),
			intConstNode("d", 1),
			{
				OpType: "Range",
				Input:  []string{"s", "l", "d"},
				Output: []string{"r"},
			},
			{
				OpType: "ConstantOfShape",
				Input:  []string{"r"},
				Output: []string{"y"},
			},
		},
	})
	a := uop.NewArena(128)
	r, err := onnx.Import(modelBytes, a, "cpu")
	if err != nil {
		t.Fatalf("onnx.Import: %v", err)
	}
	_, err = r.Run(nil)
	if err == nil || !strings.Contains(err.Error(), "exceeds host limit") {
		t.Fatalf("expected huge host Range(0, 1<<30, 1) to fail with 'exceeds host limit', got %v", err)
	}
}
