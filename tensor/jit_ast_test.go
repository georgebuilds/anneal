package tensor

import (
	"strings"
	"testing"

	"github.com/georgebuilds/anneal/codegen"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

type captureExecutor struct {
	wgsl         bool
	lastItems    []schedule.ExecItem
	lastSymItems []schedule.ExecItem
}

func (e *captureExecutor) CanRunWGSL() bool { return e.wgsl }
func (*captureExecutor) Close()             {}
func (e *captureExecutor) Run(items []schedule.ExecItem, _ map[uint32][]float32) (map[uint32][]float32, error) {
	e.lastItems = append([]schedule.ExecItem(nil), items...)
	return nil, nil
}
func (e *captureExecutor) RunSymbolic(items []schedule.ExecItem, _ map[uint32][]float32, _ map[string]int64) (map[uint32][]float32, error) {
	e.lastSymItems = append([]schedule.ExecItem(nil), items...)
	return nil, nil
}

func TestJITCaptureRetainsASTOnlyWhenNeeded(t *testing.T) {
	prev := DefaultExecutor
	t.Cleanup(func() { DefaultExecutor = prev })
	for _, wgsl := range []bool{false, true} {
		DefaultExecutor = &captureExecutor{wgsl: wgsl}
		a := uop.NewArena(128)
		x := NewLeaf(a, []int64{2}, uop.Dtypes.Float32, "webgpu")
		x.SetData([]float32{1, 2})
		jit := NewJIT()
		if err := jit.Realize(x.Add(x)); err != nil {
			t.Fatal(err)
		}
		if len(jit.items) != 1 || jit.items[0].WGSL == "" {
			t.Fatal("expected one pre-rendered kernel")
		}
		if jit.items[0].Ast.Valid() == wgsl {
			t.Fatalf("AST retained = %v for WGSL support = %v", jit.items[0].Ast.Valid(), wgsl)
		}
	}
}

func TestJITCapturePreservesBeamOptimizedKernels(t *testing.T) {
	prev := DefaultExecutor
	t.Cleanup(func() { DefaultExecutor = prev })
	codegen.BeamDiskCacheReset()
	t.Cleanup(codegen.BeamDiskCacheReset)

	exec := &captureExecutor{wgsl: true}
	DefaultExecutor = exec

	// Build reference matmul to compute SK and inject a tiled BEAM entry.
	refArena := uop.NewArena(1 << 15)
	refA := NewLeaf(refArena, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	refB := NewLeaf(refArena, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	refC := refA.Matmul(refB)
	refSink := refArena.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{refC.Node()}, nil, nil)
	refItems := schedule.CreateSchedule(refSink, "webgpu")
	if len(refItems) != 1 {
		t.Fatalf("expected 1 matmul kernel, got %d", len(refItems))
	}
	opts := []codegen.Opt{
		{Kind: codegen.OptLocal, Axis: 0, Arg: 8},
		{Kind: codegen.OptLocal, Axis: 0, Arg: 8},
		{Kind: codegen.OptTile, Axis: 0, Arg: 8},
	}
	rendered := codegen.RenderWGSL(codegen.ApplyOpts(refItems[0], opts))
	if !strings.Contains(rendered.WGSL, "var<workgroup>") {
		t.Fatalf("expected tiled WGSL to contain var<workgroup>")
	}
	codegen.BeamDiskCacheInject(codegen.KernelSK(refItems[0]), opts, codegen.BeamWGSLHash(rendered.WGSL))

	// Capture via JIT.Realize.
	jit := NewJIT()
	a1 := uop.NewArena(1 << 15)
	A1 := NewLeaf(a1, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	B1 := NewLeaf(a1, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	A1.SetData(make([]float32, 32*32))
	B1.SetData(make([]float32, 32*32))
	if err := jit.Realize(A1.Matmul(B1)); err != nil {
		t.Fatalf("JIT capture: %v", err)
	}
	if len(jit.items) != 1 || !strings.Contains(jit.items[0].WGSL, "var<workgroup>") {
		t.Fatalf("JIT.storeCapture dropped BEAM-optimized kernel; captured WGSL:\n%s", jit.items[0].WGSL)
	}

	// Replay on a fresh arena and verify the executor receives the BEAM-optimized kernel.
	a2 := uop.NewArena(1 << 15)
	A2 := NewLeaf(a2, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	B2 := NewLeaf(a2, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	A2.SetData(make([]float32, 32*32))
	B2.SetData(make([]float32, 32*32))
	if err := jit.Realize(A2.Matmul(B2)); err != nil {
		t.Fatalf("JIT replay: %v", err)
	}
	if _, replays := jit.JITStats(); replays != 1 {
		t.Fatalf("expected 1 replay, got %d", replays)
	}
	if len(exec.lastItems) != 1 || !strings.Contains(exec.lastItems[0].WGSL, "var<workgroup>") {
		t.Fatalf("JIT replay executed unoptimized WGSL:\n%s", exec.lastItems[0].WGSL)
	}
}

func TestJITSymbolicCapturePreservesBeamOptimizedKernels(t *testing.T) {
	prev := DefaultExecutor
	t.Cleanup(func() { DefaultExecutor = prev })
	codegen.BeamDiskCacheReset()
	t.Cleanup(codegen.BeamDiskCacheReset)

	exec := &captureExecutor{wgsl: true}
	DefaultExecutor = exec

	// Build a symbolic elementwise kernel with concrete inner axis 16 and inject OptLocal(1, 8).
	refArena := uop.NewArena(1 << 14)
	refX := NewSymbolicBatchInput(refArena, "n", 1, 8, []int64{16}, uop.Dtypes.Float32, "webgpu")
	refY := refX.Add(refX)
	refSink := refArena.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{refY.Node()}, nil, nil)
	refItems := schedule.CreateSchedule(refSink, "webgpu")
	if len(refItems) != 1 {
		t.Fatalf("expected 1 symbolic kernel, got %d", len(refItems))
	}
	opts := []codegen.Opt{{Kind: codegen.OptLocal, Axis: 1, Arg: 8}}
	rendered := codegen.RenderWGSL(codegen.ApplyOpts(refItems[0], opts))
	if rendered.LocalSize[0] != 8 {
		t.Fatalf("expected OptLocal(1, 8) to set LocalSize[0]=8, got %v", rendered.LocalSize)
	}
	codegen.BeamDiskCacheInject(codegen.KernelSK(refItems[0]), opts, codegen.BeamWGSLHash(rendered.WGSL))

	jit := NewJIT()
	a1 := uop.NewArena(1 << 14)
	x1 := NewSymbolicBatchInput(a1, "n", 1, 8, []int64{16}, uop.Dtypes.Float32, "webgpu")
	x1.SetData(make([]float32, 2*16))
	if err := jit.RealizeWithBinding(map[string]int64{"n": 2}, x1.Add(x1)); err != nil {
		t.Fatalf("JIT symbolic capture: %v", err)
	}
	if len(jit.items) != 1 || jit.items[0].LocalSize[0] != 8 {
		t.Fatalf("JIT symbolic storeCapture dropped BEAM LocalSize=8; got %v", jit.items[0].LocalSize)
	}

	a2 := uop.NewArena(1 << 14)
	x2 := NewSymbolicBatchInput(a2, "n", 1, 8, []int64{16}, uop.Dtypes.Float32, "webgpu")
	x2.SetData(make([]float32, 4*16))
	if err := jit.RealizeWithBinding(map[string]int64{"n": 4}, x2.Add(x2)); err != nil {
		t.Fatalf("JIT symbolic replay: %v", err)
	}
	if len(exec.lastSymItems) != 1 || exec.lastSymItems[0].LocalSize[0] != 8 {
		t.Fatalf("JIT symbolic replay ran unoptimized LocalSize %v, want 8", exec.lastSymItems[0].LocalSize)
	}
}
