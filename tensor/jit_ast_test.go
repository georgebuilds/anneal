package tensor

import (
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/uop"
)

type captureExecutor struct {
	wgsl bool
}

func (e captureExecutor) CanRunWGSL() bool { return e.wgsl }
func (captureExecutor) Close()             {}
func (captureExecutor) Run(_ []schedule.ExecItem, _ map[uint32][]float32) (map[uint32][]float32, error) {
	return nil, nil
}

func TestJITCaptureRetainsASTOnlyWhenNeeded(t *testing.T) {
	prev := DefaultExecutor
	t.Cleanup(func() { DefaultExecutor = prev })
	for _, wgsl := range []bool{false, true} {
		DefaultExecutor = captureExecutor{wgsl: wgsl}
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
