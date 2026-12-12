package tensor_test

import (
	"testing"

	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

type scopeRecordingExecutor struct {
	id, generation uint64
	legacy         bool
}

func (d *scopeRecordingExecutor) BeginRealizeScope(_, _ uint64) { d.legacy = true }
func (*scopeRecordingExecutor) Close()                          {}
func (d *scopeRecordingExecutor) Run(_ []schedule.ExecItem, _ map[uint32][]float32) (map[uint32][]float32, error) {
	d.legacy = true
	return nil, nil
}

func (d *scopeRecordingExecutor) RunInRealizeScope(id, generation uint64, _ []schedule.ExecItem, _ map[uint32][]float32) (map[uint32][]float32, error) {
	d.id, d.generation = id, generation
	return nil, nil
}

func TestRealizeSubmitsScopeWithExecution(t *testing.T) {
	d := &scopeRecordingExecutor{}
	prior := tensor.DefaultExecutor
	tensor.DefaultExecutor = d
	t.Cleanup(func() { tensor.DefaultExecutor = prior })
	stateful := tensor.SetStatefulRealize(true)
	t.Cleanup(func() { tensor.SetStatefulRealize(stateful) })

	a := uop.NewArena(256)
	x := tensor.NewLeaf(a, []int64{2}, uop.Dtypes.Float32, "webgpu")
	x.SetData([]float32{2, 3})
	if err := tensor.Realize(x.Add(x)); err != nil {
		t.Fatal(err)
	}
	if d.legacy || d.id != a.RealizeID() || d.generation != a.RealizeGen() {
		t.Fatalf("execution scope = (%d, %d), legacy call = %v", d.id, d.generation, d.legacy)
	}
}
