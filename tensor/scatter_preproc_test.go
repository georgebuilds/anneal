package tensor_test

import (
	"runtime"
	"testing"
	"weak"

	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestScatterPreproc_ArenaGarbageCollected(t *testing.T) {
	registerOnTempArena := func() weak.Pointer[uop.Arena] {
		a := uop.NewArena(256)
		w := tensor.NewLeaf(a, []int64{8, 4}, uop.Dtypes.Float32, "cpu")
		idx := tensor.NewLeaf(a, []int64{3}, uop.Dtypes.Int32, "cpu")
		idx.SetData(i32sAsF32Bits([]int32{2, 0, 5}))
		loss := w.Gather(0, idx).Sum(nil, false)
		tensor.Backward(loss, []*tensor.Tensor{w})
		tensor.RunScatterPreprocessors(a)
		return weak.Make(a)
	}

	wp := registerOnTempArena()
	for i := 0; i < 10 && wp.Value() != nil; i++ {
		runtime.GC()
	}
	if wp.Value() != nil {
		t.Fatal("uop.Arena with registered scatter preprocessor was retained after going out of scope")
	}
}

func TestScatterPreproc_ClearedOnArenaReset(t *testing.T) {
	a := uop.NewArena(256)
	w := tensor.NewLeaf(a, []int64{8, 4}, uop.Dtypes.Float32, "cpu")
	idx := tensor.NewLeaf(a, []int64{3}, uop.Dtypes.Int32, "cpu")
	loss := w.Gather(0, idx).Sum(nil, false)
	tensor.Backward(loss, []*tensor.Tensor{w})

	// Before Reset, idx has no data so RunScatterPreprocessors would panic.
	// Reset must clear registered preprocessors along with arena nodes/leaves.
	a.Reset()
	tensor.RunScatterPreprocessors(a)
}

func TestScatterPreproc_NilArenaNoop(t *testing.T) {
	tensor.RunScatterPreprocessors(nil)
}
