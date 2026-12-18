package schedule_test

import (
	"testing"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

// TestPadThenMinUsesPosInfIdentity verifies that OpPad followed directly by an
// OpMin reduction uses the OpMin identity (+Inf for floats), not 0, so positive
// values are not corrupted by padded positions.
func TestPadThenMinUsesPosInfIdentity(t *testing.T) {
	a := uop.NewArena(512)
	x := tensor.NewLeaf(a, []int64{3}, uop.Dtypes.Float32, "cpu")
	x.SetData([]float32{3, 5, 7})
	padded := x.Pad([][2]int64{{1, 2}})
	minOut := padded.Min([]int{0}, false)

	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{minOut.Node()}, nil, nil)
	items, outBufs := schedule.CreateScheduleWithOutputs(sink, "cpu")
	if len(items) == 0 {
		t.Fatal("expected non-empty schedule")
	}

	exec, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	defer exec.Close()
	res, err := exec.Run(items, map[uint32][]float32{
		x.Node().Index(): {3, 5, 7},
	})
	if err != nil {
		t.Fatalf("cpu exec failed: %v", err)
	}
	got := res[outBufs[0]]
	if len(got) != 1 || got[0] != 3 {
		t.Fatalf("Pad([3,5,7]).Min() = %v, want [3]", got)
	}
}
