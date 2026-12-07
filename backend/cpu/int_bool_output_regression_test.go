package cpu_test

import (
	"math"
	"testing"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestCPUInt32AndBoolKernelOutputs(t *testing.T) {
	dev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = dev
	defer func() { tensor.DefaultExecutor = prev }()

	a := uop.NewArena(256)
	x := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Int32, "cpu")
	y := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Int32, "cpu")
	negThree := int32(-3)
	x.SetData([]float32{
		math.Float32frombits(uint32(10)),
		math.Float32frombits(uint32(negThree)),
		math.Float32frombits(uint32(100000000)),
		math.Float32frombits(uint32(7)),
	})
	y.SetData([]float32{
		math.Float32frombits(uint32(5)),
		math.Float32frombits(uint32(10)),
		math.Float32frombits(uint32(23456789)),
		math.Float32frombits(uint32(7)),
	})
	sum := x.Add(y)
	cmp := x.CmpEq(y)
	if err := tensor.Realize(sum, cmp); err != nil {
		t.Fatalf("Realize(Int32 sum, Bool cmp) on CPU failed: %v", err)
	}

	wantSum := []int32{15, 7, 123456789, 14}
	for i, w := range wantSum {
		got := int32(math.Float32bits(sum.Data()[i]))
		if got != w {
			t.Errorf("Int32 sum[%d] = %d, want %d", i, got, w)
		}
	}
	wantCmp := []uint32{0, 0, 0, 1}
	for i, w := range wantCmp {
		got := math.Float32bits(cmp.Data()[i])
		if got != w {
			t.Errorf("Bool cmp[%d] bits = %d, want %d", i, got, w)
		}
	}
}
