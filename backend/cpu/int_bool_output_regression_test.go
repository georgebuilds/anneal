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

func TestCPUMixedDTypeSlotSharingAndBoolToIntCast(t *testing.T) {
	dev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = dev
	defer func() { tensor.DefaultExecutor = prev }()

	a := uop.NewArena(512)
	fa := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Float32, "cpu")
	fb := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Float32, "cpu")
	fa.SetData([]float32{1.5, 4.0, -2.5, 3.0})
	fb.SetData([]float32{2.0, 4.0, -3.0, 5.0})

	// 1. Fused float comparison cast directly to Int32 (Bool -> Int32 OpCast + float OpCmpLt in evalInt).
	ltCast := fa.CmpLt(fb).Cast(uop.Dtypes.Int32)

	// 2. Multi-kernel chain forcing mixed-dtype intermediates across contiguous boundaries:
	// Kernel A: Bool intermediate (fa < fb).Contiguous()
	// Kernel B: Int32 intermediate (> 2^24) conditioned on Kernel A's Bool intermediate, .Contiguous()
	// Kernel C: Float32 intermediate (fa + fb).Contiguous() reusing dead slots
	// Kernel D: Final Float32 + Cast(Int32 -> Float32) combination
	boolMid := fa.CmpLt(fb).Contiguous()
	bigTrue := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Int32, "cpu")
	bigFalse := tensor.NewLeaf(a, []int64{4}, uop.Dtypes.Int32, "cpu")
	bigTrue.SetData([]float32{
		math.Float32frombits(uint32(30000001)),
		math.Float32frombits(uint32(30000003)),
		math.Float32frombits(uint32(30000005)),
		math.Float32frombits(uint32(30000007)),
	})
	bigFalse.SetData([]float32{
		math.Float32frombits(uint32(10)),
		math.Float32frombits(uint32(20)),
		math.Float32frombits(uint32(30)),
		math.Float32frombits(uint32(40)),
	})
	intMid := tensor.Where(boolMid, bigTrue, bigFalse).Contiguous()
	fltMid := fa.Add(fb).Mul(fa).Contiguous()
	fltOut := fltMid.Add(fb)

	if err := tensor.Realize(ltCast, intMid, fltOut); err != nil {
		t.Fatalf("Realize mixed-dtype CPU kernels failed: %v", err)
	}

	wantCast := []int32{1, 0, 0, 1}
	for i, w := range wantCast {
		if got := int32(math.Float32bits(ltCast.Data()[i])); got != w {
			t.Errorf("ltCast[%d] = %d, want %d", i, got, w)
		}
	}
	wantInt := []int32{30000001, 20, 30, 30000007}
	for i, w := range wantInt {
		if got := int32(math.Float32bits(intMid.Data()[i])); got != w {
			t.Errorf("intMid[%d] = %d, want %d (exact > 2^24)", i, got, w)
		}
	}
	wantFlt := []float32{(1.5+2.0)*1.5 + 2.0, (4.0+4.0)*4.0 + 4.0, (-2.5-3.0)*(-2.5) - 3.0, (3.0+5.0)*3.0 + 5.0}
	for i, w := range wantFlt {
		if got := fltOut.Data()[i]; math.Abs(float64(got-w)) > 1e-5 {
			t.Errorf("fltOut[%d] = %v, want %v", i, got, w)
		}
	}
}
