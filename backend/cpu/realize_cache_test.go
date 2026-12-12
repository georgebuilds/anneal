package cpu_test

import (
	"slices"
	"testing"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestRealizeCPUCacheHitUsesUpdatedInputs(t *testing.T) {
	device, err := cpu.Open()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(device.Close)
	previous := tensor.DefaultExecutor
	tensor.DefaultExecutor = device
	t.Cleanup(func() { tensor.DefaultExecutor = previous })

	a := uop.NewArena(256)
	x := tensor.NewLeaf(a, []int64{2}, uop.Dtypes.Float32, "cpu")
	y := x.Add(x)
	for _, data := range [][]float32{{1, 2}, {4, 5}} {
		x.SetData(data)
		if err := tensor.Realize(y); err != nil {
			t.Fatal(err)
		}
		want := []float32{2 * data[0], 2 * data[1]}
		if !slices.Equal(y.Data(), want) {
			t.Fatalf("output = %v, want %v", y.Data(), want)
		}
	}
}

func TestRealizeCPUReturnsRequestedIntermediate(t *testing.T) {
	device, err := cpu.Open()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(device.Close)
	previous := tensor.DefaultExecutor
	tensor.DefaultExecutor = device
	t.Cleanup(func() { tensor.DefaultExecutor = previous })

	a := uop.NewArena(256)
	x := tensor.NewLeaf(a, []int64{2}, uop.Dtypes.Float32, "cpu")
	x.SetData([]float32{2, 3})
	y := x.Add(x).Contiguous()
	z := y.Mul(y)
	if err := tensor.Realize(z, y); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(y.Data(), []float32{4, 6}) || !slices.Equal(z.Data(), []float32{16, 36}) {
		t.Fatalf("output = %v and %v, want [4 6] and [16 36]", y.Data(), z.Data())
	}
}
