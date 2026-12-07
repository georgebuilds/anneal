package nn_test

import (
	"math"
	"testing"

	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/tensor/nn"
	"github.com/georgebuilds/anneal/uop"
)

func TestForwardKVStepClampsHighAttentionScoresLikeForward(t *testing.T) {
	cpuDev, err := cpu.Open()
	if err != nil {
		t.Fatalf("cpu.Open: %v", err)
	}
	prev := tensor.DefaultExecutor
	tensor.DefaultExecutor = cpuDev
	defer func() { tensor.DefaultExecutor = prev }()

	a := uop.NewArena(4096)
	// nEmbd=4, nHead=1, blockSize=2 -> D=4, invSqrtD=0.5.
	// Setting Q and K projections large produces scaled scores > 100 (> 88.7 f32 exp overflow),
	// where Forward clamps to 40 and stays finite while ForwardKVStep previously overflowed to NaN.
	att := nn.NewCausalSelfAttention(a, 4, 1, 2)
	// Point all params at "cpu" and load large weights so Q.K^T / sqrt(D) exceeds 100.
	qkvW := make([]float32, 12*4)
	for i := range qkvW {
		qkvW[i] = 10.0
	}
	qkvB := make([]float32, 12)
	projW := make([]float32, 4*4)
	for i := 0; i < 4; i++ {
		projW[i*4+i] = 1.0
	}
	projB := make([]float32, 4)
	att.QKV.Weight.T.SetData(qkvW)
	att.QKV.Bias.T.SetData(qkvB)
	att.Proj.Weight.T.SetData(projW)
	att.Proj.Bias.T.SetData(projB)

	xFull := tensor.NewLeaf(a, []int64{1, 2, 4}, uop.Dtypes.Float32, "webgpu")
	xFull.SetData([]float32{
		1, 1, 1, 1,
		2, -1, 0.5, 1,
	})
	yFull := att.Forward(xFull)
	if err := tensor.Realize(yFull); err != nil {
		t.Fatalf("Realize(Forward): %v", err)
	}

	// Step 0 -> populate cache entry 0, then step 1 -> query against [k0, k1].
	kCache := tensor.NewLeaf(a, []int64{1, 1, 2, 4}, uop.Dtypes.Float32, "webgpu")
	vCache := tensor.NewLeaf(a, []int64{1, 1, 2, 4}, uop.Dtypes.Float32, "webgpu")
	kCache.SetData(make([]float32, 8))
	vCache.SetData(make([]float32, 8))

	x0 := tensor.NewLeaf(a, []int64{1, 1, 4}, uop.Dtypes.Float32, "webgpu")
	x0.SetData([]float32{1, 1, 1, 1})
	p0 := tensor.NewLeaf(a, []int64{1, 1, 2, 1}, uop.Dtypes.Float32, "webgpu")
	p0.SetData([]float32{1, 0})
	m0 := tensor.NewLeaf(a, []int64{1, 1, 1, 2}, uop.Dtypes.Float32, "webgpu")
	m0.SetData([]float32{1, 0})
	_, k0, v0 := att.ForwardKVStep(x0, kCache, vCache, p0, m0)
	if err := tensor.Realize(k0, v0); err != nil {
		t.Fatalf("Realize(step0): %v", err)
	}

	kCache1 := tensor.NewLeaf(a, []int64{1, 1, 2, 4}, uop.Dtypes.Float32, "webgpu")
	vCache1 := tensor.NewLeaf(a, []int64{1, 1, 2, 4}, uop.Dtypes.Float32, "webgpu")
	kcData := make([]float32, 8)
	vcData := make([]float32, 8)
	copy(kcData[:4], k0.Data())
	copy(vcData[:4], v0.Data())
	kCache1.SetData(kcData)
	vCache1.SetData(vcData)

	x1 := tensor.NewLeaf(a, []int64{1, 1, 4}, uop.Dtypes.Float32, "webgpu")
	x1.SetData([]float32{2, -1, 0.5, 1})
	p1 := tensor.NewLeaf(a, []int64{1, 1, 2, 1}, uop.Dtypes.Float32, "webgpu")
	p1.SetData([]float32{0, 1})
	m1 := tensor.NewLeaf(a, []int64{1, 1, 1, 2}, uop.Dtypes.Float32, "webgpu")
	m1.SetData([]float32{1, 1})
	y1, _, _ := att.ForwardKVStep(x1, kCache1, vCache1, p1, m1)
	if err := tensor.Realize(y1); err != nil {
		t.Fatalf("Realize(step1): %v", err)
	}

	got := y1.Data()
	want := yFull.Data()[4:8]
	for i := 0; i < 4; i++ {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("ForwardKVStep[%d] = %v (overflowed without score clamp!), want %v", i, got[i], want[i])
		}
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			t.Errorf("ForwardKVStep[%d] = %v, want Forward[%d] = %v", i, got[i], i, want[i])
		}
	}
}
