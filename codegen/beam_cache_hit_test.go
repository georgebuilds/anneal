package codegen_test

import (
	"strings"
	"testing"

	"github.com/georgebuilds/anneal/codegen"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

// TestBeamApplyToItems_AppliesOnScheduleCacheHit verifies that a schedule-cache
// hit carrying pre-rendered unoptimized WGSL (CachedWGSL=true) still goes
// through BeamApplyToItems and gets the BEAM-optimized kernel.
func TestBeamApplyToItems_AppliesOnScheduleCacheHit(t *testing.T) {
	codegen.BeamDiskCacheReset()
	t.Cleanup(codegen.BeamDiskCacheReset)

	a := uop.NewArena(1 << 15)
	A := tensor.NewLeaf(a, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	B := tensor.NewLeaf(a, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
	C := A.Matmul(B)
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{C.Node()}, nil, nil)

	// First call populates arenaSchedCache with pre-BEAM WGSL; second call hits
	// the cache and returns items with CachedWGSL=true.
	_ = schedule.CreateSchedule(sink, "webgpu")
	cachedItems := schedule.CreateSchedule(sink, "webgpu")
	if len(cachedItems) != 1 {
		t.Fatalf("expected 1 kernel, got %d", len(cachedItems))
	}
	if !cachedItems[0].CachedWGSL {
		t.Fatal("expected second CreateSchedule call to return CachedWGSL=true")
	}

	opts := []codegen.Opt{
		{Kind: codegen.OptLocal, Axis: 0, Arg: 8},
		{Kind: codegen.OptLocal, Axis: 0, Arg: 8},
		{Kind: codegen.OptTile, Axis: 0, Arg: 8},
	}
	optedRef := codegen.ApplyOpts(cachedItems[0], opts)
	rendered := codegen.RenderWGSL(optedRef)
	if !strings.Contains(rendered.WGSL, "var<workgroup>") {
		t.Fatalf("expected tiled WGSL to contain var<workgroup>; got:\n%s", rendered.WGSL)
	}

	sk := codegen.KernelSK(cachedItems[0])
	codegen.BeamDiskCacheInject(sk, opts, codegen.BeamWGSLHash(rendered.WGSL))

	got := codegen.BeamApplyToItems(cachedItems, nil, nil)
	if !strings.Contains(got[0].WGSL, "var<workgroup>") {
		t.Fatalf("BeamApplyToItems skipped CachedWGSL schedule-cache hit; got unoptimized WGSL:\n%s", got[0].WGSL)
	}
	if got[0].CachedWGSL {
		t.Error("opted item should have CachedWGSL cleared by SetAst")
	}
}
