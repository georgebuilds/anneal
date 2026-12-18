package codegen_test

import (
	"testing"

	"github.com/georgebuilds/anneal/codegen"
	"github.com/georgebuilds/anneal/schedule"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func scheduleFirstItem(t *testing.T, a *uop.Arena, out *tensor.Tensor) schedule.ExecItem {
	t.Helper()
	sink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{out.Node()}, nil, nil)
	items := schedule.CreateSchedule(sink, "webgpu")
	if len(items) == 0 {
		t.Fatal("schedule produced 0 items")
	}
	return items[len(items)-1]
}

// TestTilableMatmulReduce_RejectsInvalidShapes verifies that OptTile and
// non-divisible OptLocal refuse reductions that violate emitTiledReduce's
// concrete 2D non-transposed row-major OpAdd matmul contract.
func TestTilableMatmulReduce_RejectsInvalidShapes(t *testing.T) {
	cases := []struct {
		name  string
		build func(t *testing.T) schedule.ExecItem
		// localL is a non-divisible local size on axis 0 (0 to skip OptLocal check).
		localL int
	}{
		{
			name: "1d_dot_product",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{32}, uop.Dtypes.Float32, "webgpu")
				y := tensor.NewLeaf(a, []int64{32}, uop.Dtypes.Float32, "webgpu")
				out := x.Mul(y).Sum([]int{0}, false)
				return scheduleFirstItem(t, a, out)
			},
		},
		{
			name: "matvec_1d_output",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{17, 32}, uop.Dtypes.Float32, "webgpu")
				v := tensor.NewLeaf(a, []int64{32}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(v))
			},
			localL: 16,
		},
		{
			name: "transposed_rhs_linear",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{17, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{48, 32}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w.T()))
			},
			localL: 16,
		},
		{
			name: "transposed_rhs_square",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 32}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w.T()))
			},
			localL: 12,
		},
		{
			name: "transposed_lhs",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{32, 17}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.T().Matmul(w))
			},
			localL: 16,
		},
		{
			name: "batched_3d_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{3, 17, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{3, 32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
			localL: 16,
		},
		{
			name: "batched_4d_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{2, 3, 17, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{2, 3, 32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
			localL: 16,
		},
		{
			name: "non_add_max_reduction",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{17, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu")
				xExp := x.Reshape([]int64{17, 32, 1}).Expand([]int64{17, 32, 48})
				wExp := w.Reshape([]int64{1, 32, 48}).Expand([]int64{17, 32, 48})
				out := xExp.Mul(wExp).Max([]int{1}, false)
				return scheduleFirstItem(t, a, out)
			},
			localL: 16,
		},
		{
			name: "multi_axis_reduction",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{17, 4, 8, 1}, uop.Dtypes.Float32, "webgpu").Expand([]int64{17, 4, 8, 32})
				w := tensor.NewLeaf(a, []int64{1, 4, 8, 32}, uop.Dtypes.Float32, "webgpu").Expand([]int64{17, 4, 8, 32})
				out := x.Mul(w).Sum([]int{1, 2}, false)
				return scheduleFirstItem(t, a, out)
			},
			localL: 16,
		},
		{
			name: "symbolic_M_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewSymbolicBatchInput(a, "n", 1, 64, []int64{32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
		},
		{
			name: "shrunk_lhs_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{20, 32}, uop.Dtypes.Float32, "webgpu").Shrink([][2]int64{{2, 19}, {0, 32}})
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
			localL: 16,
		},
		{
			name: "flipped_rhs_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{17, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu").Flip([]bool{true, false})
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
			localL: 16,
		},
		{
			name: "degenerate_M1_matmul",
			build: func(t *testing.T) schedule.ExecItem {
				a := uop.NewArena(1 << 15)
				x := tensor.NewLeaf(a, []int64{1, 32}, uop.Dtypes.Float32, "webgpu")
				w := tensor.NewLeaf(a, []int64{32, 48}, uop.Dtypes.Float32, "webgpu")
				return scheduleFirstItem(t, a, x.Matmul(w))
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			item := tc.build(t)
			tileOpt := codegen.Opt{Kind: codegen.OptTile, Axis: 0, Arg: 8}
			if got := codegen.ApplyOpt(item.Ast, tileOpt); got.Index() != item.Ast.Index() {
				t.Errorf("ApplyOpt(OptTile) transformed %s; want unchanged", tc.name)
			}
			if got := codegen.ApplyOptBufs(item.Ast, tileOpt, item.Bufs); got.Index() != item.Ast.Index() {
				t.Errorf("ApplyOptBufs(OptTile) transformed %s; want unchanged", tc.name)
			}
			for _, act := range codegen.ActionSpaceBufs(item.Ast, item.Bufs) {
				if act.Kind == codegen.OptTile {
					t.Errorf("ActionSpaceBufs proposed OptTile %+v for %s", act, tc.name)
				}
			}
			if tc.localL > 0 {
				locOpt := codegen.Opt{Kind: codegen.OptLocal, Axis: 0, Arg: tc.localL}
				if got := codegen.ApplyOpt(item.Ast, locOpt); got.Index() != item.Ast.Index() {
					t.Errorf("ApplyOpt(non-divisible OptLocal L=%d) transformed %s; want unchanged", tc.localL, tc.name)
				}
				if got := codegen.ApplyOptBufs(item.Ast, locOpt, item.Bufs); got.Index() != item.Ast.Index() {
					t.Errorf("ApplyOptBufs(non-divisible OptLocal L=%d) transformed %s; want unchanged", tc.localL, tc.name)
				}
			}
		})
	}
}

// TestTilableMatmulReduce_AllowsValid2DMatmul verifies that valid concrete 2D
// row-major OpAdd matmuls (including irregular extents and post-OptLocal/OptTile
// compositions) remain accepted and refuse double-tiling.
func TestTilableMatmulReduce_AllowsValid2DMatmul(t *testing.T) {
	item := matmulItem(t, 17, 35, 30)
	opts := []codegen.Opt{
		{Kind: codegen.OptLocal, Axis: 0, Arg: 16},
		{Kind: codegen.OptLocal, Axis: 0, Arg: 16},
		{Kind: codegen.OptTile, Axis: 0, Arg: 16},
	}
	opted := codegen.ApplyOpts(item, opts)
	if !codegen.KernelHasTiledReduce(opted.Ast) {
		t.Fatal("valid 2D irregular matmul [17,35]@[35,30] was not tiled")
	}
	// Second OptTile must be refused (no double-tiling).
	again := codegen.ApplyOptBufs(opted.Ast, codegen.Opt{Kind: codegen.OptTile, Axis: 0, Arg: 8}, item.Bufs)
	if again.Index() != opted.Ast.Index() {
		t.Error("second OptTile on already-tiled matmul must return sink unchanged")
	}
	// Rendering must succeed cleanly without panicking.
	res := codegen.RenderWGSL(opted)
	if res.WGSL == "" {
		t.Fatal("RenderWGSL produced empty WGSL for tiled 2D matmul")
	}
}
