package tensor_test

import (
	"testing"

	"github.com/georgebuilds/anneal/shape"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func TestConstScalarBoolStoresBoolArg(t *testing.T) {
	a := uop.NewArena(32)
	tr := tensor.ConstScalar(a, 1.0, uop.Dtypes.Bool, "cpu")
	fa := tensor.ConstScalar(a, 0.0, uop.Dtypes.Bool, "cpu")
	if b, ok := tr.Node().Arg().(bool); !ok || !b {
		t.Errorf("ConstScalar(1.0, Bool) arg = %v (%T), want bool(true)", tr.Node().Arg(), tr.Node().Arg())
	}
	if b, ok := fa.Node().Arg().(bool); !ok || b {
		t.Errorf("ConstScalar(0.0, Bool) arg = %v (%T), want bool(false)", fa.Node().Arg(), fa.Node().Arg())
	}
}

func TestBackwardAndJVPPadShrinkOnSymbolicShapes(t *testing.T) {
	// Concrete Pad and Shrink over a tensor with symbolic batch dim [n, 4]
	// previously panicked in shape.AsInts(srcSints).
	a := uop.NewArena(512)
	nVar := tensor.NewVariable(a, "n", 1, 8)
	x := tensor.NewSymbolicShape(a, []shape.Sint{nVar.Sint(), shape.Const(4)}, uop.Dtypes.Float32, "webgpu")

	padded := x.Pad([][2]int64{{0, 0}, {1, 2}})
	// Use ShrinkSints on axis 0 (symbolic upper bound n) + concrete axis 1,
	// exercising both Pad([][2]int64) on symbolic tensor AND ShrinkSintArg!
	shrunkSym := padded.ShrinkSints([][2]shape.Sint{
		{shape.Const(0), nVar.Sint()},
		{shape.Const(1), shape.Const(5)},
	})
	loss := shrunkSym.Sum([]int{0, 1}, false)

	grads := tensor.Backward(loss, []*tensor.Tensor{x})
	if grads[x] == nil {
		t.Fatal("Backward(Pad -> ShrinkSints on symbolic batch) returned nil gradient")
	}

	// Also test symbolic PadSintArg backward + JVP on both PadSintArg and ShrinkSintArg.
	padSym := x.PadSints([][2]shape.Sint{
		{nVar.Sint(), shape.Const(0)},
		{shape.Const(0), shape.Const(1)},
	})
	loss2 := padSym.Sum([]int{0, 1}, false)
	grads2 := tensor.Backward(loss2, []*tensor.Tensor{x})
	if grads2[x] == nil {
		t.Fatal("Backward(PadSints) returned nil gradient")
	}

	dx := tensor.NewSymbolicShape(a, []shape.Sint{nVar.Sint(), shape.Const(4)}, uop.Dtypes.Float32, "webgpu")
	pOut := x.PadSints([][2]shape.Sint{{nVar.Sint(), shape.Const(0)}, {shape.Const(1), shape.Const(1)}}).
		ShrinkSints([][2]shape.Sint{{shape.Const(0), nVar.Sint()}, {shape.Const(1), shape.Const(5)}})
	dy, err := tensor.JVP(pOut, []*tensor.Tensor{x}, []*tensor.Tensor{dx})
	if err != nil {
		t.Fatalf("JVP(PadSints -> ShrinkSints) error: %v", err)
	}
	if dy == nil {
		t.Fatal("JVP(PadSints -> ShrinkSints) returned nil tangent")
	}
}
