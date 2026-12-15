package onnx

import (
	"fmt"

	onnxpb "github.com/georgebuilds/anneal/onnx/onnxpb"
	"github.com/georgebuilds/anneal/shape"
	"github.com/georgebuilds/anneal/tensor"
	"github.com/georgebuilds/anneal/uop"
)

func handleAdd(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Add")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.Add(b))}, nil
}

func handleSub(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Sub")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.Sub(b))}, nil
}

func handleMul(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Mul")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.Mul(b))}, nil
}

func handleDiv(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Div")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.Div(b))}, nil
}

// handlePow uses primitive log2/exp2 to express x^y = exp2(y * log2(x)) for
// the float case. Integer exponents over float bases are supported by the
// same expansion.
func handlePow(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Pow")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.Log2().Mul(b).Exp2())}, nil
}

func handleSqrt(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Sqrt")
	if err != nil {
		return nil, err
	}
	return []Value{Device(x.Sqrt())}, nil
}

func handleNeg(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Neg")
	if err != nil {
		return nil, err
	}
	return []Value{Device(x.Neg())}, nil
}

// handleTanh composes tanh via nn primitive.
func handleTanh(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Tanh")
	if err != nil {
		return nil, err
	}
	// tanh(x) = 2*sigmoid(2x) - 1
	two := tensor.FullSints(ctx.Arena, x.ShapeSints(), 2.0, x.DType(), x.Device())
	one := tensor.FullSints(ctx.Arena, x.ShapeSints(), 1.0, x.DType(), x.Device())
	twoX := two.Mul(x)
	sig := sigmoid(ctx, twoX)
	return []Value{Device(two.Mul(sig).Sub(one))}, nil
}

// sigmoid(x) = 1 / (1 + exp(-x))
func sigmoid(ctx *HandlerCtx, x *tensor.Tensor) *tensor.Tensor {
	one := tensor.FullSints(ctx.Arena, x.ShapeSints(), 1.0, x.DType(), x.Device())
	return one.Div(one.Add(x.Neg().Exp()))
}

func handleSigmoid(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Sigmoid")
	if err != nil {
		return nil, err
	}
	return []Value{Device(sigmoid(ctx, x))}, nil
}

// handleRelu composes max(x, 0).
func handleRelu(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Relu")
	if err != nil {
		return nil, err
	}
	zero := tensor.FullSints(ctx.Arena, x.ShapeSints(), 0.0, x.DType(), x.Device())
	return []Value{Device(x.Maximum(zero))}, nil
}

// handleClip composes min(max(x, min_), max_). Opset >= 11 reads optional
// scalar min/max from inputs[1]/inputs[2]; opset <= 10 reads them as
// attributes. Unspecified bounds leave that side unclamped.
func handleClip(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Clip")
	if err != nil {
		return nil, err
	}
	var minT, maxT *tensor.Tensor
	if ctx.Opset >= 11 {
		// inputs[1] = min, inputs[2] = max (both optional / absent if "")
		if len(ctx.Inputs) >= 2 {
			minT, err = clipBoundTensor(ctx, x, ctx.Inputs[1], "min")
			if err != nil {
				return nil, err
			}
		}
		if len(ctx.Inputs) >= 3 {
			maxT, err = clipBoundTensor(ctx, x, ctx.Inputs[2], "max")
			if err != nil {
				return nil, err
			}
		}
	} else {
		if attr, ok := ctx.Node.Attrs["min"]; ok {
			minT = tensor.FullSints(ctx.Arena, x.ShapeSints(), attr.Float(-1.0e38), x.DType(), x.Device())
		}
		if attr, ok := ctx.Node.Attrs["max"]; ok {
			maxT = tensor.FullSints(ctx.Arena, x.ShapeSints(), attr.Float(1.0e38), x.DType(), x.Device())
		}
	}
	clipped := x
	if minT != nil {
		clipped = clipped.Maximum(minT)
	}
	if maxT != nil {
		clipped = clipped.Minimum(maxT)
	}
	return []Value{Device(clipped)}, nil
}

// isScalarSints reports whether sh represents a single scalar element (rank-0
// or every dimension concrete 1).
func isScalarSints(sh []shape.Sint) bool {
	for _, d := range sh {
		v, ok := d.ConstValue()
		if !ok || v != 1 {
			return false
		}
	}
	return true
}

// clipBoundTensor converts an optional ONNX Clip min/max input (Host scalar or
// leaf/computed Device scalar) into a tensor matching x's shape and dtype.
// Returns (nil, nil) when the optional input is absent (KindUnset).
func clipBoundTensor(ctx *HandlerCtx, x *tensor.Tensor, v Value, name string) (*tensor.Tensor, error) {
	switch v.Kind {
	case KindUnset:
		return nil, nil
	case KindHostFloat64:
		return tensor.FullSints(ctx.Arena, x.ShapeSints(), v.Float64(), x.DType(), x.Device()), nil
	case KindHostInt64:
		return tensor.FullSints(ctx.Arena, x.ShapeSints(), float64(v.Int64()), x.DType(), x.Device()), nil
	case KindHostFloats:
		if len(v.Floats()) != 1 {
			return nil, fmt.Errorf("clip: host %s bound must be scalar, got len %d", name, len(v.Floats()))
		}
		return tensor.FullSints(ctx.Arena, x.ShapeSints(), v.Floats()[0], x.DType(), x.Device()), nil
	case KindHostInts:
		if len(v.Ints()) != 1 {
			return nil, fmt.Errorf("clip: host %s bound must be scalar, got len %d", name, len(v.Ints()))
		}
		return tensor.FullSints(ctx.Arena, x.ShapeSints(), float64(v.Ints()[0]), x.DType(), x.Device()), nil
	case KindHostSints:
		if len(v.Sints()) != 1 {
			return nil, fmt.Errorf("clip: host %s bound must be scalar, got len %d", name, len(v.Sints()))
		}
		cv, ok := v.Sints()[0].ConstValue()
		if !ok {
			return nil, fmt.Errorf("clip: symbolic host %s bound is unsupported", name)
		}
		return tensor.FullSints(ctx.Arena, x.ShapeSints(), float64(cv), x.DType(), x.Device()), nil
	case KindDevice:
		tBound := v.Tensor()
		if !isScalarSints(tBound.ShapeSints()) {
			return nil, fmt.Errorf("clip: device %s bound must be scalar, got shape %v", name, tBound.ShapeSints())
		}
		if d := tBound.Data(); len(d) >= 1 {
			val := decodeLeafScalarToFloat64(tBound.DType(), d[0])
			return tensor.FullSints(ctx.Arena, x.ShapeSints(), val, x.DType(), x.Device()), nil
		}
		if tBound.DType() != x.DType() {
			tBound = tBound.Cast(x.DType())
		}
		if len(tBound.ShapeSints()) > len(x.ShapeSints()) {
			tBound = tBound.ReshapeSints(nil)
		}
		return tensor.BroadcastToSints(tBound, x.ShapeSints()), nil
	default:
		return nil, fmt.Errorf("clip: unsupported %s bound kind %d", name, v.Kind)
	}
}

// handleCast emits a Cast graph node to the dtype named by `to`.
func handleCast(ctx *HandlerCtx) ([]Value, error) {
	x, err := oneTensorInput(ctx, "Cast")
	if err != nil {
		return nil, err
	}
	to := onnxpb.TensorProto_DataType(ctx.Node.Attrs["to"].Int(int64(onnxpb.TensorProto_FLOAT)))
	dt, _, _, ok := onnxDType(int32(to))
	if !ok {
		return nil, fmt.Errorf("cast: unsupported `to` dtype %v", to)
	}
	return []Value{Device(x.Cast(dt))}, nil
}

// handleEqual emits an element-wise equality (CmpEq) producing a bool tensor.
func handleEqual(ctx *HandlerCtx) ([]Value, error) {
	a, b, err := twoTensorInputs(ctx, "Equal")
	if err != nil {
		return nil, err
	}
	return []Value{Device(a.CmpEq(b))}, nil
}

// ── helpers ──────────────────────────────────────────────────────────────────

func oneTensorInput(ctx *HandlerCtx, name string) (*tensor.Tensor, error) {
	if len(ctx.Inputs) < 1 {
		return nil, fmt.Errorf("%s: expected ≥ 1 input, got %d", name, len(ctx.Inputs))
	}
	if !ctx.Inputs[0].IsDevice() {
		return nil, fmt.Errorf("%s: input 0 is not a device tensor", name)
	}
	return ctx.Inputs[0].Tensor(), nil
}

func twoTensorInputs(ctx *HandlerCtx, name string) (*tensor.Tensor, *tensor.Tensor, error) {
	if len(ctx.Inputs) < 2 {
		return nil, nil, fmt.Errorf("%s: expected ≥ 2 inputs, got %d", name, len(ctx.Inputs))
	}
	if !ctx.Inputs[0].IsDevice() || !ctx.Inputs[1].IsDevice() {
		return nil, nil, fmt.Errorf("%s: inputs are not device tensors", name)
	}
	return ctx.Inputs[0].Tensor(), ctx.Inputs[1].Tensor(), nil
}

var _ = uop.Dtypes // keep uop import alive for future uses
