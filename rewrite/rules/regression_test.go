package rules_test

import (
	"math"
	"testing"

	"github.com/georgebuilds/anneal/rewrite"
	"github.com/georgebuilds/anneal/rewrite/rules"
	"github.com/georgebuilds/anneal/uop"
)

func TestSelfCancellationFloatAndZeroSafety(t *testing.T) {
	a := arena()
	fx := a.New(uop.OpDefineVar, uop.Dtypes.Float32, nil, uop.VarArg{Name: "fx"}, nil)

	// Float x - x must NOT fold to 0 (NaN - NaN and Inf - Inf are NaN, and float OpConst must never carry int64).
	subF := a.New(uop.OpSub, uop.Dtypes.Float32, []uop.UOp{fx, fx}, nil, nil)
	if r := sym(subF); r.Op() != uop.OpSub {
		t.Errorf("float Sub(x, x) folded to op=%v arg=%v (%T), want unchanged OpSub", r.Op(), r.Arg(), r.Arg())
	}

	// Float x != x must NOT fold to false (NaN != NaN is true).
	neF := a.New(uop.OpCmpNe, uop.Dtypes.Bool, []uop.UOp{fx, fx}, nil, nil)
	if r := sym(neF); r.Op() != uop.OpCmpNe {
		t.Errorf("float CmpNe(x, x) folded to op=%v arg=%v, want unchanged OpCmpNe", r.Op(), r.Arg())
	}

	// Float x < x IS always false in IEEE-754 (even for NaN and Inf).
	ltF := a.New(uop.OpCmpLt, uop.Dtypes.Bool, []uop.UOp{fx, fx}, nil, nil)
	if r := sym(ltF); r.Op() != uop.OpConst || r.Arg() != false {
		t.Errorf("float CmpLt(x, x) = op=%v arg=%v, want Const(false)", r.Op(), r.Arg())
	}

	// Zero constant and zero-spanning intervals must NOT fold x // x or x % x.
	z := ci(a, 0)
	if r := sym(idiv(a, z, z)); r.Op() == uop.OpConst {
		t.Errorf("0 // 0 folded to Const(%v), want unfolded OpIDiv", r.Arg())
	}
	if r := sym(mod(a, z, z)); r.Op() == uop.OpConst {
		t.Errorf("0 %% 0 folded to Const(%v), want unfolded OpMod", r.Arg())
	}

	spanZero := a.DefineVar("k", 0, 4)
	if r := sym(idiv(a, spanZero, spanZero)); r.Op() == uop.OpConst {
		t.Errorf("[0,4] // [0,4] folded to Const(%v), want unfolded OpIDiv", r.Arg())
	}
	if r := sym(mod(a, spanZero, spanZero)); r.Op() == uop.OpConst {
		t.Errorf("[0,4] %% [0,4] folded to Const(%v), want unfolded OpMod", r.Arg())
	}

	// Strictly positive and strictly negative intervals DO fold x // x -> 1 and x % x -> 0.
	pos := a.DefineVar("p", 1, 8)
	if r := sym(idiv(a, pos, pos)); r.Op() != uop.OpConst || r.Arg() != int64(1) {
		t.Errorf("[1,8] // [1,8] = op=%v arg=%v, want Const(1)", r.Op(), r.Arg())
	}
	if r := sym(mod(a, pos, pos)); r.Op() != uop.OpConst || r.Arg() != int64(0) {
		t.Errorf("[1,8] %% [1,8] = op=%v arg=%v, want Const(0)", r.Op(), r.Arg())
	}
	neg := a.DefineVar("n", -8, -1)
	if r := sym(idiv(a, neg, neg)); r.Op() != uop.OpConst || r.Arg() != int64(1) {
		t.Errorf("[-8,-1] // [-8,-1] = op=%v arg=%v, want Const(1)", r.Op(), r.Arg())
	}

	// Differential check: Symbolic and SymbolicV0 remain bit-identical on all cases.
	for _, u := range []uop.UOp{subF, neF, ltF, idiv(a, z, z), idiv(a, spanZero, spanZero), idiv(a, pos, pos)} {
		if rewrite.GraphRewrite(u, rules.Symbolic) != rewrite.GraphRewrite(u, rules.SymbolicV0) {
			t.Errorf("Symbolic and SymbolicV0 diverged on %v", u)
		}
	}
}

func TestCmpUOpVarArgAndRangeArgOrderInvariance(t *testing.T) {
	// Arena 1: allocate "b" before "a".
	a1 := arena()
	vb1 := a1.DefineVar("b", 1, 8)
	va1 := a1.DefineVar("a", 1, 8)
	sum1 := sym(add(a1, vb1, va1))

	// Arena 2: allocate "a" before "b".
	a2 := arena()
	va2 := a2.DefineVar("a", 1, 8)
	vb2 := a2.DefineVar("b", 1, 8)
	sum2 := sym(add(a2, vb2, va2))

	n1 := sum1.Src(0).Arg().(uop.VarArg).Name
	n2 := sum2.Src(0).Arg().(uop.VarArg).Name
	if n1 != "a" || n2 != "a" {
		t.Errorf("canonical DefineVar order leaked arena allocation order: arena1 src[0]=%q, arena2 src[0]=%q (want both \"a\")", n1, n2)
	}

	// Same check for OpRange with RangeArg{ID: 0} vs RangeArg{ID: 1}.
	r1hi := a1.New(uop.OpRange, uop.Dtypes.Int32, []uop.UOp{ci(a1, 4)}, uop.RangeArg{ID: 1, Type: uop.AxisLoop}, nil)
	r1lo := a1.New(uop.OpRange, uop.Dtypes.Int32, []uop.UOp{ci(a1, 4)}, uop.RangeArg{ID: 0, Type: uop.AxisLoop}, nil)
	rsum1 := sym(add(a1, r1hi, r1lo))

	r2lo := a2.New(uop.OpRange, uop.Dtypes.Int32, []uop.UOp{ci(a2, 4)}, uop.RangeArg{ID: 0, Type: uop.AxisLoop}, nil)
	r2hi := a2.New(uop.OpRange, uop.Dtypes.Int32, []uop.UOp{ci(a2, 4)}, uop.RangeArg{ID: 1, Type: uop.AxisLoop}, nil)
	rsum2 := sym(add(a2, r2hi, r2lo))

	id1 := rsum1.Src(0).Arg().(uop.RangeArg).ID
	id2 := rsum2.Src(0).Arg().(uop.RangeArg).ID
	if id1 != 0 || id2 != 0 {
		t.Errorf("canonical RangeArg order leaked arena allocation order: arena1 src[0].ID=%d, arena2 src[0].ID=%d (want both 0)", id1, id2)
	}
}

func TestBoundsOfWideZeroSpanningIDivAndMinInt64Fold(t *testing.T) {
	a := arena()
	num := ci64(a, 100)
	// [-3.5e9, 3.5e9] spans 0, but (-3.5e9)*(3.5e9) overflows int64 to positive!
	lo := ci64(a, -3_500_000_000)
	hi := ci64(a, 3_500_000_001)
	div := a.New(uop.OpDefineVar, uop.Dtypes.Int64, []uop.UOp{lo, hi}, uop.VarArg{Name: "w"}, nil)
	q := a.New(uop.OpIDiv, uop.Dtypes.Int64, []uop.UOp{num, div}, nil, nil)
	if b := rules.BoundsOf(q); b.Valid {
		t.Errorf("BoundsOf(100 // [-3.5e9, 3.5e9]) = %+v, want Valid=false because divisor spans zero", b)
	}

	// MinInt64 / -1 and MinInt64 % -1 constant folding must not trap or panic.
	minC := ci64(a, math.MinInt64)
	neg1 := ci64(a, -1)
	modNode := a.New(uop.OpMod, uop.Dtypes.Int64, []uop.UOp{minC, neg1}, nil, nil)
	rm := sym(modNode)
	if rm.Op() != uop.OpConst || rm.Arg() != int64(0) {
		t.Errorf("MinInt64 %% -1 = op=%v arg=%v, want Const(0)", rm.Op(), rm.Arg())
	}
	divNode := a.New(uop.OpIDiv, uop.Dtypes.Int64, []uop.UOp{minC, neg1}, nil, nil)
	_ = sym(divNode) // must not panic
}
