package shape

import (
	"math"
	"testing"

	"github.com/georgebuilds/anneal/uop"
)

func TestPermuteRejectsDuplicateAndOutOfRangeAxes(t *testing.T) {
	v := NewContiguousView(ss(2, 3, 4))

	badOrders := [][]int{
		{0, 0, 2},
		{1, 1, 1},
		{0, 1, 3},
		{-1, 1, 2},
	}
	for _, order := range badOrders {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("Permute(%v) on rank-3 view did not panic", order)
				}
			}()
			_ = v.Permute(order)
		}()
	}
}

func TestResolveNonNegNegativeModAndWideDivisorOverflow(t *testing.T) {
	a := uop.NewArena(64)
	// Variable v in [-5, 3] can produce negative truncating remainder v % 4 in Go/WGSL.
	negVar := SymInt{Node: a.DefineVar("v", -5, 3)}
	rem := Mod(negVar, ConstInt{V: 4})
	if ResolveNonNeg(rem) {
		t.Errorf("ResolveNonNeg(Mod([-5,3], 4)) = true, want false because dividend can be negative")
	}

	// Positive dividend [1, 7] % 4 remains provably non-negative.
	posVar := SymInt{Node: a.DefineVar("p", 1, 7)}
	if !ResolveNonNeg(Mod(posVar, ConstInt{V: 4})) {
		t.Errorf("ResolveNonNeg(Mod([1,7], 4)) = false, want true")
	}

	// Wide zero-spanning divisor [-3_500_000_000, 3_500_000_000] includes 0;
	// b.min * b.max would overflow int64 to positive if unchecked.
	wideDiv := SymInt{Node: a.DefineVar("w", -3_500_000_000, 3_500_000_000)}
	q := IDiv(ConstInt{V: 10}, wideDiv)
	if ResolveNonNeg(q) {
		t.Errorf("ResolveNonNeg(10 // [-3.5e9, 3.5e9]) = true, want false (divisor spans zero)")
	}

	// Overflow-prone addition near MaxInt64 must not wrap to negative or bogus bounds.
	nearMax := SymInt{Node: a.DefineVar("m", math.MaxInt64-4, math.MaxInt64-1)}
	sum := Add(nearMax, ConstInt{V: 100})
	if ResolveLE(sum, ConstInt{V: 0}) {
		t.Errorf("overflowing Add near MaxInt64 wrapped into <= 0")
	}
}
