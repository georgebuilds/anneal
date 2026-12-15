package tensor

import (
	"fmt"
	"sort"
	"sync"

	"github.com/georgebuilds/anneal/uop"
)

// ── Scatter-add host-side preprocessor registry ──────────────────────────────
//
// OpScatterAdd's backward kernel (Slice D) consumes two leaf buffers derived
// from the runtime idx tensor: sortedIdx and permutation. These are not
// constant graph inputs; their values depend on idx's data and must be
// recomputed every time idx changes.
//
// At Backward time the gradient rule for OpGather allocates the sortedIdx /
// permutation leaves and registers a preprocessor closure here. Just before
// Realize hands the schedule to the executor (and on every JIT replay), the
// runtime calls RunScatterPreprocessors which fires every closure registered
// against the arena, reading the current idx leaf data and writing fresh
// sortedIdx / permutation arrays via Arena.SetLeaf.
//
// The closure captures arena indices (not UOp handles or data slices) so a
// long-lived registration stays valid across multiple Realize calls. A nil
// idx-leaf data slice (idx never had SetData called) is reported via
// preprocFn returning false; Realize panics with a clear message rather than
// silently zeroing the scatter output.
//
// Lifetime: entries are stored in arena-owned state (a.TensorExt), keyed by
// scatterAdd node index. Arenas are discarded at training-step boundaries, so
// the preprocessor map and its closures are garbage-collected together with the
// arena and cleared automatically on Arena.Reset.

// scatterPreprocFn runs the host sort for one OpScatterAdd node.
// Returns false if the source idx leaf has no data attached (caller should
// surface a helpful panic).
type scatterPreprocFn func() bool

var scatterPreprocMu sync.Mutex

// registerScatterPreproc stores fn against (arena, scatterAddNodeIdx).
// Subsequent calls with the same key overwrite (last writer wins); this
// matches the gradient pass building a new closure every Backward call.
func registerScatterPreproc(a *uop.Arena, scatterIdx uint32, fn scatterPreprocFn) {
	if a == nil {
		return
	}
	scatterPreprocMu.Lock()
	defer scatterPreprocMu.Unlock()
	m, _ := a.TensorExt.(map[uint32]scatterPreprocFn)
	if m == nil {
		m = map[uint32]scatterPreprocFn{}
		a.TensorExt = m
	}
	m[scatterIdx] = fn
}

// RunScatterPreprocessors invokes every registered scatter-add preprocessor
// for arena a in node-index order (deterministic). Called by Realize,
// RealizeWithBinding, and JIT.replay paths before they dispatch the executor.
//
// Ordering: closures are independent in practice (each touches its own
// sortedIdx / perm leaves), but we sort by node index so multi-scatter graphs
// produce reproducible execution and any future state-dependent preprocessor
// can rely on deterministic order.
//
// Panics if any closure reports a missing idx-data input; callers cannot
// recover from that without programmer intervention.
func RunScatterPreprocessors(a *uop.Arena) {
	if a == nil {
		return
	}
	scatterPreprocMu.Lock()
	m, _ := a.TensorExt.(map[uint32]scatterPreprocFn)
	if len(m) == 0 {
		scatterPreprocMu.Unlock()
		return
	}
	keys := make([]uint32, 0, len(m))
	fns := make([]scatterPreprocFn, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	for _, k := range keys {
		fns = append(fns, m[k])
	}
	scatterPreprocMu.Unlock()

	for i, fn := range fns {
		if !fn() {
			panic(scatterPreprocMissingErr{nodeIdx: keys[i]})
		}
	}
}

// scatterPreprocMissingErr is panicked when a preprocessor closure cannot
// find data on the idx leaf it captured. The message points at the most
// common cause: forgetting tensor.SetData on the idx input.
type scatterPreprocMissingErr struct{ nodeIdx uint32 }

func (e scatterPreprocMissingErr) Error() string {
	return fmt.Sprintf(
		"tensor: scatter-add preprocessor: source idx leaf has no data attached (SetData not called?); scatter-add UOp idx=%s@%d",
		uop.OpScatterAdd, e.nodeIdx,
	)
}
