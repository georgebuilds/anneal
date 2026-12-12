package schedule

import (
	"sort"

	"github.com/georgebuilds/anneal/uop"
)

// collectBuffers does a DFS from u, stopping (not recursing) at OpBuffer nodes
// but adding each one to the result list. Encounter order is preserved; seen
// deduplicates by arena index.
func collectBuffers(u uop.UOp, seen map[uint32]bool, out *[]uop.UOp) {
	if !u.Valid() || seen[u.Index()] {
		return
	}
	seen[u.Index()] = true
	if u.Op() == uop.OpBuffer {
		*out = append(*out, u)
		return // do not recurse into BUFFER's own srcs (LUNIQUE, DEVICE)
	}
	for i := 0; i < u.NSrc(); i++ {
		collectBuffers(u.Src(i), seen, out)
	}
}

// rebuildWithParams topo-sorts inner and returns a rebuilt copy where every
// BUFFER node is replaced by the corresponding PARAM from paramMap.
// PARAM nodes are leaves and are not recursed into.
func rebuildWithParams(a *uop.Arena, inner uop.UOp, paramMap map[uint32]uop.UOp) uop.UOp {
	topo := uop.TopoSort(inner)
	rebuild := make(map[uint32]uint32, len(topo))

	for _, u := range topo {
		if u.Op() == uop.OpBuffer {
			param, ok := paramMap[u.Index()]
			if ok {
				rebuild[u.Index()] = param.Index()
			} else {
				rebuild[u.Index()] = u.Index()
			}
			continue
		}

		srcs := make([]uop.UOp, u.NSrc())
		childChanged := false
		for i := 0; i < u.NSrc(); i++ {
			ch := u.Src(i)
			if newIdx, ok := rebuild[ch.Index()]; ok {
				srcs[i] = a.At(newIdx)
				if newIdx != ch.Index() {
					childChanged = true
				}
			} else {
				srcs[i] = ch
			}
		}

		var node uop.UOp
		if childChanged {
			node = a.New(u.Op(), u.DType(), srcs, u.Arg(), u.Tag())
		} else {
			node = u
		}
		rebuild[u.Index()] = node.Index()
	}

	if newIdx, ok := rebuild[inner.Index()]; ok {
		return a.At(newIdx)
	}
	return inner
}

// findAfterNodes scans arena nodes in [startIdx, a.Len()) for AFTER nodes that
// represent scheduler kernels (AFTER.Src(1) == OpEnd, signalling a full kernel
// boundary). startIdx must be the arena length before the current GetKernelGraph
// call so that AFTER nodes from prior Realize calls on the same arena are excluded.
//
// Intermediate AFTER nodes are not reachable from SINK via graph edges - they are
// referenced only through the BUFFER nodes inside downstream kernels' bodies,
// which is why an arena scan is necessary rather than a graph traversal.
//
// keys is the slice returned by uop.StructuralKeys(a); AFTER nodes are sorted by
// the structural key of their END child (Src(1)) so that kernel ordering is a pure
// function of graph structure, not of arena construction order.
func findAfterNodes(a *uop.Arena, startIdx uint32, keys []uint64) []uop.UOp {
	var afters []uop.UOp
	for i := startIdx; i < uint32(a.Len()); i++ {
		u := a.At(i)
		if u.Op() == uop.OpAfter && u.NSrc() == 2 && u.Src(1).Op() == uop.OpEnd {
			afters = append(afters, u)
		}
	}
	// Sort by structural key of the END node (Src(1)) - captures full kernel body -
	// rather than by output buffer arena index (construction-order artifact).
	// For genuinely isomorphic kernels (same structural key), stable order preserves
	// arena-scan order; any fixed order is correct since they are interchangeable.
	sort.SliceStable(afters, func(i, j int) bool {
		return keys[afters[i].Src(1).Index()] < keys[afters[j].Src(1).Index()]
	})
	return afters
}

// splitKernels converts each AFTER node in the kernel graph into a CALL node
// whose first src is a kernel-level SINK AST with PARAM leaves instead of BUFFERs.
// Returns the rebuilt top-level SINK and the list of CALL nodes.
//
// startIdx is the arena length before GetKernelGraph ran; findAfterNodes uses it
// to exclude AFTER nodes from any prior Realize call on the same arena.
// keys is from uop.StructuralKeys(a) and is forwarded to findAfterNodes for
// structural ordering of AFTER nodes.
func splitKernels(a *uop.Arena, sink uop.UOp, startIdx uint32, keys []uint64) (uop.UOp, []uop.UOp) {
	afters := findAfterNodes(a, startIdx, keys)
	calls := make([]uop.UOp, len(afters))

	for i, after := range afters {
		outBuf := after.Src(0) // BUFFER node - the kernel's output
		inner := after.Src(1)  // END node

		// Collect all BUFFER nodes reachable from inner (DFS, stop at BUFFER).
		var allBufs []uop.UOp
		seen := make(map[uint32]bool)
		collectBuffers(inner, seen, &allBufs)

		// Separate input buffers (exclude the output buffer).
		inputBufs := allBufs[:0:0]
		for _, b := range allBufs {
			if b.Index() != outBuf.Index() {
				inputBufs = append(inputBufs, b)
			}
		}

		// Input buffers are kept in DFS encounter order from collectBuffers (src[0]
		// before src[1] at every node).  This order is a pure function of graph
		// structure - it does not depend on arena construction order - making PARAM
		// numbering deterministic.  For genuinely isomorphic input buffers (same
		// structural key), DFS encounter order is the correct stable tiebreak.

		// Build paramMap: BUFFER.Index() → PARAM UOp.
		paramMap := make(map[uint32]uop.UOp, 1+len(inputBufs))
		paramMap[outBuf.Index()] = a.New(uop.OpParam, outBuf.DType(), nil, int64(0), nil)
		for j, inBuf := range inputBufs {
			paramMap[inBuf.Index()] = a.New(uop.OpParam, inBuf.DType(), nil, int64(j+1), nil)
		}

		// Rebuild the inner subtree with BUFFER → PARAM substitutions.
		rebuiltInner := rebuildWithParams(a, inner, paramMap)

		// Kernel SINK: SINK(rebuiltInner, arg=KernelInfo{NumParams: 1+len(inputBufs)})
		kernelSink := a.New(uop.OpSink, uop.Dtypes.Void, []uop.UOp{rebuiltInner},
			uop.KernelInfo{NumParams: 1 + len(inputBufs)}, nil)

		// CALL: CALL(kernelSink, outBuf, inputBuf0, inputBuf1, ...)
		callSrcs := make([]uop.UOp, 2+len(inputBufs))
		callSrcs[0] = kernelSink
		callSrcs[1] = outBuf
		for j, inBuf := range inputBufs {
			callSrcs[2+j] = inBuf
		}
		calls[i] = a.New(uop.OpCall, uop.Dtypes.Void, callSrcs, nil, nil)
	}

	// Rebuild top-level SINK with CALL nodes replacing AFTER nodes.
	newSink := a.New(uop.OpSink, uop.Dtypes.Void, calls, nil, nil)
	return newSink, calls
}

// createSchedule performs a Kahn topological sort of CALL nodes based on
// buffer producer-consumer dependencies. Returns CALL nodes in execution order.
// Ties among frontier nodes (independent kernels) are broken by the structural
// key of the CALL node, making execution order a pure function of graph structure.
// keys must be from uop.StructuralKeys(a) computed after splitKernels created
// the CALL nodes (so all CALL indices are valid entries in keys).
func createSchedule(calls []uop.UOp, keys []uint64) []uop.UOp {
	n := len(calls)
	if n == 0 {
		return nil
	}

	// writerOf maps outputBuf.Index() → call list index.
	writerOf := make(map[uint32]int, n)
	for i, call := range calls {
		outBuf := call.Src(1)
		writerOf[outBuf.Index()] = i
	}

	// Build adjacency: edges[i] = set of call indices that depend on i.
	edges := make([]map[int]struct{}, n)
	inDegree := make([]int, n)
	for i := range edges {
		edges[i] = make(map[int]struct{})
	}

	for k, call := range calls {
		// Inputs are call.Src(2..N).
		for s := 2; s < call.NSrc(); s++ {
			buf := call.Src(s)
			if i, ok := writerOf[buf.Index()]; ok && i != k {
				if _, dup := edges[i][k]; !dup {
					edges[i][k] = struct{}{}
					inDegree[k]++
				}
			}
		}
	}

	// Kahn: start with zero-inDegree nodes sorted by output buffer arena index.
	frontier := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if inDegree[i] == 0 {
			frontier = append(frontier, i)
		}
	}
	sortFrontier := func() {
		sort.SliceStable(frontier, func(a, b int) bool {
			return keys[calls[frontier[a]].Index()] < keys[calls[frontier[b]].Index()]
		})
	}
	sortFrontier()

	ordered := make([]uop.UOp, 0, n)
	for len(frontier) > 0 {
		idx := frontier[0]
		frontier = frontier[1:]
		ordered = append(ordered, calls[idx])

		newNodes := false
		for dep := range edges[idx] {
			inDegree[dep]--
			if inDegree[dep] == 0 {
				frontier = append(frontier, dep)
				newNodes = true
			}
		}
		if newNodes {
			sortFrontier()
		}
	}

	return ordered
}

// bufSize extracts the element count from a BUFFER node's arg.
// Leaf buffers carry []int64 shape (product gives size); scheduler-allocated
// buffers carry int64 directly. Symbolic buffers (arg=nil, src[0]=DefineVar)
// return 0 - the actual size is determined at dispatch time from the binding.
func bufSize(bufNode uop.UOp) int64 {
	switch v := bufNode.Arg().(type) {
	case nil:
		return 0 // symbolic input buffer; size unknown until binding is provided
	case int64:
		return v
	case []int64:
		size := int64(1)
		for _, s := range v {
			size *= s
		}
		return size
	case uop.ShapeSintArg:
		// Multi-dim symbolic buffer; actual size determined at dispatch time.
		return 0
	case uop.BoundExprArg:
		// Same as ShapeSintArg: bound resolved at dispatch.
		return 0
	case string:
		// Special buffers (e.g. "randn") - return 1 as a safe fallback.
		return 1
	default:
		return 1
	}
}

// symVarsFromKernel extracts symbolic variable names from a kernel SINK AST.
// Returns the names of every DefineVar reachable from the kernel, sorted
// lexicographically by name. The slot ordering matches what codegen assigns
// at lower time (uop.VariablesOf is used by both sites). Returns nil if the
// kernel has no symbolic ranges.
func symVarsFromKernel(ast uop.UOp) []string {
	return symVarsFromKernelAndBufs(ast, nil)
}

func symVarsFromKernelAndBufs(ast uop.UOp, bufs []Buffer) []string {
	seen := make(map[string]bool)
	if ast.Valid() {
		for _, v := range uop.VariablesOf(ast) {
			if va, ok := v.Arg().(uop.VarArg); ok && va.Name != "" {
				seen[va.Name] = true
			}
		}
	}
	for _, b := range bufs {
		for _, name := range b.SymDimVar {
			if name != "" {
				seen[name] = true
			}
		}
		for _, aff := range b.SymDimAffine {
			for _, term := range aff.Terms {
				if term.VarName != "" {
					seen[term.VarName] = true
				}
			}
		}
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]string, 0, len(seen))
	for name := range seen {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// linearToSchedule converts an ordered list of CALL nodes into ExecItems.
// Each ExecItem carries the kernel SINK AST and a Buffer descriptor for every
// PARAM (Bufs[0]=output, Bufs[1..N-1]=inputs). Slot is initialised to -1.
// SymVars is populated for kernels that contain symbolic OpRange nodes.
func linearToSchedule(ordered []uop.UOp) []ExecItem {
	items := make([]ExecItem, len(ordered))
	for i, call := range ordered {
		ki := call.Src(0).Arg().(uop.KernelInfo)
		bufs := make([]Buffer, ki.NumParams)
		for n := 0; n < ki.NumParams; n++ {
			bufNode := call.Src(1 + n)
			muls, vars := bufSymDimMul(bufNode)
			affine := bufSymDimAffine(bufNode)
			bufs[n] = Buffer{
				UOpIdx:       bufNode.Index(),
				Size:         bufSize(bufNode),
				Shape:        bufShape(bufNode),
				DType:        bufNode.DType(),
				Slot:         -1,
				SymDimMul:    muls,
				SymDimVar:    vars,
				SymDimAffine: affine,
			}
		}
		ast := call.Src(0)
		items[i] = ExecItem{
			Ast:     ast,
			Bufs:    bufs,
			SymVars: symVarsFromKernelAndBufs(ast, bufs),
		}
	}
	return items
}

// bufShape extracts the per-dimension shape from a BUFFER node's arg.
// Leaf buffers carry []int64 shape; scheduler-allocated buffers carry []int64
// after the Phase 7b fix (old int64 total-size is treated as [n]).
// Symbolic input buffers (arg=nil) return nil - shape is dynamic.
func bufShape(bufNode uop.UOp) []int64 {
	switch v := bufNode.Arg().(type) {
	case nil:
		return nil // symbolic buffer; shape is determined by binding at dispatch
	case []int64:
		return v
	case int64:
		return []int64{v}
	case uop.ShapeSintArg:
		// Multi-dim symbolic shape: 0 marks the symbolic dim.
		sh := make([]int64, len(v))
		for i, d := range v {
			if d.Sym {
				sh[i] = 0
			} else {
				sh[i] = d.V
			}
		}
		return sh
	case uop.BoundExprArg:
		// Same encoding: 0 in shape marks a dim resolved at dispatch.
		sh := make([]int64, len(v))
		for i, d := range v {
			if d.Sym {
				sh[i] = 0
			} else {
				sh[i] = d.V
			}
		}
		return sh
	case string:
		return []int64{1}
	default:
		return []int64{1}
	}
}

// bufSymDimMul extracts per-symbolic-dim (multiplier, var-name) pairs from a
// BUFFER node's arg. Returns (nil, nil) for buffers with no derived-bound
// dims (all multipliers implicitly 1 and dim-order matches name-sorted
// symVar order; matches Slice 1/2 behaviour). When non-nil, both slices
// are parallel to the symbolic positions of bufShape - length equals count
// of symbolic dims.
//
// Supported bound shapes:
//   - bare DefineVar         → multiplier 1, var = DefineVar.Name
//   - Mul(DefineVar, Const)  → multiplier = Const value, var = DefineVar.Name
//   - Mul(Const, DefineVar)  → multiplier = Const value, var = DefineVar.Name
//
// Any other bound shape panics. Reshape-merge introduces Mul(var, const) and
// Mul(const, var); richer ALU expressions (e.g. affine sums from pad amounts)
// take the SymDimAffine path instead.
func bufSymDimMul(bufNode uop.UOp) (muls []int64, vars []string) {
	arg, ok := bufNode.Arg().(uop.ShapeSintArg)
	if !ok {
		return nil, nil
	}
	hasSym := false
	for _, d := range arg {
		if !d.Sym {
			continue
		}
		// ShapeDim already carries (VarName, Mul) structurally - no need to
		// walk a UOp bound expression (Option B Slice 4 hygiene).
		muls = append(muls, d.Mul)
		vars = append(vars, d.VarName)
		hasSym = true
	}
	if !hasSym {
		return nil, nil
	}
	// Always emit (muls, vars) when any symbolic dim is present so the runtime
	// resolves dim-to-variable by name rather than by name-sorted position.
	// The name-sorted positional fallback only holds when a kernel has exactly
	// one symbolic variable; multi-variable kernels (Option B Slice 5 pad with
	// a symbolic amount) silently corrupted buffer sizes pre-fix when the
	// per-buffer leaf dim mapped to a sibling var (e.g. "k" < "n" sorted).
	return muls, vars
}

// bufSymDimAffine extracts per-symbolic-dim affine bound entries from a
// BUFFER node carrying a BoundExprArg. Returns nil if the buffer uses the
// older ShapeSintArg / nil arg encodings (the (SymDimMul, SymDimVar) pair
// remains the source of truth there).
func bufSymDimAffine(bufNode uop.UOp) []SymDimAffineEntry {
	arg, ok := bufNode.Arg().(uop.BoundExprArg)
	if !ok {
		return nil
	}
	var out []SymDimAffineEntry
	for _, d := range arg {
		if !d.Sym {
			continue
		}
		terms := make([]uop.AffineTerm, len(d.Terms))
		copy(terms, d.Terms)
		out = append(out, SymDimAffineEntry{Terms: terms, Offset: d.Offset})
	}
	return out
}

// memoryPlan assigns Slot values for intermediate (scheduler-allocated) buffers
// using greedy interval-graph colouring. Leaf inputs and final outputs always
// keep Slot=-1.
func memoryPlan(items []ExecItem) []ExecItem {
	// writtenAt[bufUOpIdx] = kernel index that produces this buffer.
	writtenAt := make(map[uint32]int, len(items))
	for i, item := range items {
		writtenAt[item.Bufs[0].UOpIdx] = i
	}

	// readByAny[bufUOpIdx] = true if any kernel reads this buffer as input.
	readByAny := make(map[uint32]bool)
	for _, item := range items {
		for _, buf := range item.Bufs[1:] {
			readByAny[buf.UOpIdx] = true
		}
	}

	// doNotAlias: buffers that are outputs (in writtenAt) but never read as
	// input, requested outputs, and image-storage buffers (vec4<f32> layout cannot
	// safely alias 4-byte scalar storage slots).
	doNotAlias := make(map[uint32]bool)
	for id, first := range writtenAt {
		outDT := items[first].Bufs[0].DType
		if items[first].RequestedOutput || !readByAny[id] || (outDT != nil && outDT.IsImage()) {
			doNotAlias[id] = true
		}
	}

	// Build lifetimes for intermediate buffers.
	type lifetime struct {
		firstWrite int
		lastRead   int
	}
	lts := make(map[uint32]*lifetime)
	for id, first := range writtenAt {
		if doNotAlias[id] {
			continue
		}
		lts[id] = &lifetime{firstWrite: first, lastRead: first}
	}

	// Extend lastRead for each intermediate buffer consumed as input.
	for i, item := range items {
		for _, buf := range item.Bufs[1:] {
			if lt, ok := lts[buf.UOpIdx]; ok {
				if i > lt.lastRead {
					lt.lastRead = i
				}
			}
		}
	}

	// Sort intermediate buffers by firstWrite, break ties by UOpIdx.
	type bufEntry struct {
		id uint32
		lt *lifetime
	}
	intermediates := make([]bufEntry, 0, len(lts))
	for id, lt := range lts {
		intermediates = append(intermediates, bufEntry{id, lt})
	}
	sort.Slice(intermediates, func(a, b int) bool {
		if intermediates[a].lt.firstWrite != intermediates[b].lt.firstWrite {
			return intermediates[a].lt.firstWrite < intermediates[b].lt.firstWrite
		}
		return intermediates[a].id < intermediates[b].id
	})

	// Greedy slot assignment.
	// slots[s] = lastRead of the most-recently-assigned buffer in slot s.
	slots := []int{}
	slotOf := make(map[uint32]int, len(intermediates))

	for _, be := range intermediates {
		assigned := -1
		for s, lastRead := range slots {
			if lastRead < be.lt.firstWrite {
				assigned = s
				slots[s] = be.lt.lastRead
				break
			}
		}
		if assigned == -1 {
			assigned = len(slots)
			slots = append(slots, be.lt.lastRead)
		}
		slotOf[be.id] = assigned
	}

	// Apply slot assignments to output buffers only (Bufs[0] of each item).
	// Input buffer entries keep Slot=-1 regardless; the slot identifies where
	// to allocate the output, and the runtime reads inputs from where they were written.
	for i := range items {
		if slot, ok := slotOf[items[i].Bufs[0].UOpIdx]; ok {
			items[i].Bufs[0].Slot = slot
		}
	}

	return items
}

// CreateSchedule runs all 10 passes of the rangeify pipeline on a SINK-rooted
// tensor-level graph and returns an ordered, executable schedule.
// Results are memoized per-arena by (sinkIdx, device): a second call for the
// same logical graph on the same arena is served from cache without re-running
// GetKernelGraph or any downstream pass.  The cache is stored in the arena's Ext
// field and is GC'd when the arena is collected, so training loops that create a
// fresh arena per step incur no global retention.
func CreateSchedule(sink uop.UOp, device string) []ExecItem {
	items, _ := CreateScheduleWithOutputs(sink, device)
	return items
}

// CreateScheduleWithOutputs is CreateSchedule plus a per-original-sink-src
// output-buffer attribution slice. outBufBySrc has one entry per src of the
// input SINK (i.e. per requested output tensor, in CALLER order). Entry i is
// the arena index of the BUFFER node holding the i-th requested output's
// result, or 0 when that src materialises no kernel output (a leaf passed
// directly to Realize - its data was caller-provided).
//
// This mapping is the durable fix for multi-output attribution: callers must
// zip requested tensors onto their OWN output buffer by node identity rather
// than positionally onto schedule (structural-key) order, which scrambles
// genuinely isomorphic kernels (same shape AND structure) that no shape- or
// structure-based disambiguator can separate.
//
// The mapping is captured from the kernel-graph SINK returned by
// GetKernelGraph, whose srcs are preserved 1:1 with the original SINK srcs in
// order by addBuffers' topo rebuild (each non-leaf src becomes an AFTER node
// whose Src(0) is that src's output BUFFER). It is captured BEFORE splitKernels
// applies the structural-key ordering, so the structural sort, PARAM numbering,
// and execution order are untouched by this fix.
func CreateScheduleWithOutputs(sink uop.UOp, device string) ([]ExecItem, []uint32) {
	a := sink.Arena()

	// Lookup uses the pre-expansion sink so hits skip all scheduler work.
	// Binding values from RealizeWithBinding are NOT in the key: the schedule is
	// structurally identical across all concrete batch sizes.
	origSink := sink
	if cached, outs, ok := cacheLookup(origSink, device); ok {
		return cached, outs
	}

	uopsCount := a.Len()
	startIdx := uint32(uopsCount)
	kernelSink := GetKernelGraph(sink, device)

	// Capture per-original-src output-buffer attribution from the kernel-graph
	// SINK BEFORE splitKernels reorders by structural key. addBuffers preserves
	// the top SINK's src order 1:1 with the original SINK srcs; a non-leaf src
	// is an AFTER node whose Src(0) is its output BUFFER. A src that stayed a
	// BUFFER (leaf passed directly) contributes a 0 sentinel.
	outBufBySrc := make([]uint32, kernelSink.NSrc())
	for i := 0; i < kernelSink.NSrc(); i++ {
		s := kernelSink.Src(i)
		if s.Op() == uop.OpAfter && s.NSrc() >= 1 && s.Src(0).Op() == uop.OpBuffer {
			outBufBySrc[i] = s.Src(0).Index()
		}
	}

	keys := uop.StructuralKeys(a)
	_, calls := splitKernels(a, kernelSink, startIdx, keys)

	keys = uop.StructuralKeys(a)
	ordered := createSchedule(calls, keys)
	items := linearToSchedule(ordered)
	requested := make(map[uint32]bool, len(outBufBySrc))
	for _, id := range outBufBySrc {
		if id != 0 {
			requested[id] = true
		}
	}
	for i := range items {
		items[i].RequestedOutput = requested[items[i].Bufs[0].UOpIdx]
	}
	items = memoryPlan(items)
	if h := StatsHook; h != nil {
		h(CompilerStats{
			UOps:    uopsCount,
			Kernels: len(items),
			Fused:   0,
			Pass:    "memory plan",
		})
	}

	cacheStore(origSink, device, items, outBufBySrc)
	return items, outBufBySrc
}
