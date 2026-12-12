package webgpu

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"

	"github.com/georgebuilds/anneal/uop"
)

// Stateful realize buffer cache.
//
// Realize is normally stateless: every call schedules the graph from leaves and
// runs every kernel, so realizing N outputs of a shared graph (e.g. a loss and
// its gradients) in separate calls re-executes the shared forward+backward N
// times. With stateful realize the executor caches each intermediate (slotted)
// buffer by its node UOpIdx, scoped by (scopeID, scopeGen); a later Run in the
// same scope reuses the cached buffers and SKIPS their producer kernels, so the
// shared graph executes once.
//
// Safety: in stateful mode intermediates are allocated persistently, one buffer
// per node with NO slot reuse, which removes the slot-aliasing hazard entirely.
// The cache is freed whenever the scope or generation changes (a fresh arena =
// new scopeID; any leaf SetData/Load = new generation), so a stale buffer can
// never be served and memory is bounded to one scope's intermediates.

type realizeScope struct {
	id, generation uint64
}

// BeginRealizeScope arms the cache for the next Run. Callers must serialize the
// pair with other callers of Run; use RunInRealizeScope for atomic submission.
func (d *Device) BeginRealizeScope(scopeID, scopeGen uint64) {
	_ = d.onGPU(func() error {
		d.pendingScope = &realizeScope{id: scopeID, generation: scopeGen}
		return nil
	})
}

// beginScopeLocked invalidates cached buffers from any other scope or
// generation and returns the intermediate IDs available before this run.
func (d *Device) beginScopeLocked(scope realizeScope) map[uint32]bool {
	if d.realizeCache == nil || scope != d.cachedScope {
		d.freeRealizeCacheLocked()
		d.realizeCache = make(map[uint32]*deviceBuffer)
		d.cachedScope = scope
	}
	prebuilt := make(map[uint32]bool, len(d.realizeCache))
	for k := range d.realizeCache {
		prebuilt[k] = true
	}
	return prebuilt
}

// freeRealizeCacheLocked releases every cached buffer. GPU-owner goroutine only.
func (d *Device) freeRealizeCacheLocked() {
	for _, db := range d.realizeCache {
		if db != nil && db.buf != nil {
			db.buf.Release()
			db.buf = nil
		}
	}
	d.realizeCache = nil
}

// allocCachedIntermediateLocked creates a persistent storage buffer for a cached
// intermediate, using the same 4-byte-per-element stride the codegen assumes for
// slotted intermediates (the bf16 / int32 bitcast<f32> load path relies on it).
// The buffer is owned by the realize cache (not the per-Run allocator), so it
// survives alloc.Reset() and is freed on the next scope change.
func (d *Device) allocCachedIntermediateLocked(elems int64, dt *uop.DType, label string) (*deviceBuffer, error) {
	const slotElemBytes uint64 = 4
	byteSize := uint64(elems) * slotElemBytes
	if minBytes := bufferByteSize(elems, dt); minBytes > byteSize {
		byteSize = minBytes
	}
	buf, err := d.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: label,
		Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst,
		Size:  byteSize,
	})
	if err != nil {
		return nil, fmt.Errorf("webgpu: alloc cached intermediate %q: %w", label, err)
	}
	return &deviceBuffer{dev: d, buf: buf, elems: elems, dt: dt, byteSize: byteSize}, nil
}
