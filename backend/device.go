// Package backend defines the device abstraction and hosts backend implementations.
// WebGPU (via gogpu/wgpu zero-CGO dynamic linking) is the v1 target.
package backend

import "github.com/georgebuilds/anneal/schedule"

// Executor executes a compiled schedule on a device.
// inputs maps Buffer.UOpIdx → flat float32 data for leaf (input) buffers.
// Returns output data keyed by Buffer.UOpIdx for final output buffers.
type Executor interface {
	Run(items []schedule.ExecItem, inputs map[uint32][]float32) (map[uint32][]float32, error)
	Close()
}

// BenchmarkResult holds timing statistics for a kernel benchmark.
type BenchmarkResult struct {
	MinMicros    float64
	MedianMicros float64
	MaxMicros    float64
	MeanMicros   float64
	StdDevMicros float64
	CV           float64 // Coefficient of Variation: StdDev / Mean
}

// Benchmarker is an optional interface implemented by backends that support
// per-kernel timing.
type Benchmarker interface {
	Benchmark(item schedule.ExecItem, warmup, iterations int) (BenchmarkResult, error)
}

// SymbolicExecutor is an optional interface implemented by backends that support
// runtime-bound symbolic kernels. Kernels with symbolic dims are compiled once
// and dispatched multiple times with different concrete bindings.
// binding maps DefineVar name → concrete int64 value for this dispatch.
type SymbolicExecutor interface {
	RunSymbolic(items []schedule.ExecItem, inputs map[uint32][]float32, binding map[string]int64) (map[uint32][]float32, error)
}

// StatefulExecutor is an optional interface for backends that keep a per-scope
// buffer cache across Run calls. Callers must serialize the BeginRealizeScope
// and Run pair. Backends can implement ScopedExecutor for concurrent callers.
// Within a scope the executor reuses cached intermediate buffers and skips their
// producer kernels, so realizing several outputs of a shared graph in separate
// Run calls executes the shared part once. A scope or generation change frees the
// cache, so a leaf data change (which bumps RealizeGen) never serves stale data.
type StatefulExecutor interface {
	BeginRealizeScope(scopeID, scopeGen uint64)
}

// ScopedExecutor runs a schedule with its cache scope and generation supplied
// as part of the same call. Realize passes the arena's RealizeID and RealizeGen.
type ScopedExecutor interface {
	RunInRealizeScope(scopeID, scopeGen uint64, items []schedule.ExecItem, inputs map[uint32][]float32) (map[uint32][]float32, error)
}

// WGSLCapableExecutor can replay a pre-rendered kernel without its arena AST.
type WGSLCapableExecutor interface {
	CanRunWGSL() bool
}
