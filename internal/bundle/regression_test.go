package bundle

import (
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
)

func TestSetProvenanceRejectsAfterFinalizeAndCopiesSymBinds(t *testing.T) {
	root := t.TempDir()
	w, err := NewWriter(root, "provtest", KindTrain)
	if err != nil {
		t.Fatalf("NewWriter: %v", err)
	}

	callerMap := map[string]int64{"batch": 8}
	if err := w.SetProvenance("0.1.0", "abc123", "lavapipe", "Vulkan", "deadbeef", callerMap); err != nil {
		t.Fatalf("SetProvenance: %v", err)
	}
	// Mutate caller's map after SetProvenance; manifest must not observe this mutation.
	callerMap["batch"] = 999
	callerMap["injected"] = 42

	if err := w.Finalize(125); err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	if err := w.SetProvenance("0.2.0", "def456", "cpu", "cpu", "0000", nil); err == nil {
		t.Fatal("SetProvenance after Finalize succeeded, want error")
	}

	r, err := OpenBundleIn(root, string(w.BundleID()))
	if err != nil {
		t.Fatalf("OpenBundleIn: %v", err)
	}
	m := r.Manifest()
	if m.DurationMs != 125 {
		t.Errorf("DurationMs = %d, want 125", m.DurationMs)
	}
	if m.AnnealVersion != "0.1.0" {
		t.Errorf("AnnealVersion = %q, want 0.1.0", m.AnnealVersion)
	}
	if m.SymBinds["batch"] != 8 || len(m.SymBinds) != 1 {
		t.Errorf("SymBinds = %v, want map[batch:8]", m.SymBinds)
	}
}

func TestConcurrentAtomicWritesDoNotCollideOnTempFile(t *testing.T) {
	root := t.TempDir()
	w, err := NewWriter(root, "concur", KindTrain)
	if err != nil {
		t.Fatalf("NewWriter: %v", err)
	}

	var wg sync.WaitGroup
	errs := make(chan error, 32)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			payload := []byte(fmt.Sprintf(`{"nodes":[],"rev":%d}`, i))
			if err := w.WriteGraph(payload); err != nil {
				errs <- err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent WriteGraph error: %v", err)
	}
	if err := w.Finalize(10); err != nil {
		t.Fatalf("Finalize: %v", err)
	}

	entries, err := os.ReadDir(w.Path())
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Errorf("leftover temp file: %s", e.Name())
		}
	}
}
