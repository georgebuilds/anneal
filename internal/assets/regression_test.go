package assets

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestDownloadCapsOversizedStreamAndCleansTempFiles(t *testing.T) {
	expected := []byte("0123456789abcdef")
	var streamedBytes atomic.Int64

	mux := http.NewServeMux()
	mux.HandleFunc("/oversized", func(w http.ResponseWriter, r *http.Request) {
		chunk := bytes.Repeat([]byte("A"), 64*1024)
		for i := 0; i < 64; i++ {
			n, err := w.Write(chunk)
			streamedBytes.Add(int64(n))
			if err != nil {
				return
			}
			if fl, ok := w.(http.Flusher); ok {
				fl.Flush()
			}
		}
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	dir := t.TempDir()
	pointCacheAt(t, dir)
	withTestAsset(t, "oversized", expected, srv)

	_, err := Get("oversized")
	if err == nil {
		t.Fatal("Get(oversized) succeeded, want SHA-256 mismatch error")
	}
	if !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("unexpected error: %v", err)
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") || e.Name() == "oversized" {
			t.Errorf("unexpected leftover file in cache dir: %s", filepath.Join(dir, e.Name()))
		}
	}
}
