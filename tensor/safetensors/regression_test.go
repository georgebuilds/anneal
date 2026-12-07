package safetensors_test

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/georgebuilds/anneal/tensor/safetensors"
)

func TestReadBytesRejectsMaxUint64HeaderLengthOverflow(t *testing.T) {
	buf := make([]byte, 16)
	// hLen = MaxUint64 - 3 overflows 8 + hLen in uint64 to 4 (< 16)!
	binary.LittleEndian.PutUint64(buf[:8], math.MaxUint64-3)
	if _, err := safetensors.ReadBytes(buf); err == nil {
		t.Fatal("ReadBytes accepted wrapping MaxUint64-3 header length without error")
	}
}

func TestLoadTensorsRejectsOversizedHeaderBeforeAllocation(t *testing.T) {
	p := filepath.Join(t.TempDir(), "bad.safetensors")
	buf := make([]byte, 16)
	binary.LittleEndian.PutUint64(buf[:8], 1<<40) // 1 TiB header declared in 16-byte file
	if err := os.WriteFile(p, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := safetensors.LoadTensors(p); err == nil {
		t.Fatal("LoadTensors accepted oversized header length in 16-byte file")
	}
}

func TestReadBytesUnescapesJSONKeysAndRejectsNegativeDims(t *testing.T) {
	// Key containing escaped quote and backslash: `layer\"0\\w`
	type entry struct {
		DType       string   `json:"dtype"`
		Shape       []int64  `json:"shape"`
		DataOffsets [2]int64 `json:"data_offsets"`
	}
	key := `layer"0\w`
	hdrMap := map[string]entry{
		key: {DType: "F32", Shape: []int64{1}, DataOffsets: [2]int64{0, 4}},
	}
	hdrBytes, err := json.Marshal(hdrMap)
	if err != nil {
		t.Fatal(err)
	}
	fileBytes := make([]byte, 8+len(hdrBytes)+4)
	binary.LittleEndian.PutUint64(fileBytes[:8], uint64(len(hdrBytes)))
	copy(fileBytes[8:], hdrBytes)
	binary.LittleEndian.PutUint32(fileBytes[8+len(hdrBytes):], math.Float32bits(2.5))

	entries, err := safetensors.ReadBytes(fileBytes)
	if err != nil {
		t.Fatalf("ReadBytes with escaped key failed: %v", err)
	}
	if len(entries) != 1 || entries[0].Name != key {
		t.Errorf("ReadBytes entries = %+v, want 1 entry with unescaped Name=%q", entries, key)
	}

	// Negative dimension must error cleanly instead of panicking.
	badMap := map[string]entry{
		"bad": {DType: "F32", Shape: []int64{-1, 2}, DataOffsets: [2]int64{0, 0}},
	}
	badHdr, _ := json.Marshal(badMap)
	badFile := make([]byte, 8+len(badHdr))
	binary.LittleEndian.PutUint64(badFile[:8], uint64(len(badHdr)))
	copy(badFile[8:], badHdr)
	if _, err := safetensors.ReadBytes(badFile); err == nil {
		t.Error("ReadBytes accepted negative shape dimension [-1, 2]")
	}
}

func TestSafetensorsRejectsDuplicateKeysAndOverlappingSpans(t *testing.T) {
	makeRawFile := func(hdr string, dataBytes int) []byte {
		out := make([]byte, 8+len(hdr)+dataBytes)
		binary.LittleEndian.PutUint64(out[:8], uint64(len(hdr)))
		copy(out[8:], hdr)
		return out
	}

	// 1. Duplicate top-level JSON keys must be rejected by both ReadBytes and LoadTensors.
	dupHdr := `{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`
	dupBytes := makeRawFile(dupHdr, 8)
	if _, err := safetensors.ReadBytes(dupBytes); err == nil {
		t.Error("ReadBytes accepted duplicate top-level header key")
	}
	dupPath := filepath.Join(t.TempDir(), "dup.safetensors")
	if err := os.WriteFile(dupPath, dupBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := safetensors.LoadTensors(dupPath); err == nil {
		t.Error("LoadTensors accepted duplicate top-level header key")
	}

	// 2. Overlapping non-empty data_offsets spans must be rejected by both ReadBytes and LoadTensors.
	ovHdr := `{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}`
	ovBytes := makeRawFile(ovHdr, 12)
	if _, err := safetensors.ReadBytes(ovBytes); err == nil {
		t.Error("ReadBytes accepted overlapping data_offsets [0,8] and [4,12]")
	}
	ovPath := filepath.Join(t.TempDir(), "overlap.safetensors")
	if err := os.WriteFile(ovPath, ovBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := safetensors.LoadTensors(ovPath); err == nil {
		t.Error("LoadTensors accepted overlapping data_offsets [0,8] and [4,12]")
	}
}
