// bytes.go - byte-based inspection API for the WASM tensor-inspect view (W9).
//
// LoadTensors takes a path; the studio holds the file in a Uint8Array and
// needs the raw dtype string ("F32", "BF16", "I64") preserved in the result.
// ReadBytes parses an in-memory safetensors byte slice and returns one
// InspectEntry per tensor, sharing the existing decodeToFloat32 path so the
// dtype policy stays single-sourced.
//
// Tensor order in the returned slice follows the lexicographic key order
// safetensors writers use (and that the on-disk JSON header iterates) so the
// inspector's table is deterministic across runs.
package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"sort"
)

// InspectEntry is one decoded tensor surfaced by ReadBytes. DType is the
// raw safetensors dtype label ("F32", "BF16", "I64", ...); Shape is the
// row-major dimensions; Data is the dequantized float32 payload using the
// same conversion rules LoadTensors applies.
type InspectEntry struct {
	Name  string
	DType string
	Shape []int64
	Data  []float32
}

type parsedHeaderTensor struct {
	Name        string
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// parseAndValidateHeader decodes a safetensors JSON header in declaration
// order, rejecting duplicate top-level keys, out-of-range data_offsets, and
// overlapping non-empty tensor byte spans before any float32 tensor buffer is
// allocated.
func parseAndValidateHeader(hdrBytes []byte, dataLen int) ([]parsedHeaderTensor, error) {
	keys, rawHdr, err := orderedTopEntriesStrict(hdrBytes)
	if err != nil {
		return nil, fmt.Errorf("safetensors: parse header JSON: %w", err)
	}

	entries := make([]parsedHeaderTensor, 0, len(keys))
	type span struct {
		name       string
		start, end int64
	}
	spans := make([]span, 0, len(keys))

	for _, name := range keys {
		if name == "__metadata__" {
			continue
		}
		var te parsedHeaderTensor
		if err := json.Unmarshal(rawHdr[name], &te); err != nil {
			return nil, fmt.Errorf("safetensors: parse entry %q: %w", name, err)
		}
		te.Name = name
		start, end := te.DataOffsets[0], te.DataOffsets[1]
		if start < 0 || end > int64(dataLen) || start > end {
			return nil, fmt.Errorf("safetensors: tensor %q data_offsets [%d,%d] out of range (data buffer is %d bytes)",
				name, start, end, dataLen)
		}
		if end > start {
			spans = append(spans, span{name: name, start: start, end: end})
		}
		entries = append(entries, te)
	}

	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start != spans[j].start {
			return spans[i].start < spans[j].start
		}
		return spans[i].end < spans[j].end
	})
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return nil, fmt.Errorf("safetensors: overlapping data_offsets between %q [%d,%d] and %q [%d,%d]",
				spans[i-1].name, spans[i-1].start, spans[i-1].end,
				spans[i].name, spans[i].start, spans[i].end)
		}
	}
	return entries, nil
}

// ReadBytes parses a safetensors file from an in-memory byte slice and
// returns an InspectEntry per tensor (excluding the optional
// "__metadata__" entry which is silently skipped).
func ReadBytes(data []byte) ([]InspectEntry, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("safetensors: file too short (%d bytes)", len(data))
	}
	const maxHeaderBytes = 100 << 20
	hLen := binary.LittleEndian.Uint64(data[:8])
	if hLen > uint64(len(data)-8) {
		return nil, fmt.Errorf("safetensors: header length %d exceeds file length %d", hLen, len(data)-8)
	}
	if hLen > maxHeaderBytes {
		return nil, fmt.Errorf("safetensors: header length %d exceeds maximum %d", hLen, maxHeaderBytes)
	}
	hdrEnd := 8 + int(hLen)
	hdrBytes := data[8:hdrEnd]
	dataBuf := data[hdrEnd:]

	entries, err := parseAndValidateHeader(hdrBytes, len(dataBuf))
	if err != nil {
		return nil, err
	}

	out := make([]InspectEntry, 0, len(entries))
	for _, te := range entries {
		start, end := te.DataOffsets[0], te.DataOffsets[1]
		f32, err := decodeToFloat32(dataBuf[start:end], te.DType, te.Shape, te.Name)
		if err != nil {
			return nil, err
		}
		out = append(out, InspectEntry{
			Name:  te.Name,
			DType: te.DType,
			Shape: te.Shape,
			Data:  f32,
		})
	}
	return out, nil
}

// orderedTopKeys returns top-level JSON object keys in declaration order, or
// nil on malformed or duplicate-key headers.
func orderedTopKeys(hdr []byte) []string {
	keys, _, err := orderedTopEntriesStrict(hdr)
	if err != nil {
		return nil
	}
	return keys
}

// orderedTopEntriesStrict walks a JSON object's token stream, returning
// top-level keys in declaration order along with their raw JSON values, and
// rejecting duplicate top-level keys or trailing tokens.
func orderedTopEntriesStrict(hdr []byte) ([]string, map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(hdr))
	tok, err := dec.Token()
	if err != nil {
		return nil, nil, err
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		return nil, nil, fmt.Errorf("expected JSON object header")
	}
	var keys []string
	rawHdr := make(map[string]json.RawMessage)
	for dec.More() {
		kt, kerr := dec.Token()
		if kerr != nil {
			return nil, nil, kerr
		}
		key, isStr := kt.(string)
		if !isStr {
			return nil, nil, fmt.Errorf("expected string key")
		}
		if _, dup := rawHdr[key]; dup {
			return nil, nil, fmt.Errorf("duplicate header key %q", key)
		}
		var raw json.RawMessage
		if verr := dec.Decode(&raw); verr != nil {
			return nil, nil, verr
		}
		keys = append(keys, key)
		rawHdr[key] = raw
	}
	endTok, err := dec.Token()
	if err != nil {
		return nil, nil, err
	}
	if endDelim, ok := endTok.(json.Delim); !ok || endDelim != '}' {
		return nil, nil, fmt.Errorf("expected closing '}' in header")
	}
	if _, trailingErr := dec.Token(); trailingErr != io.EOF {
		if trailingErr == nil {
			return nil, nil, fmt.Errorf("unexpected trailing JSON data in header")
		}
		return nil, nil, trailingErr
	}
	return keys, rawHdr, nil
}
