package npy_test

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/georgebuilds/anneal/tensor/npy"
)

func buildRawNPYv2(hdr string, payload []byte) []byte {
	padded := hdr + "\n"
	out := make([]byte, 12+len(padded)+len(payload))
	copy(out[:6], []byte{0x93, 'N', 'U', 'M', 'P', 'Y'})
	out[6] = 2
	out[7] = 0
	binary.LittleEndian.PutUint32(out[8:12], uint32(len(padded)))
	copy(out[12:], []byte(padded))
	copy(out[12+len(padded):], payload)
	return out
}

func TestReadBytesRejectsWrappingHeaderNegativeDimsAndNonPositiveItemSize(t *testing.T) {
	// v2 headerLen = 0xFFFFFFFC wraps 12 + int32(headerLen) on 32-bit architectures (js/wasm)
	// and exceeds buffer length on 64-bit; must return clean error without slice panic.
	wrap := make([]byte, 16)
	copy(wrap[:6], []byte{0x93, 'N', 'U', 'M', 'P', 'Y'})
	wrap[6] = 2
	wrap[7] = 0
	binary.LittleEndian.PutUint32(wrap[8:12], 0xFFFFFFFC)
	if _, err := npy.ReadBytes(wrap); err == nil {
		t.Error("ReadBytes accepted wrapping v2 header length 0xFFFFFFFC")
	}

	// Negative dimension (-1, 2) must error cleanly without panic.
	negShape := buildRawNPYv2("{'descr': '<f4', 'fortran_order': False, 'shape': (-1, 2), }", nil)
	if _, err := npy.ReadBytes(negShape); err == nil {
		t.Error("ReadBytes accepted negative shape (-1, 2)")
	}

	// Non-positive itemSize ('<f0' and '<f-4') must error cleanly.
	for _, d := range []string{"<f0", "<f-4"} {
		badDescr := buildRawNPYv2(fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (2,), }", d), make([]byte, 8))
		if _, err := npy.ReadBytes(badDescr); err == nil {
			t.Errorf("ReadBytes accepted invalid itemSize descriptor %q", d)
		}
	}
}
