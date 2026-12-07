package viz

import (
	"testing"

	"github.com/georgebuilds/anneal/tensor/npy"
	"github.com/georgebuilds/anneal/tensor/safetensors"
)

func TestTensorInfoRejectsDoubleNegativeDimsAndHandles64BitShapes(t *testing.T) {
	// Previously [-1, -2] multiplied (-1)*(-2) = +2 > 0, bypassing `if numel < 0`!
	infoNpy := npyTensorInfo("bad", npy.InspectEntry{DType: "<f4", Shape: []int64{-1, -2}})
	if infoNpy.Numel != 0 || infoNpy.Bytes != 0 {
		t.Errorf("npyTensorInfo([-1,-2]) = Numel=%d Bytes=%d, want 0, 0", infoNpy.Numel, infoNpy.Bytes)
	}
	infoST := safetensorsTensorInfo(safetensors.InspectEntry{Name: "bad", DType: "F32", Shape: []int64{-1, -2}})
	if infoST.Numel != 0 || infoST.Bytes != 0 {
		t.Errorf("safetensorsTensorInfo([-1,-2]) = Numel=%d Bytes=%d, want 0, 0", infoST.Numel, infoST.Bytes)
	}

	// Large 64-bit shape (65536 x 65536 = 4,294,967,296 elements > MaxInt32)
	// must not overflow on 32-bit js/wasm.
	large := safetensorsTensorInfo(safetensors.InspectEntry{Name: "big", DType: "F32", Shape: []int64{65536, 65536}})
	const wantNumel = int64(65536) * int64(65536)
	if large.Numel != wantNumel || large.Bytes != wantNumel*4 {
		t.Errorf("large TensorInfo = Numel=%d Bytes=%d, want %d, %d", large.Numel, large.Bytes, wantNumel, wantNumel*4)
	}
}
