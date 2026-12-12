package webgpu

import "testing"

func TestGPUOwnerRejectsWorkAfterClose(t *testing.T) {
	d := &Device{jobs: make(chan gpuJob)}
	go d.gpuOwnerLoop()
	started := make(chan struct{})
	finish := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		done <- d.onGPU(func() error {
			close(started)
			<-finish
			return nil
		})
	}()
	<-started

	closed := make(chan struct{})
	go func() {
		d.Close()
		close(closed)
	}()
	close(finish)
	if err := <-done; err != nil {
		t.Fatalf("job admitted before Close failed: %v", err)
	}
	<-closed
	if err := d.onGPU(func() error {
		t.Error("job ran after Close")
		return nil
	}); err == nil {
		t.Fatal("job after Close did not report an error")
	}
	d.Close()
}
