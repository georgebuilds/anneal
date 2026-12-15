//go:build !js

package main

import (
	"context"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/georgebuilds/anneal/tui"
)

func TestSSETrain_MarshalErrorCancelsRunnerAndSkipsDone(t *testing.T) {
	var runnerCanceled atomic.Bool
	var runnerExited atomic.Bool

	withStubTrainRunner(t, func(ctx context.Context, _ string, _ int, emit func(tui.Snapshot)) error {
		defer runnerExited.Store(true)
		emit(tui.Snapshot{
			Step:     1,
			MaxSteps: 10,
			Loss:     float32(math.NaN()),
			HasLoss:  true,
			Phase:    tui.PhaseTraining,
		})
		select {
		case <-ctx.Done():
			runnerCanceled.Store(true)
			time.Sleep(25 * time.Millisecond)
		case <-time.After(500 * time.Millisecond):
		}
		return nil
	})

	req := httptest.NewRequest(http.MethodGet, "/sse/train?model=mlp&steps=10&bundle=0", nil)
	rec := httptest.NewRecorder()
	handleSSETrain(rec, req)

	if !runnerCanceled.Load() {
		t.Error("handleSSETrain did not cancel runner context after marshal error")
	}
	if !runnerExited.Load() {
		t.Error("handleSSETrain returned before background runner exited after marshal error")
	}
	body := rec.Body.String()
	if !strings.Contains(body, "event: error\n") {
		t.Errorf("expected event: error frame in SSE body, got:\n%s", body)
	}
	if strings.Contains(body, "event: done\n") {
		t.Errorf("handleSSETrain emitted event: done after marshal error:\n%s", body)
	}
}

func TestSSETrain_DisconnectAwaitsRunnerExit(t *testing.T) {
	var runnerExited atomic.Bool
	ctx, cancel := context.WithCancel(context.Background())

	withStubTrainRunner(t, func(rctx context.Context, _ string, _ int, emit func(tui.Snapshot)) error {
		defer runnerExited.Store(true)
		emit(tui.Snapshot{Step: 1, MaxSteps: 10, Loss: 1.0, HasLoss: true, Phase: tui.PhaseTraining})
		cancel()
		<-rctx.Done()
		time.Sleep(30 * time.Millisecond)
		return nil
	})

	req := httptest.NewRequest(http.MethodGet, "/sse/train?model=mlp&steps=10&bundle=0", nil).WithContext(ctx)
	rec := httptest.NewRecorder()
	handleSSETrain(rec, req)

	if !runnerExited.Load() {
		t.Error("handleSSETrain returned while runner goroutine was still active after disconnect")
	}
	if strings.Contains(rec.Body.String(), "event: done\n") {
		t.Errorf("handleSSETrain emitted event: done after disconnect:\n%s", rec.Body.String())
	}
}

func TestSSEGenerate_MarshalErrorCancelsRunnerAndSkipsDone(t *testing.T) {
	var runnerCanceled atomic.Bool
	var runnerExited atomic.Bool

	origMarshal := sseMarshalTokenFn
	sseMarshalTokenFn = func(any) ([]byte, error) {
		return nil, errors.New("injected marshal error")
	}
	t.Cleanup(func() { sseMarshalTokenFn = origMarshal })

	withStubGenerateRunner(t, func(ctx context.Context, _, _ string, _ int, _ bool, emit func(tui.TokenSnapshot)) error {
		defer runnerExited.Store(true)
		emit(tui.TokenSnapshot{
			Step:      0,
			MaxTokens: 10,
			TokenText: "hello",
			Phase:     tui.PhaseTraining,
		})
		select {
		case <-ctx.Done():
			runnerCanceled.Store(true)
			time.Sleep(25 * time.Millisecond)
		case <-time.After(500 * time.Millisecond):
		}
		return nil
	})

	req := httptest.NewRequest(http.MethodGet, "/sse/generate?model=gpt2&prompt=hi&tokens=10&bundle=0", nil)
	rec := httptest.NewRecorder()
	handleSSEGenerate(rec, req)

	if !runnerCanceled.Load() {
		t.Error("handleSSEGenerate did not cancel runner context after marshal error")
	}
	if !runnerExited.Load() {
		t.Error("handleSSEGenerate returned before background runner exited after marshal error")
	}
	body := rec.Body.String()
	if !strings.Contains(body, "event: error\n") {
		t.Errorf("expected event: error frame in SSE body, got:\n%s", body)
	}
	if strings.Contains(body, "event: done\n") {
		t.Errorf("handleSSEGenerate emitted event: done after marshal error:\n%s", body)
	}
}

func TestSSEGenerate_DisconnectAwaitsRunnerExit(t *testing.T) {
	var runnerExited atomic.Bool
	ctx, cancel := context.WithCancel(context.Background())

	withStubGenerateRunner(t, func(rctx context.Context, _, _ string, _ int, _ bool, emit func(tui.TokenSnapshot)) error {
		defer runnerExited.Store(true)
		emit(tui.TokenSnapshot{Step: 0, MaxTokens: 10, TokenText: "hi", Phase: tui.PhaseTraining})
		cancel()
		<-rctx.Done()
		time.Sleep(30 * time.Millisecond)
		return nil
	})

	req := httptest.NewRequest(http.MethodGet, "/sse/generate?model=gpt2&prompt=hi&tokens=10&bundle=0", nil).WithContext(ctx)
	rec := httptest.NewRecorder()
	handleSSEGenerate(rec, req)

	if !runnerExited.Load() {
		t.Error("handleSSEGenerate returned while runner goroutine was still active after disconnect")
	}
	if strings.Contains(rec.Body.String(), "event: done\n") {
		t.Errorf("handleSSEGenerate emitted event: done after disconnect:\n%s", rec.Body.String())
	}
}
