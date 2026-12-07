//go:build !js

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"regexp"
	"strings"
	"testing"

	"github.com/georgebuilds/anneal/backend"
	"github.com/georgebuilds/anneal/backend/cpu"
	"github.com/georgebuilds/anneal/internal/bundle"
)

func TestStudioAPIBlocksCrossSiteCrossOriginAndDNSRebind(t *testing.T) {
	withStubTrainRunner(t, stubRunner(1))
	srv := newWebServer(t)

	// 1. Sec-Fetch-Site: cross-site on /sse/train -> 403.
	req1, err := http.NewRequest(http.MethodGet, srv.URL+"/sse/train?model=mlp&steps=1&bundle=0", nil)
	if err != nil {
		t.Fatal(err)
	}
	req1.Header.Set("Sec-Fetch-Site", "cross-site")
	resp1, err := http.DefaultClient.Do(req1)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp1.Body.Close()
	if resp1.StatusCode != http.StatusForbidden {
		t.Errorf("cross-site /sse/train status = %d, want 403", resp1.StatusCode)
	}

	// 2. Mismatched Origin on /api/runs -> 403.
	req2, err := http.NewRequest(http.MethodGet, srv.URL+"/api/runs", nil)
	if err != nil {
		t.Fatal(err)
	}
	req2.Header.Set("Origin", "https://evil.example")
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusForbidden {
		t.Errorf("mismatched Origin /api/runs status = %d, want 403", resp2.StatusCode)
	}

	// 3. DNS-rebinding Host header on loopback listener -> 403 on both / and /api/device.
	for _, p := range []string{"/", "/api/device"} {
		req3, err := http.NewRequest(http.MethodGet, srv.URL+p, nil)
		if err != nil {
			t.Fatal(err)
		}
		req3.Host = "rebind.attacker.example:3001"
		resp3, err := http.DefaultClient.Do(req3)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp3.Body.Close()
		if resp3.StatusCode != http.StatusForbidden {
			t.Errorf("DNS-rebinding %s status = %d, want 403", p, resp3.StatusCode)
		}
	}

	// 4. Legitimate same-origin localhost request succeeds.
	req4, err := http.NewRequest(http.MethodGet, srv.URL+"/api/runs", nil)
	if err != nil {
		t.Fatal(err)
	}
	req4.Header.Set("Sec-Fetch-Site", "same-origin")
	req4.Header.Set("Origin", srv.URL)
	resp4, err := http.DefaultClient.Do(req4)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp4.Body.Close()
	if resp4.StatusCode != http.StatusOK {
		t.Errorf("same-origin /api/runs status = %d, want 200", resp4.StatusCode)
	}
}

func TestSSETrainPersistsAllLossRowsAndDeliversDoneUnderThrottle(t *testing.T) {
	runDir := t.TempDir()
	t.Setenv("ANNEAL_RUN_DIR", runDir)
	withStubTrainRunner(t, stubRunner(5))
	srv := newWebServer(t)

	resp, err := http.Get(srv.URL + "/sse/train?model=mlp&steps=5")
	if err != nil {
		t.Fatalf("GET /sse/train: %v", err)
	}
	bodyBytes, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	body := string(bodyBytes)
	if !strings.Contains(body, `"phase":"done"`) {
		t.Errorf("SSE stream dropped PhaseDone snapshot under 16ms throttle; body=%s", body)
	}

	summaries, err := bundle.ListBundles(runDir)
	if err != nil || len(summaries) != 1 {
		t.Fatalf("ListBundles = %v, err=%v, want 1 bundle", summaries, err)
	}
	rdr, err := bundle.OpenBundleIn(runDir, string(summaries[0].ID))
	if err != nil {
		t.Fatalf("OpenBundleIn: %v", err)
	}
	rows, err := rdr.Loss()
	if err != nil {
		t.Fatalf("Loss: %v", err)
	}
	if len(rows) != 5 {
		t.Errorf("bundle loss.csv persisted %d rows, want all 5 steps", len(rows))
	}
}

func TestSSEGenerateNeverDropsFastTokensOrUndercounts(t *testing.T) {
	runDir := t.TempDir()
	t.Setenv("ANNEAL_RUN_DIR", runDir)
	withStubGenerateRunner(t, stubGenerateRunner(6))
	srv := newWebServer(t)

	resp, err := http.Get(srv.URL + "/sse/generate?model=gpt2&prompt=hello&tokens=6")
	if err != nil {
		t.Fatalf("GET /sse/generate: %v", err)
	}
	bodyBytes, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	body := string(bodyBytes)

	re := regexp.MustCompile(`event: done\ndata: (.+)`)
	m := re.FindStringSubmatch(body)
	if m == nil {
		t.Fatalf("missing event: done payload in %q", body)
	}
	var donePayload struct {
		TotalTokens int `json:"total_tokens"`
	}
	if err := json.Unmarshal([]byte(m[1]), &donePayload); err != nil {
		t.Fatalf("unmarshal done payload: %v", err)
	}
	if donePayload.TotalTokens != 6 {
		t.Errorf("done total_tokens = %d, want 6", donePayload.TotalTokens)
	}

	summaries, err := bundle.ListBundles(runDir)
	if err != nil || len(summaries) != 1 {
		t.Fatalf("ListBundles = %v, err=%v, want 1 bundle", summaries, err)
	}
	rdr, err := bundle.OpenBundleIn(runDir, string(summaries[0].ID))
	if err != nil {
		t.Fatalf("OpenBundleIn: %v", err)
	}
	genRows, err := rdr.Generation()
	if err != nil {
		t.Fatalf("Generation: %v", err)
	}
	if len(genRows) != 6 {
		t.Errorf("bundle generation.ndjson persisted %d rows, want 6", len(genRows))
	}
}

func TestCLISpaceSeparatedFlagsAndDeviceHonor(t *testing.T) {
	// 1. anneal graph --device cpu mlp -> reports device: cpu
	var graphBuf bytes.Buffer
	if code := graphCmdW([]string{"--device", "cpu", "mlp"}, &graphBuf); code != 0 {
		t.Fatalf("graphCmdW exit=%d out=%s", code, graphBuf.String())
	}
	if !strings.Contains(graphBuf.String(), "device: cpu\n") {
		t.Errorf("graphCmdW output missing 'device: cpu':\n%s", graphBuf.String())
	}

	// 2. anneal kernels mlp --device cpu -> reports device: cpu (positional before space-separated flag)
	var kernBuf bytes.Buffer
	if code := kernelsCmdW([]string{"mlp", "--device", "cpu"}, &kernBuf); code != 0 {
		t.Fatalf("kernelsCmdW exit=%d out=%s", code, kernBuf.String())
	}
	if !strings.Contains(kernBuf.String(), "device: cpu\n") {
		t.Errorf("kernelsCmdW output missing 'device: cpu':\n%s", kernBuf.String())
	}

	// 3. anneal doctor --device cpu -> succeeds without calling doctorProbeFn
	origProbe := doctorProbeFn
	doctorProbeFn = func() (doctorProbeResult, error) {
		t.Fatal("doctorProbeFn should not be called for --device cpu")
		return doctorProbeResult{}, nil
	}
	defer func() { doctorProbeFn = origProbe }()

	var docBuf bytes.Buffer
	if code := doctorCmdW([]string{"--device", "cpu"}, &docBuf); code != 0 {
		t.Fatalf("doctorCmdW(--device cpu) exit=%d out=%s", code, docBuf.String())
	}
	if !strings.Contains(docBuf.String(), "backend: cpu\n") {
		t.Errorf("doctorCmdW output missing 'backend: cpu':\n%s", docBuf.String())
	}
	var badDocBuf bytes.Buffer
	if code := doctorCmdW([]string{"--device", "tpu"}, &badDocBuf); code == 0 {
		t.Error("doctorCmdW(--device tpu) succeeded, want non-zero exit")
	}

	// 4. anneal train --device cpu --steps 2 --plain mlp -> space-separated flags before model
	var trainBuf bytes.Buffer
	if code := trainCmdW([]string{"--device", "cpu", "--steps", "2", "--plain", "mlp"}, &trainBuf); code != 0 {
		t.Fatalf("trainCmdW space-separated flags exit=%d out=%s", code, trainBuf.String())
	}
	if !strings.Contains(trainBuf.String(), "training mlp") || !strings.Contains(trainBuf.String(), "done - 2 steps") {
		t.Errorf("unexpected trainCmdW output:\n%s", trainBuf.String())
	}

	// 5. splitFlagsAndPositional preserves multi-word prompt around space-separated flags in gpt2 sample
	origOpener := runExecOpener
	runExecOpener = func(device string) (backend.Executor, func(), error) {
		dev, err := cpu.Open()
		return dev, func() { dev.Close() }, err
	}
	defer func() { runExecOpener = origOpener }()
	t.Setenv("ANNEAL_OFFLINE", "1")
	t.Setenv("ANNEAL_CACHE_DIR", t.TempDir())
	var gptBuf bytes.Buffer
	_ = gpt2SampleCmdW([]string{"--device", "cpu", "--max-tokens", "3", "Hello", "world"}, &gptBuf)
	if strings.Contains(gptBuf.String(), "unknown") || strings.Contains(gptBuf.String(), "usage:") {
		t.Errorf("gpt2SampleCmdW misparsed space-separated flags: %s", gptBuf.String())
	}
	_ = context.Background()
}

func TestStudioOfflineFontsAndDefaultLoopbackBind(t *testing.T) {
	srv := newWebServer(t)

	_, htmlBody := get(t, srv, "/")
	for _, forbidden := range []string{"fonts.googleapis.com", "fonts.gstatic.com"} {
		if strings.Contains(htmlBody, forbidden) {
			t.Errorf("studio.html still references external font host %q", forbidden)
		}
	}

	_, cssBody := get(t, srv, "/static/studio.css")
	if !strings.Contains(cssBody, "--font-mono:") {
		t.Error("studio.css missing --font-mono local monospace stack token")
	}
	if strings.Contains(cssBody, "'Inter'") || strings.Contains(cssBody, `"Inter"`) {
		t.Error("studio.css still references external Inter font family")
	}

	var requestedNet, requestedAddr string
	origListen := webListen
	origServe := webServe
	webListen = func(network, address string) (net.Listener, error) {
		requestedNet = network
		requestedAddr = address
		return net.Listen("tcp", "127.0.0.1:0")
	}
	webServe = func(ln net.Listener, _ http.Handler) error {
		_ = ln.Close()
		return nil
	}
	defer func() {
		webListen = origListen
		webServe = origServe
	}()

	if code := webCmd(nil); code != 0 {
		t.Fatalf("webCmd(nil) = %d, want 0", code)
	}
	if requestedNet != "tcp" || requestedAddr != "127.0.0.1:3001" {
		t.Errorf("webCmd(nil) listened on (%q, %q), want (\"tcp\", \"127.0.0.1:3001\")", requestedNet, requestedAddr)
	}
}
