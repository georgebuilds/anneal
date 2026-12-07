//go:build !js

package viz

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestVizServerBlocksCrossSiteAndDNSRebindAndOmitsWildcardCORS(t *testing.T) {
	h, err := NewHandler()
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()

	// 1. Same-origin /api/graph succeeds without wildcard Access-Control-Allow-Origin.
	resp, err := http.Get(srv.URL + "/api/graph?name=mlp")
	if err != nil {
		t.Fatalf("GET /api/graph: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/graph status = %d, want 200", resp.StatusCode)
	}
	if acao := resp.Header.Get("Access-Control-Allow-Origin"); acao != "" {
		t.Errorf("Access-Control-Allow-Origin = %q, want empty", acao)
	}

	// 2. Cross-site Fetch Metadata rejected.
	reqCS, err := http.NewRequest(http.MethodGet, srv.URL+"/api/timeline?name=mlp", nil)
	if err != nil {
		t.Fatal(err)
	}
	reqCS.Header.Set("Sec-Fetch-Site", "cross-site")
	respCS, err := http.DefaultClient.Do(reqCS)
	if err != nil {
		t.Fatal(err)
	}
	_ = respCS.Body.Close()
	if respCS.StatusCode != http.StatusForbidden {
		t.Errorf("cross-site /api/timeline status = %d, want 403", respCS.StatusCode)
	}

	// 3. DNS-rebinding Host header rejected on loopback listener.
	reqRebind, err := http.NewRequest(http.MethodGet, srv.URL+"/api/graph?name=mlp", nil)
	if err != nil {
		t.Fatal(err)
	}
	reqRebind.Host = "evil.rebind.example:3000"
	respRebind, err := http.DefaultClient.Do(reqRebind)
	if err != nil {
		t.Fatal(err)
	}
	_ = respRebind.Body.Close()
	if respRebind.StatusCode != http.StatusForbidden {
		t.Errorf("DNS-rebinding /api/graph status = %d, want 403", respRebind.StatusCode)
	}
}
