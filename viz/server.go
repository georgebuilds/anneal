//go:build !js

package viz

import (
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"strings"
)

//go:embed static
var staticFiles embed.FS

// StaticFS returns the embedded static directory (index.html, style.css,
// app.js, optional anneal.wasm, wasm_exec.js). The studio's W4 visualize
// view mounts these under /visualize/ so the existing viz artifact runs
// verbatim inside an iframe. Other callers should treat the returned FS
// as read-only.
func StaticFS() (fs.FS, error) {
	return fs.Sub(staticFiles, "static")
}

// NewHandler constructs the HTTP handler served by Serve(addr), enforcing
// loopback DNS-rebinding and cross-site request guards on /api/* endpoints.
func NewHandler() (http.Handler, error) {
	mux := http.NewServeMux()

	staticFS, err := fs.Sub(staticFiles, "static")
	if err != nil {
		return nil, fmt.Errorf("viz: embed static: %w", err)
	}
	mux.Handle("/", http.FileServer(http.FS(staticFS)))

	mux.HandleFunc("/api/graph", guardVizAPI(func(w http.ResponseWriter, r *http.Request) {
		name := r.URL.Query().Get("name")
		if name == "" {
			name = "mlp"
		}
		g, err := BuildGraph(name)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		b, err := g.ToJSON()
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		// w.Write error: client disconnected mid-response; nothing useful to do.
		_, _ = w.Write(b)
	}))

	mux.HandleFunc("/api/timeline", guardVizAPI(func(w http.ResponseWriter, r *http.Request) {
		name := r.URL.Query().Get("name")
		if name == "" {
			name = "mlp"
		}
		t, err := BuildTimeline(name)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		b, err := t.ToJSON()
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		// w.Write error: client disconnected mid-response; nothing useful to do.
		_, _ = w.Write(b)
	}))

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !isVizLoopbackHostAllowed(r) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "non-local Host header rejected on loopback listener"})
			return
		}
		mux.ServeHTTP(w, r)
	}), nil
}

// Serve starts an HTTP server on addr that serves the visualizer SPA and a
// REST API endpoint at /api/graph?name=<model>.
//
// The browser first tries the WASM path (anneal.wasm in static/), falling back
// to the REST endpoint so the viz works whether or not the WASM binary has been
// compiled. Build the WASM binary with:
//
//	GOOS=js GOARCH=wasm go build -o viz/static/anneal.wasm ./viz/wasm/
func Serve(addr string) error {
	h, err := NewHandler()
	if err != nil {
		return err
	}
	return http.ListenAndServe(addr, h)
}

func isVizLoopbackHostAllowed(r *http.Request) bool {
	la, ok := r.Context().Value(http.LocalAddrContextKey).(net.Addr)
	if !ok || la == nil {
		return true
	}
	localHost, _, err := net.SplitHostPort(la.String())
	if err != nil {
		return true
	}
	ip := net.ParseIP(localHost)
	if ip == nil || !ip.IsLoopback() {
		return true
	}
	reqHost := r.Host
	if h, _, err := net.SplitHostPort(r.Host); err == nil {
		reqHost = h
	}
	reqHost = strings.TrimPrefix(strings.TrimSuffix(strings.ToLower(strings.TrimSpace(reqHost)), "]"), "[")
	if reqHost == "localhost" || strings.HasSuffix(reqHost, ".localhost") {
		return true
	}
	reqIP := net.ParseIP(reqHost)
	return reqIP != nil && reqIP.IsLoopback()
}

func guardVizAPI(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if strings.EqualFold(strings.TrimSpace(r.Header.Get("Sec-Fetch-Site")), "cross-site") {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "cross-site request blocked"})
			return
		}
		if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" {
			u, err := url.Parse(origin)
			if err != nil || u.Host == "" || !strings.EqualFold(u.Host, r.Host) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusForbidden)
				_ = json.NewEncoder(w).Encode(map[string]string{"error": "Origin header does not match Host"})
				return
			}
		}
		next(w, r)
	}
}
