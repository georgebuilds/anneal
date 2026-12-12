package main

import (
	"runtime/debug"
	"testing"
)

func TestVersionFromBuildInfo(t *testing.T) {
	for _, tt := range []struct {
		name string
		info *debug.BuildInfo
		want string
	}{
		{"missing build info", nil, "0.0.0-dev"},
		{"missing module version", &debug.BuildInfo{}, "0.0.0-dev"},
		{"development build", &debug.BuildInfo{Main: debug.Module{Version: "(devel)"}}, "0.0.0-dev"},
		{"tagged install", &debug.BuildInfo{Main: debug.Module{Version: "v0.2.2"}}, "v0.2.2"},
		{"pseudo-version install", &debug.BuildInfo{Main: debug.Module{Version: "v0.2.3-0.20261212000000-123456789abc"}}, "v0.2.3-0.20261212000000-123456789abc"},
		{
			name: "version derived from a local checkout",
			info: &debug.BuildInfo{
				Main:     debug.Module{Version: "v0.2.3-0.20261212000000-123456789abc"},
				Settings: []debug.BuildSetting{{Key: "vcs", Value: "git"}},
			},
			want: "0.0.0-dev",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := versionFromBuildInfo(tt.info, tt.info != nil); got != tt.want {
				t.Errorf("version = %q, want %q", got, tt.want)
			}
		})
	}
}
