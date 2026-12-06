#!/bin/sh
#
# Tear down worktree-local dependencies, build artifacts, and coverage outputs
# for anneal while preserving shared Go (GOMODCACHE / GOCACHE) and npm caches
# for sibling worktrees.

set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

# Remove worktree-local frontend dependencies.
rm -rf -- "$ROOT/node_modules"

# Remove worktree-local compiled binaries and build outputs.
rm -rf -- "$ROOT/bin"
rm -f -- "$ROOT/anneal" "$ROOT/anneal.exe" "$ROOT/wasm"
find "$ROOT" -path "$ROOT/.git" -prune -o \( -type f -o -type l \) -name '*.test' -exec rm -f -- {} +

# Remove worktree-local Go and JS test coverage outputs.
rm -rf -- "$ROOT/coverage-js"
rm -f -- "$ROOT/coverage.txt" "$ROOT/coverage.out" "$ROOT/coverage.html"
find "$ROOT" -path "$ROOT/.git" -prune -o \( -type f -o -type l \) -name '*.out' -exec rm -f -- {} +

printf 'anneal worktree teardown complete (shared Go and npm caches preserved).\n'
