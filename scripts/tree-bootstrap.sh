#!/bin/sh
#
# Bootstrap a git worktree for anneal.
#
# - Checks for the Go toolchain on PATH (plus /usr/local/go/bin and $HOME/.local/bin).
# - Ensures shared Go cache directories (GOMODCACHE / GOCACHE) exist and warms
#   `go mod download` when `go` is available (logs a warning and continues when absent).
# - Hydrates worktree-local node_modules via a lockfile-verified hardlink/clone from
#   an existing worktree when possible, falling back to `npm ci --prefer-offline`
#   backed by the shared npm cache.
# - Safe to run repeatedly (idempotent).

set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

for candidate_dir in /usr/local/go/bin "${HOME:-}/.local/bin"; do
	if [ -n "$candidate_dir" ] && [ -d "$candidate_dir" ]; then
		case ":$PATH:" in
			*":$candidate_dir:"*) ;;
			*) PATH="$PATH:$candidate_dir" ;;
		esac
	fi
done
export PATH

hash_file() {
	file_path="$1"
	if command -v sha256sum >/dev/null 2>&1; then
		sha256sum "$file_path" | awk '{print $1}'
	elif command -v shasum >/dev/null 2>&1; then
		shasum -a 256 "$file_path" | awk '{print $1}'
	elif command -v node >/dev/null 2>&1; then
		node -e "const fs = require('node:fs'), crypto = require('node:crypto'); process.stdout.write(crypto.createHash('sha256').update(fs.readFileSync(process.argv[1])).digest('hex'));" "$file_path"
	else
		return 1
	fi
}

bootstrap_go() {
	if ! command -v go >/dev/null 2>&1; then
		cache_root="${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}"
		gocache_dir="${GOCACHE:-$cache_root/go-build}"
		gopath_dir="${GOPATH:-${HOME:-/tmp}/go}"
		gomodcache_dir="${GOMODCACHE:-$gopath_dir/pkg/mod}"

		if [ -n "$gocache_dir" ] && [ "$gocache_dir" != "off" ]; then
			mkdir -p "$gocache_dir"
		fi
		if [ -n "$gomodcache_dir" ] && [ "$gomodcache_dir" != "off" ]; then
			mkdir -p "$gomodcache_dir"
		fi

		printf 'warning: go toolchain not found (checked PATH, /usr/local/go/bin, %s/.local/bin); shared Go cache dirs prepared, skipping go mod download.\n' "${HOME:-~}" >&2
		return 0
	fi

	gomodcache_dir="${GOMODCACHE:-$(go env GOMODCACHE)}"
	gocache_dir="${GOCACHE:-$(go env GOCACHE)}"

	if [ -n "$gomodcache_dir" ] && [ "$gomodcache_dir" != "off" ]; then
		mkdir -p "$gomodcache_dir"
		export GOMODCACHE="$gomodcache_dir"
	fi

	if [ -n "$gocache_dir" ] && [ "$gocache_dir" != "off" ]; then
		mkdir -p "$gocache_dir"
		export GOCACHE="$gocache_dir"
	fi

	printf 'anneal worktree bootstrap: %s\n' "$(go version)"
	printf '  GOMODCACHE=%s\n' "${gomodcache_dir:-<default>}"
	printf '  GOCACHE=%s\n' "${gocache_dir:-<default>}"

	if [ -f "$ROOT/go.mod" ]; then
		go mod download
	fi
}

verify_node_modules() {
	[ -f "$ROOT/node_modules/.package-lock.json" ] || return 1
	[ -e "$ROOT/node_modules/.bin/vitest" ] || return 1
	if command -v node >/dev/null 2>&1; then
		node -e "import('@resvg/resvg-js').then(() => process.exit(0)).catch(() => process.exit(1));" >/dev/null 2>&1 || return 1
	fi
	return 0
}

copy_node_modules() {
	src="$1"
	dst="$2"
	case "$(uname -s)" in
		Darwin)
			cp -c -R -p "$src" "$dst" 2>/dev/null
			;;
		*)
			cp -al "$src" "$dst" 2>/dev/null
			;;
	esac
}

try_hydrate_from_dir() {
	cand="$1"
	root_real="$2"
	lock_hash="$3"
	expected_stamp="$4"
	stamp_file="$5"

	[ -d "$cand" ] || return 1
	cand_real="$(CDPATH= cd -- "$cand" 2>/dev/null && pwd -P || true)"
	[ -n "$cand_real" ] || return 1
	[ "$cand_real" != "$root_real" ] || return 1

	[ -f "$cand_real/package-lock.json" ] || return 1
	[ -f "$cand_real/node_modules/.package-lock.json" ] || return 1
	[ -e "$cand_real/node_modules/.bin/vitest" ] || return 1

	cand_lock_hash="$(hash_file "$cand_real/package-lock.json" 2>/dev/null || true)"
	[ "$cand_lock_hash" = "$lock_hash" ] || return 1

	if [ -f "$cand_real/node_modules/.tree-bootstrap-stamp" ]; then
		cand_stamp="$(cat "$cand_real/node_modules/.tree-bootstrap-stamp" 2>/dev/null || true)"
		[ "$cand_stamp" = "$expected_stamp" ] || return 1
	fi

	rm -rf -- "$ROOT/node_modules"
	if ! copy_node_modules "$cand_real/node_modules" "$ROOT/node_modules"; then
		rm -rf -- "$ROOT/node_modules"
		return 1
	fi

	# Detach per-worktree mutable cache/stamp paths so we never mutate hardlinked inodes.
	rm -rf -- "$ROOT/node_modules/.vite" "$ROOT/node_modules/.cache" "$stamp_file"

	if ! verify_node_modules; then
		rm -rf -- "$ROOT/node_modules"
		return 1
	fi

	printf '%s\n' "$expected_stamp" >"$stamp_file"
	printf 'anneal worktree bootstrap: hydrated node_modules from %s\n' "$cand_real"
	return 0
}

hydrate_node_modules_from_worktree() {
	lock_hash="$1"
	expected_stamp="$2"
	stamp_file="$3"

	if ! command -v git >/dev/null 2>&1; then
		return 1
	fi

	worktree_list="$(git worktree list --porcelain 2>/dev/null || true)"
	if [ -z "$worktree_list" ]; then
		common_git_dir="$(git rev-parse --git-common-dir 2>/dev/null || true)"
		if [ -n "$common_git_dir" ]; then
			common_git_abs="$(CDPATH= cd -- "$common_git_dir" 2>/dev/null && pwd -P || true)"
			if [ -n "$common_git_abs" ] && [ "$(basename -- "$common_git_abs")" = ".git" ]; then
				worktree_list="worktree $(dirname -- "$common_git_abs")"
			fi
		fi
	fi
	[ -n "$worktree_list" ] || return 1

	root_real="$(CDPATH= cd -- "$ROOT" && pwd -P)"
	while IFS= read -r line; do
		case "$line" in
			"worktree "*)
				cand="${line#worktree }"
				if try_hydrate_from_dir "$cand" "$root_real" "$lock_hash" "$expected_stamp" "$stamp_file"; then
					return 0
				fi
				;;
		esac
	done <<EOF
$worktree_list
EOF

	return 1
}

bootstrap_node() {
	if [ ! -f "$ROOT/package-lock.json" ]; then
		return 0
	fi

	if ! command -v npm >/dev/null 2>&1; then
		printf 'warning: npm not found (checked PATH and %s/.local/bin); skipping node_modules hydration.\n' "${HOME:-~}" >&2
		return 0
	fi

	npm_cache_dir="${npm_config_cache:-${NPM_CONFIG_CACHE:-}}"
	if [ -z "$npm_cache_dir" ]; then
		npm_cache_dir="$(npm config get cache 2>/dev/null || true)"
	fi
	if [ -z "$npm_cache_dir" ] || [ "$npm_cache_dir" = "undefined" ]; then
		npm_cache_dir="${HOME:-/tmp}/.npm"
	fi
	mkdir -p "$npm_cache_dir"
	export npm_config_cache="$npm_cache_dir"

	lock_hash="$(hash_file "$ROOT/package-lock.json")"
	if command -v node >/dev/null 2>&1; then
		runtime_tag="$(node -p 'process.platform + ":" + process.arch + ":" + process.versions.modules')"
	else
		runtime_tag="$(uname -s):$(uname -m)"
	fi
	expected_stamp="${lock_hash}:${runtime_tag}"
	stamp_file="$ROOT/node_modules/.tree-bootstrap-stamp"

	if [ -f "$stamp_file" ] && [ "$(cat "$stamp_file" 2>/dev/null || true)" = "$expected_stamp" ] && verify_node_modules; then
		printf 'anneal worktree bootstrap: node_modules already up to date.\n'
		return 0
	fi

	if hydrate_node_modules_from_worktree "$lock_hash" "$expected_stamp" "$stamp_file"; then
		return 0
	fi

	printf 'anneal worktree bootstrap: hydrating node_modules via npm ci (cache=%s)\n' "$npm_cache_dir"
	npm ci --prefer-offline --no-audit --no-fund
	verify_node_modules
	rm -f -- "$stamp_file"
	printf '%s\n' "$expected_stamp" >"$stamp_file"
}

bootstrap_go
bootstrap_node
printf 'anneal worktree bootstrap complete.\n'
