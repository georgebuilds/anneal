#!/usr/bin/env python3
"""Verify Anneal's versioned install from a local Go module proxy.

Run from the repository root with Go, Git and Python 3. Populate the Go
module cache with `go mod download` first. An optional Git ref defaults to HEAD.
"""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def main(ref):
    module = "github.com/georgebuilds/anneal"
    version = "v0.0.0-version-fixture"
    archive = subprocess.check_output(["git", "archive", ref])
    env = dict(os.environ, GOFLAGS="", GOTOOLCHAIN="local", GOWORK="off")
    cache = Path(
        subprocess.check_output(["go", "env", "GOMODCACHE"], env=env, text=True).strip()
    )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        proxy = root / "proxy"
        versions = proxy / module / "@v"
        versions.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            mod_file = source.extractfile("go.mod")
            (versions / f"{version}.mod").write_bytes(mod_file.read())
            with zipfile.ZipFile(
                versions / f"{version}.zip", "w", zipfile.ZIP_DEFLATED
            ) as package:
                for entry in source:
                    if entry.isfile():
                        package.writestr(
                            f"{module}@{version}/{entry.name}", source.extractfile(entry).read()
                        )
        (versions / f"{version}.info").write_text(
            json.dumps({"Version": version, "Time": "2000-01-01T00:00:00Z"}),
            encoding="utf-8",
        )
        env.update(
            GOENV="off",
            GOBIN=str(root / "bin"),
            GOMODCACHE=str(root / "cache"),
            GOPATH=str(root / "gopath"),
            GOPRIVATE="",
            GONOPROXY="",
            GOSUMDB="off",
            GOPROXY=f"{proxy.as_uri()},{(cache / 'cache' / 'download').as_uri()}",
        )
        subprocess.run(
            ["go", "install", f"{module}/cmd/anneal@{version}"],
            cwd=root,
            env=env,
            check=True,
        )
        binary = root / "bin" / ("anneal.exe" if os.name == "nt" else "anneal")
        for flag in ("--version", "version"):
            result = subprocess.run(
                [binary, flag], capture_output=True, text=True, check=True
            )
            expected = f"anneal {version}\n"
            if result.stdout != expected or result.stderr:
                sys.exit(
                    f"{flag}: expected {expected!r}, got {result.stdout!r} "
                    f"(stderr {result.stderr!r})"
                )
            print(f"{flag}: {result.stdout}", end="")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit(f"usage: {sys.argv[0]} [git-ref]")
    main(sys.argv[1] if len(sys.argv) == 2 else "HEAD")
