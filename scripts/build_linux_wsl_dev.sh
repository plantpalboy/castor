#!/usr/bin/env bash
# Dev helper: build the Linux release inside WSL, logging into the workspace.
# Paths are derived from the repo root, so this works from any clone location.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.castor-build-target}"
export PATH="$HOME/.cargo/bin:$PATH"
cd "$REPO_ROOT"
mkdir -p target
cargo build --release --bins -j "${JOBS:-6}" > target/linux_build.log 2>&1
rc=$?
echo "EXIT=$rc"
tail -3 target/linux_build.log
exit $rc
