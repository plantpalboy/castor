#!/usr/bin/env bash
# Build Castor 2.0.0 for Linux and install it where bin/castor.js looks first
# (target/release/castor). The stale Nov-30 1.6.0 binary that the WSL-connected
# Antigravity session was running lives at exactly that path, so this replaces it.
#
# Compiles into ext4 (fast target dir), then copies the artifact across 9p once.
set -euo pipefail

SRC=/mnt/d/usecastor/castor
OUT=/mnt/d/usecastor/castor/target/release/castor
TDIR=${CARGO_TARGET_DIR:-/home/apath/.castor-build-target}

# Non-login shells (`wsl -e bash scripts/build_castor_linux_wsl.sh`) do not
# source ~/.profile, so cargo's default location is not on PATH.
export PATH="$HOME/.cargo/bin:$PATH"

cd "$SRC"
echo "[build] repo=$(git rev-parse --short HEAD 2>/dev/null || echo nogit) target=$TDIR"
CARGO_TARGET_DIR="$TDIR" cargo build --release --bins -j "${JOBS:-6}"

install -m 0755 "$TDIR/release/castor" "$OUT"
echo "[build] installed $OUT"
"$OUT" --version
