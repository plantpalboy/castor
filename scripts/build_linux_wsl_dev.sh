#!/usr/bin/env bash
# Dev helper: build the Linux release inside WSL, logging into the workspace.
set -uo pipefail
export CARGO_TARGET_DIR=/home/apath/.castor-build-target
export PATH="$HOME/.cargo/bin:$PATH"
cd /mnt/d/usecastor/castor
cargo build --release --bins -j "${JOBS:-6}" > /mnt/d/usecastor/castor/target/linux_build.log 2>&1
rc=$?
echo "EXIT=$rc"
tail -3 /mnt/d/usecastor/castor/target/linux_build.log
exit $rc