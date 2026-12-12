#!/usr/bin/env bash
# Helper: long incremental release build inside WSL that survives the
# invoking shell (used because the tool sandbox caps foreground calls).
export PATH="$HOME/.cargo/bin:$PATH"
cd /mnt/d/usecastor/castor
export CARGO_TARGET_DIR=/home/apath/.castor-build-target
cargo build --release --bins -j 8 > /tmp/castor_wsl_build.log 2>&1
echo "EXIT=$?" >> /tmp/castor_wsl_build.log
install -m 0755 "$CARGO_TARGET_DIR/release/castor" /mnt/d/usecastor/castor/target/release/castor
echo "INSTALLED" >> /tmp/castor_wsl_build.log
/mnt/d/usecastor/castor/target/release/castor --version >> /tmp/castor_wsl_build.log 2>&1