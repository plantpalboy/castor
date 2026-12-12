#!/bin/bash
# Sets up symlinks in WSL pointing directly to the tracked scripts in this repo.
# The repo root is derived from this script's own location (portable across
# drives/users); the Windows-side user home is overridable via WIN_HOME.
set -e

# Repo root: this script lives at <repo>/scripts/wsl/setup_links.sh, so the
# repo root is two levels up. Derived at runtime (symlink-resolved) - no
# hardcoded drive/path.
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)"
SOURCE_DIR="$REPO_ROOT/scripts/wsl"

# Windows-side user home (the Windows master .gemini). NTFS is case-insensitive,
# so the WSL username resolves to the Windows profile dir. Overridable.
WIN_HOME="${WIN_HOME:-/mnt/c/Users/$(whoami)}"

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Error: $SOURCE_DIR not found. Is the Windows drive mounted?" >&2
  exit 1
fi

mkdir -p ~/qwen-serving/launchers

# Link launchers
ln -sf "$SOURCE_DIR/lib.sh" ~/qwen-serving/launchers/lib.sh
ln -sf "$SOURCE_DIR/start_swarm.sh" ~/qwen-serving/launchers/start_swarm.sh
ln -sf "$SOURCE_DIR/start_turbo.sh" ~/qwen-serving/launchers/start_turbo.sh
ln -sf "$SOURCE_DIR/start_huge.sh" ~/qwen-serving/launchers/start_huge.sh
ln -sf "$SOURCE_DIR/start_fast.sh" ~/qwen-serving/launchers/start_fast.sh
ln -sf "$SOURCE_DIR/status.sh" ~/qwen-serving/launchers/status.sh
ln -sf "$SOURCE_DIR/stop_server.sh" ~/qwen-serving/launchers/stop_server.sh
ln -sf "$SOURCE_DIR/start_uncensored.sh" ~/qwen-serving/launchers/start_uncensored.sh
ln -sf "$SOURCE_DIR/start_uncensored_fast.sh" ~/qwen-serving/launchers/start_uncensored_fast.sh
ln -sf "$SOURCE_DIR/start_uncensored_noreason.sh" ~/qwen-serving/launchers/start_uncensored_noreason.sh
ln -sf "$SOURCE_DIR/kill_all_tasks.sh" ~/qwen-serving/launchers/kill_all_tasks.sh
# Link home helpers
ln -sf "$SOURCE_DIR/wait_ready.sh" ~/wait_ready.sh
ln -sf "$SOURCE_DIR/run_qb.sh" ~/run_qb.sh
ln -sf "$SOURCE_DIR/wait_qb.sh" ~/wait_qb.sh

# Link global Antigravity & Claude configuration
mkdir -p ~/.gemini/config ~/.claude ~/.gemini/antigravity-ide/mcp
ln -sf "$REPO_ROOT/GEMINI.md" ~/.gemini/GEMINI.md
ln -sf "$REPO_ROOT/CLAUDE.md" ~/.claude/CLAUDE.md

# Symlink Antigravity IDE lazy MCP schemas & instructions from Windows canonical master
rm -rf ~/.gemini/antigravity-ide/mcp/castor
ln -sfn "$WIN_HOME/.gemini/antigravity-ide/mcp/castor" ~/.gemini/antigravity-ide/mcp/castor

# Symlink Castor unified state directory to Windows master
mkdir -p "$WIN_HOME/.castor"
if [ ! -L ~/.castor ]; then
  if [ -d ~/.castor ]; then
    cp -rn ~/.castor/* "$WIN_HOME/.castor/" 2>/dev/null || true
    rm -rf ~/.castor
  fi
fi
ln -sfn "$WIN_HOME/.castor" ~/.castor

# WSL-specific MCP config pointing to Castor binary.
#
# NOTE on the shared home: ~/.gemini may be a symlink to (or shared with) the
# Windows master home, where `castor install` writes a WINDOWS binary path.
# This script replaces that entry with the WSL binary path on purpose — but
# say so, because re-running `castor install` from Windows will replace it
# back (the two sides clobber each other by design; run whichever registration
# matches the client you actually launch).
CASTOR_BIN="$REPO_ROOT/target/release/castor"
if [ ! -f "$CASTOR_BIN" ]; then
  CASTOR_BIN="$REPO_ROOT/target/debug/castor"
fi
MCP_CONFIG="$HOME/.gemini/config/mcp_config.json"
if [ -f "$MCP_CONFIG" ]; then
  EXISTING_CMD=$(python3 - "$MCP_CONFIG" << 'PYEOF' 2>/dev/null || true
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as fp:
        data = json.load(fp)
    print(data.get("mcpServers", {}).get("castor", {}).get("command", ""))
except Exception:
    pass
PYEOF
)
  case "$EXISTING_CMD" in
    *.exe|[A-Za-z]:*|/mnt/*)
      echo "[setup_links] WARNING: replacing the existing castor MCP registration"
      echo "[setup_links]   command '$EXISTING_CMD' (from the Windows side of the shared home)"
      echo "[setup_links]   with the WSL binary '$CASTOR_BIN'. Running 'castor install'"
      echo "[setup_links]   on Windows will replace it back."
      ;;
  esac
fi
mkdir -p "$(dirname "$MCP_CONFIG")"
cat > "$MCP_CONFIG" << EOF
{
  "mcpServers": {
    "castor": {
      "command": "$CASTOR_BIN",
      "args": ["mcp"]
    }
  }
}
EOF

# Make executable
chmod +x "$SOURCE_DIR"/*.sh

echo "All WSL symlinks and MCP configurations successfully initialized."
