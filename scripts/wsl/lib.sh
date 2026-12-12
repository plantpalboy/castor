# Shared setup for the WSL serving launchers (start_swarm.sh, start_turbo.sh).
#
# The common parts every launcher needs, factored out so each launcher sources
# this file and supplies only its own distinct environment variables:
#   1. Kill any stale vLLM / EngineCore (and legacy `castor proxy`) processes,
#      then wait for GPU + port teardown to settle.
#   2. Resolve the serving directory (default `$HOME/qwen-serving`,
#      env-overridable) and the repo root, changing into the serving dir so the
#      launcher's own entrypoint (`single-user/start_qwen.sh`) resolves.
#
# `lib.sh` is a sourced file, not an executable: it carries no `set -e` and no
# `exec`, so the sourcing launcher keeps control of its own error policy and
# terminal command.

# Kill the old vLLM serving processes (and any legacy `castor proxy` — the
# subcommand no longer exists in the castor CLI, but a stale process from an
# old build may still hold the stream-proxy port) and wait for teardown to
# settle. Tolerant of a clean host (no matches) — never fatal.
castor_kill_stale() {
  pkill -9 -f 'vllm serve' 2>/dev/null || true
  pkill -9 -f EngineCore 2>/dev/null || true
  pkill -9 -f 'castor.* proxy' 2>/dev/null || true
  sleep 3
}

# Resolve the serving directory and the repo root, then change into the
# serving dir. The serving dir defaults to `$HOME/qwen-serving` (env-driven,
# overridable via $QWEN_SERVING_DIR); the repo root is derived from this
# script's own location (lib.sh lives in scripts/wsl/, so its grandparent is
# the repo root) so the checkout is portable with no hardcoded drive letters.
castor_resolve_dirs() {
  local script_path
  script_path="$(readlink -f "${BASH_SOURCE[0]}")"
  ECOSYSTEM_ROOT="$(cd "$(dirname "$script_path")/../.." && pwd)"
  QWEN_SERVING_DIR="${QWEN_SERVING_DIR:-$HOME/qwen-serving}"
  cd "$QWEN_SERVING_DIR" || return 1
}