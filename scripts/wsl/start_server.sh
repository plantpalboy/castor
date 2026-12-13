# One parameterized WSL serving launcher — replaces the per-profile matrix
# (start_fast/turbo/huge/swarm/uncensored*.sh) and the lib.sh it sourced.
#
# Every knob is an environment variable with a sane default, so any old
# launcher profile is reproducible by exporting vars before calling this:
#
#   SERVE_MODEL    model dir            (default: $HOME/qwen-serving/model)
#   SERVE_CTX      preset: fast|huge   (default: fast)
#   SPEC           speculative decoding: dflash2|none (default: dflash2)
#   DFLASH_TOKENS  draft tokens         (default: 15)
#   MAX_SEQS       concurrent streams   (default: 2)
#   REASONING_EFFORT chat-template kwarg (default: xhigh; "none" disables)
#   PREFIX_CACHE   1/0                  (default: 1)
#   VISION         1/0                  (default: 0)
#   KV_MEM         KV cache bytes (only when CTX=huge default)
#   EXTRA_ARGS     appended verbatim to the upstream entrypoint
#
# Examples:
#   bash scripts/wsl/start_server.sh                       # fast profile
#   SERVE_CTX=huge MAX_SEQS=4 KV_MEM=5261334938 \
#     bash scripts/wsl/start_server.sh                    # 245k long-context
#   SERVE_MODEL=$HOME/qwen-uncensored/model REASONING_EFFORT=none \
#     bash scripts/wsl/start_server.sh                    # uncensored, no reasoning
set -e

# --- Kill stale servers and settle GPU/port teardown (tolerant, never fatal).
pkill -9 -f 'vllm serve' 2>/dev/null || true
pkill -9 -f EngineCore 2>/dev/null || true
sleep 3

# --- Resolve the serving directory and enter it so the upstream entrypoint
# (`single-user/start_qwen.sh`, expected to exist inside it) resolves relative
# to it.
SERVING_DIR="${SERVING_DIR:-$HOME/qwen-serving}"
if [ ! -f "$SERVING_DIR/single-user/start_qwen.sh" ]; then
  echo "serving entrypoint not found: $SERVING_DIR/single-user/start_qwen.sh" >&2
  echo "set SERVING_DIR to the directory containing single-user/start_qwen.sh" >&2
  exit 1
fi
cd "$SERVING_DIR"

# --- Profile defaults (CTX preset selects the tuning block).
MODEL="${SERVE_MODEL:-${MODEL:-$SERVING_DIR/model}}"
CTX="${SERVE_CTX:-fast}"
SPEC="${SPEC:-dflash2}"
DFLASH_TOKENS="${DFLASH_TOKENS:-15}"
PREFIX_CACHE="${PREFIX_CACHE:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
VLLM_WSL2_ENABLE_PIN_MEMORY="${VLLM_WSL2_ENABLE_PIN_MEMORY:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"

export MODEL SPEC DFLASH_TOKENS PREFIX_CACHE
export PYTORCH_CUDA_ALLOC_CONF VLLM_WSL2_ENABLE_PIN_MEMORY

case "$CTX" in
  fast)
    MAX_SEQS="${MAX_SEQS:-1}"
    MAX_LEN="${MAX_LEN:-57344}"
    VISION="${VISION:-0}"
    ;;
  huge)
    # 245k long-context preset: 4 streams, CPU-offloaded vision tower,
    # pinned KV budget for 24 GB VRAM cards.
    SPEC="${SPEC:-dflash2}"
    VLLM_DFLASH2_LOOKUP_ADAPTIVE="${VLLM_DFLASH2_LOOKUP_ADAPTIVE:-0}"
    EMBED_UVA="${EMBED_UVA:-1}"
    MAX_SEQS="${MAX_SEQS:-4}"
    MAX_LEN="${MAX_LEN:-245760}"
    KV_MEM="${KV_MEM:-5261334938}"
    VISION="${VISION:-1}"
    REQ_METRICS="${REQ_METRICS:-1}"
    ;;
  *)
    echo "unknown SERVE_CTX='$CTX' (expected fast|huge)" >&2
    exit 1
    ;;
esac

export MAX_SEQS MAX_LEN VISION
[ -n "${KV_MEM:-}" ] && export KV_MEM
[ -n "${VLLM_DFLASH2_LOOKUP_ADAPTIVE:-}" ] && export VLLM_DFLASH2_LOOKUP_ADAPTIVE
[ -n "${EMBED_UVA:-}" ] && export EMBED_UVA
[ -n "${REQ_METRICS:-}" ] && export REQ_METRICS

if [ -z "${EXTRA_ARGS:-}" ] && [ "$REASONING_EFFORT" != "off" ]; then
  export EXTRA_ARGS="--default-chat-template-kwargs {\"reasoning_effort\":\"$REASONING_EFFORT\"}"
fi

exec bash single-user/start_qwen.sh