#!/bin/bash
# Wait for the local vLLM serving engine to report healthy on :18020.
# Diagnostics tail the vLLM boot log when the serving directory keeps one;
# there is no fixed /tmp log — the launcher's stdout is the engine's log.
for i in $(seq 1 40); do
  PID=$(pgrep -f 'vllm serve' | head -1)
  if [ -n "$PID" ]; then
    RESP=$(curl -s -o /dev/null -w '%{http_code}' http://localhost:18020/v1/models)
    if [ "$RESP" = "200" ]; then
      echo "READY pid=$PID"
      exit 0
    fi
  fi
  sleep 10
done
echo "TIMEOUT waiting for server"
# Best-effort diagnostics: any vllm boot log the serving dir keeps, else the
# stale-process snapshot so the timeout is at least diagnosable.
tail -n 40 "${QWEN_SERVING_DIR:-$HOME/qwen-serving}"/vllm*.log 2>/dev/null || true
pgrep -af 'vllm serve' 2>/dev/null || echo "no vllm serve process running"
exit 1