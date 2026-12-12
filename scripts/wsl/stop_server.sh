#!/bin/bash
pkill -9 -f 'vllm serve' 2>/dev/null && echo "stopped vllm serve" || echo "no vllm serve running"
pkill -9 -f EngineCore 2>/dev/null && echo "stopped EngineCore" || echo "no EngineCore running"
# Legacy cleanup: the `castor proxy` subcommand no longer exists, but a stale
# process from an old build may still hold the stream-proxy port.
pkill -9 -f 'castor.* proxy' 2>/dev/null && echo "stopped legacy castor proxy" || echo "no castor proxy running"