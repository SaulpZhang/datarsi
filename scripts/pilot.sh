#!/usr/bin/env bash
# Trusted runner. Pi receives only scoped tools, never a shell or the input file.
set -euo pipefail
input=$(mktemp)
cat > "$input"
start=$(date +%s)
vllm serve /model --served-model-name base --host 127.0.0.1 --port 8000 \
  --language-model-only --dtype bfloat16 --max-model-len 12288 --max-num-seqs 1 \
  --enforce-eager --gpu-memory-utilization 0.59 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder > /tmp/pilot-server.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" || true; unlink "$input"' EXIT
until curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; do
  if ! kill -0 "$server" 2>/dev/null || ((SECONDS>600)); then
    tail -50 /tmp/pilot-server.log
    exit 1
  fi
  sleep 1
done
echo "vLLM ready after $(( $(date +%s) - start )) seconds"
node agent/perfect.mts < "$input"
