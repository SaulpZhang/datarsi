#!/usr/bin/env bash
set -euo pipefail
opts=()
adapter="${ADAPTER_PATH:-/checkpoints/latest}"
if [[ -e "$adapter" || -L "$adapter" ]]; then
    test -r "$adapter"/adapter_model.safetensors
    test -r "$adapter"/adapter_config.json
    opts+=(--enable-lora --max-lora-rank 64 --lora-modules student="$adapter")
fi
exec vllm serve "$MODEL_PATH" --served-model-name base --host 127.0.0.1 --port 8000 \
  --language-model-only --dtype bfloat16 --max-model-len 4096 --max-num-seqs 1 \
  --enforce-eager --gpu-memory-utilization 0.68 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder "${opts[@]}"
