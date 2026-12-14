#!/usr/bin/env bash
set -euo pipefail
opts=()
if [[ -e /checkpoints/latest || -L /checkpoints/latest ]]; then
    test -r /checkpoints/latest/adapter_model.safetensors
    test -r /checkpoints/latest/adapter_config.json
    opts+=(--enable-lora --max-lora-rank 64 --lora-modules student=/checkpoints/latest)
fi
exec vllm serve "$MODEL_PATH" --served-model-name base --host 127.0.0.1 --port 8000 \
  --language-model-only --dtype bfloat16 --max-model-len 4096 --max-num-seqs 1 \
  --enforce-eager --gpu-memory-utilization 0.68 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder "${opts[@]}"
