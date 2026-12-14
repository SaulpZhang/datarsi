#!/usr/bin/env bash
# Materialize only this pinned snapshot, never mount the entire HF cache.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=c202236235762e1c871ad0ccb60c8ee5ba337b9a
src="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}/models--Qwen--Qwen3.5-9B/snapshots/$revision"
dest=models/Qwen3.5-9B
[[ ! -d "$dest" ]] || exit 0
[[ -f "$src/config.json" ]] || { echo "Supply MODEL_ROOT with the flat Qwen3.5-9B files" >&2; exit 1; }
mkdir -p models
tmp=$(mktemp -d models/staging.XXXXXXXX)
for f in "$src"/*; do
  file=$(realpath -e "$f")
  [[ -f "$file" ]]
  # Treat hard-linked files as immutable. Cross-filesystem copies need ~19 GB.
  ln "$file" "$tmp/$(basename "$f")" 2>/dev/null || cp "$file" "$tmp/$(basename "$f")"
done
mv -T "$tmp" "$dest"
