#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
checksums="$PWD/benchmarks/bird/SHA256SUMS"
mkdir -p data/bird
cd data/bird
for split in "${@:-dev}"; do
  case "$split" in train|dev) ;; *) echo "Expected train or dev" >&2; exit 2;; esac
  if [[ -d "$split" ]]; then continue; fi
  file="$split.zip"
  url="https://bird-bench.oss-cn-beijing.aliyuncs.com/$file"
  expected=$(awk -v name="$file" '$2 == name {print $1}' "$checksums")
  [[ "$expected" =~ ^[0-9a-f]{64}$ ]]
  if [[ -f "$file" ]]; then
    echo "$expected  $file" | sha256sum -c -
  else
    curl -fsSL --retry 4 --connect-timeout 20 --limit-rate 24M -C - "$url" -o "$file.part"
    echo "$expected  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
  fi
done
