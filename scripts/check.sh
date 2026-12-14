#!/usr/bin/env bash
set -euo pipefail
node --input-type=module -e 'import {createAgentSession} from "@earendil-works/pi-coding-agent"; if(typeof createAgentSession !== "function") throw Error("Pi SDK"); console.log("Pi OK", process.version)'
python3 -c 'import vllm; print("vLLM", vllm.__version__)'
/opt/train/bin/python scripts/check_runtime.py
python3 -m unittest discover -s benchmarks/bird -v
tsc --noEmit --strict --target es2023 --module nodenext --allowImportingTsExtensions --skipLibCheck agent/*.mts
node --test --test-timeout=45000 agent/test.mts
