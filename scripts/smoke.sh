#!/usr/bin/env bash
# A single short, synthetic Chat Completions request. No BIRD tasks or weight updates.
set -euo pipefail
# Use only a fresh, container-local adapter for this optional compatibility check.
if [[ "${1:-}" == --temporary-lora ]]; then
    export ADAPTER_PATH
    ADAPTER_PATH=$(mktemp -d /tmp/qa-adapter.XXXXXXXX)
    /opt/train/bin/python scripts/check_model.py --temporary-lora
fi
bash scripts/serve.sh &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
python3 - "$server" <<'PY'
import json
import os
import sys
import time
import urllib.request

url = "http://127.0.0.1:8000"
for i in range(300):
    os.kill(int(sys.argv[1]), 0)
    try:
        with urllib.request.urlopen(url + "/health", timeout=2):
            break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError("vLLM did not become ready")
model = "student" if os.path.exists(os.environ.get("ADAPTER_PATH", "/checkpoints/latest")) else "base"
payload = {"model": model, "messages": [{"role":"user", "content":"Reply with OK."}],
           "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type":"application/json"})
with urllib.request.urlopen(request, timeout=120) as response:
    result = json.load(response)
message = result["choices"][0]["message"]
assert message["role"] == "assistant" and message["content"].strip()
print("Chat Completions", model, repr(message["content"]))
PY
