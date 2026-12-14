FROM node@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS pi
WORKDIR /opt
COPY package.json package-lock.json ./
RUN npm ci --no-fund --no-audit --ignore-scripts && \
    node --input-type=module -e "import {createAgentSession} from '@earendil-works/pi-coding-agent'; if (typeof createAgentSession !== 'function') throw Error('missing Pi SDK')"

# vLLM v0.29.0-cu129. Keep vLLM's original interpreter and packages intact.
FROM vllm/vllm-openai@sha256:7ef5a35d1ef8ce2cf9d671dd91eec6e367c5849262e0362b4d3d4a26be0d87d2
COPY --from=pi /usr/local/bin/node /usr/local/bin/node
COPY --from=pi /opt/node_modules /opt/node_modules
WORKDIR /opt/datarsi
RUN node --input-type=module -e "import {createAgentSession} from '@earendil-works/pi-coding-agent'; if (typeof createAgentSession !== 'function') throw Error('missing Pi SDK')"
COPY train.txt /opt/locks/train.txt
RUN uv venv --python /usr/bin/python3 --system-site-packages /opt/train && \
    env -u UV_CONSTRAINT -u UV_OVERRIDE -u UV_BUILD_CONSTRAINT uv pip install --python /opt/train/bin/python --no-cache --no-deps --require-hashes -r /opt/locks/train.txt && \
    /opt/train/bin/python -c 'from transformers import Trainer, Qwen3_5ForCausalLM; from peft import LoraConfig, PeftModel; import accelerate'
ENV PATH="/opt/node_modules/.bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
CMD ["/bin/bash"]
