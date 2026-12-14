"""Validate the actual student weights on CPU, without decoding or updating them."""
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

path = os.environ["MODEL_PATH"]
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
messages = [{"role": "user", "content": "OK"}]
ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False, return_dict=False)
base, report = Qwen3_5ForCausalLM.from_pretrained(
    path, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True)
if report["missing_keys"] or report["mismatched_keys"]:
    raise RuntimeError("Missing or mismatched language weights")
config = LoraConfig(target_modules=["q_proj", "v_proj"], r=4, lora_alpha=8,
                    task_type="CAUSAL_LM")
student = get_peft_model(base, config).eval()
print("LoRA trainable / total parameters", student.get_nb_trainable_parameters(), flush=True)
inputs = torch.tensor([ids[-4:]])
with torch.no_grad():
    logits = student(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
    assert torch.isfinite(logits).all()
print("Qwen3.5-9B language weights + LoRA, finite BF16 CPU forward", tuple(logits.shape))

if "--temporary-lora" in sys.argv:
    from pathlib import Path
    dest = Path(os.environ["ADAPTER_PATH"]).resolve()
    if dest.parent != Path("/tmp") or not dest.name.startswith("qa-adapter.") or any(dest.iterdir()):
        raise ValueError("expected a fresh temporary adapter directory")
    student.save_pretrained(dest, save_embedding_layers=False)
