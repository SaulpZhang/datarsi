"""Offline compatibility test. No dataset, training run or persistent checkpoint."""
import os
import sys
import tempfile

import accelerate
import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3_5ForCausalLM, Trainer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

print("torch", torch.__version__, "peft", peft.__version__,
      "accelerate", accelerate.__version__, "transformers", transformers.__version__, flush=True)
device = "cpu"
if "--gpu" in sys.argv:
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    print("cuda:0", torch.cuda.get_device_name(0))
    device = "cuda"
    cfg = transformers.AutoConfig.from_pretrained(os.environ["MODEL_PATH"])
    assert cfg.model_type == "qwen3_5"

torch.manual_seed(1)
cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                        num_hidden_layers=1, layer_types=["full_attention"],
                        partial_rotary_factor=0.5, max_position_embeddings=128)
base = Qwen3_5ForCausalLM(cfg).to(device, dtype=torch.bfloat16)
lora = LoraConfig(target_modules=["q_proj", "v_proj"], r=4, lora_alpha=8, task_type="CAUSAL_LM")
model = get_peft_model(base, lora)
tokens = torch.tensor([[1, 2, 3, 4, 5]], device=device)
loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
loss.backward()
assert torch.isfinite(loss)
assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
with tempfile.TemporaryDirectory() as d:
    model.save_pretrained(d, save_embedding_layers=False)
    loaded = PeftModel.from_pretrained(model.unload(), d, is_trainable=True)
    assert any(p.requires_grad for p in loaded.parameters())
print(f"{device}: tiny random Qwen3.5 BF16 LoRA backward and adapter reload OK")
