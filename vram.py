"""Peak training VRAM: unlooped twin vs loop (layers 8-15) on Qwen3.5-0.8B-Base, same recipe as train.py
(LoRA r16, base frozen, bf16, loss on the last tokens only).  python3 vram.py K {ckpt|nockpt} B T"""
import sys, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from loopify import loopify, text_model

K, ckpt, B, T = int(sys.argv[1]), sys.argv[2] == "ckpt", int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B-Base", dtype=torch.bfloat16).cuda()
model.config.use_cache = False
span = sum(p.numel() for p in text_model(model).layers[8:16].parameters())
total = sum(p.numel() for p in model.parameters())
if K > 1:
    loopify(model, 8, 16, n_passes=K, gate_init=0.5)  # gate open, so the extra passes really run
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=(
    r".*\.layers\.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|"
    r"in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)")))
if ckpt:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
x = torch.randint(1000, 100000, (B, T), device="cuda")
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
static = torch.cuda.memory_allocated()
h = text_model(model)(input_ids=x).last_hidden_state[:, -2:]
F.cross_entropy(model.get_output_embeddings()(h).float().flatten(0, 1), x[:, -2:].flatten()).backward()
torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated()
print(f"RESULT K={K} ckpt={ckpt} B={B} T={T} weights={static / 2**30:.2f}GiB peak={peak / 2**30:.2f}GiB "
      f"activations={(peak - static) / 2**30:.2f}GiB | params total {total / 1e6:.0f}M, layers 8-15 {span / 1e6:.0f}M")
