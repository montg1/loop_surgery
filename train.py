"""LoRA SFT with an optional retrofitted loop. Base frozen; trainable = LoRA (all decoder linears) + loop gate.

  control (unlooped twin):  python train.py --K 1 --out runs/a_noloop
  looped:                   python train.py --K 2 --out runs/b_loop2      (--span 8 16 --gate_init 0.0)

Every run with the same --seed/--steps/--data sees the same rows in the same order, so the K=1 run is the twin.
Loss is on the response tokens only (lm_head is applied to those positions only: 248k vocab).

Bridge (Looped-Qwen4 style re-entry, no LoRA, base frozen; trains T in {2, K}, P(T=2) = --t2_prob):
  python train.py --bridge --K 3 --data data/gsm8k_train.jsonl --eval_data data/gsm8k_dev200.jsonl --out runs/br3
  python train.py --bridge --twin ...same...  --out runs/br_twin    (same modules inside the single pass: no extra depth)
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from loopify import bridgify, loopify, text_model
from tasks import RESP

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
p.add_argument("--data", default="data/train.jsonl")
p.add_argument("--eval_data", default="data/eval140.jsonl")
p.add_argument("--out", required=True)
p.add_argument("--K", type=int, default=1, help="passes over the span; 1 = no loop (control)")
p.add_argument("--span", type=int, nargs=2, default=[8, 16], help="loop layers [start, end)")
p.add_argument("--gate_init", type=float, default=0.0)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--gate_lr", type=float, default=1e-3)
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--steps", type=int, default=0, help="0 = one epoch")
p.add_argument("--eval_every", type=int, default=200)
p.add_argument("--max_rows", type=int, default=0, help="smoke test")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--bridge", action="store_true", help="gated_workspace bridge instead of LoRA + fixed re-entry")
p.add_argument("--twin", action="store_true", help="bridge control arm: same modules, single pass")
p.add_argument("--bridge_rank", type=int, default=64)
p.add_argument("--max_passes", type=int, default=4, help="bridge cache slots / gates (eval depth limit)")
p.add_argument("--t2_prob", type=float, default=0.35)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(a.model)
EOS = tok.eos_token_id


def encode(r):
    x = tok(r["prompt"] + ("" if r.get("cat") == "math" else RESP), add_special_tokens=False).input_ids
    y = tok(r["answer"], add_special_tokens=False).input_ids + [EOS]
    return x + y, [-100] * len(x) + y


def load(path, n=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    enc = [encode(r) for r in (rows[:n] if n else rows)]
    kept = [e for e in enc if len(e[0]) <= a.max_len]
    print(f"{path}: {len(kept)} rows (dropped {len(enc) - len(kept)} > {a.max_len} tokens)", flush=True)
    return kept


def batch(items):
    L = max(len(i) for i, _ in items)
    ids = torch.full((len(items), L), EOS)
    lab = torch.full((len(items), L), -100)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for k, (i, l) in enumerate(items):  # right padding: causal layers never see the pads
        ids[k, :len(i)], lab[k, :len(l)], att[k, :len(i)] = torch.tensor(i), torch.tensor(l), 1
    return ids.to(dev), lab.to(dev), att.to(dev)


train, evals = load(a.data, a.max_rows), load(a.eval_data)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev)
model.config.use_cache = False

# --- 1) identity check: base twice (kernel nondeterminism floor), then loopified + LoRA with gate at init
probe = batch(evals[:2])
with torch.no_grad():
    ref1 = model(input_ids=probe[0], attention_mask=probe[2]).logits.float()
    ref2 = model(input_ids=probe[0], attention_mask=probe[2]).logits.float()
floor = (ref1 - ref2).abs().max().item()
loop = bridge = None
if a.bridge:
    model.requires_grad_(False)
    bridge = bridgify(model, *a.span, max_passes=a.max_passes, rank=a.bridge_rank, twin=a.twin)
    bridge.n_passes = a.K
elif a.K > 1:
    loop = loopify(model, *a.span, n_passes=a.K, gate_init=a.gate_init)
if not a.bridge:
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none", target_modules=(
        r".*\.layers\.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|"
        r"in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)"))
    model = get_peft_model(model, lcfg)
with torch.no_grad():
    got = model(input_ids=probe[0], attention_mask=probe[2]).logits.float()
diff = (got - ref1).abs().max().item()
print(f"identity check: |loop+LoRA(init) - base| = {diff:.3g} (base-vs-base floor {floor:.3g})", flush=True)
if a.gate_init == 0.0:
    assert diff <= floor, "model at init must equal the base model"

is_gate = lambda n: n.rsplit(".", 1)[-1] in ("base", "per_pass", "per_rem")
if bridge:  # low-rank projections + norms at --lr, the zero-init gates at --gate_lr (last group: the spike guard halves it)
    trainable_lora = []
    groups = [{"params": [q for n, q in bridge.named_parameters() if not is_gate(n)], "lr": a.lr, "weight_decay": 0.0},
              {"params": [q for n, q in bridge.named_parameters() if is_gate(n)], "lr": a.gate_lr, "weight_decay": 0.0}]
    print(f"bridge: mixers before span layers {[a.span[0] + j for j in bridge.mix_at]}, twin={a.twin}, "
          f"proj {sum(q.numel() for q in groups[0]['params']):,} + gates {sum(q.numel() for q in groups[1]['params']):,}", flush=True)
else:
    trainable_lora = [q for n, q in model.named_parameters() if q.requires_grad]
    groups = [{"params": trainable_lora, "lr": a.lr, "weight_decay": 0.0}]
if loop:
    loop.gate.requires_grad_(True)
    groups.append({"params": [loop.gate], "lr": a.gate_lr, "weight_decay": 0.0})
for g in groups:
    g["base_lr"] = g["lr"]
n_lora = sum(q.numel() for q in trainable_lora)
print(f"trainable: LoRA {n_lora:,} + gate {loop.gate.numel() if loop else 0:,}", flush=True)
opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()

tm, head = text_model(model), model.get_output_embeddings()


def loss_fn(ids, lab, att):
    h = tm(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    m = tgt != -100
    return F.cross_entropy(head(h[m]).float(), tgt[m])


@torch.no_grad()
def eval_loss(T=None):
    if T:
        bridge.n_passes = T
    model.eval()
    tot = n = 0
    for i in range(0, len(evals), a.micro_bs):
        ids, lab, att = batch(evals[i:i + a.micro_bs])
        k = (lab[:, 1:] != -100).sum().item()
        tot += loss_fn(ids, lab, att).item() * k; n += k
    model.train()
    return tot / n


order = list(range(len(train)))
random.Random(a.seed).shuffle(order)
per_step = a.micro_bs * a.grad_accum
steps = a.steps or len(order) // per_step
order = (order * math.ceil(steps * per_step / len(order)))[:steps * per_step]
warm = max(1, min(30, steps // 10))
log = open(f"{a.out}/train_log.jsonl", "w")
ema, t0, ntok = None, time.time(), 0
depth_rng = random.Random(a.seed + 1)
for step in range(steps):
    sched = min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * sched
    tot = 0.0
    for m in range(a.grad_accum):
        j = (step * a.grad_accum + m) * a.micro_bs
        ids, lab, att = batch([train[i] for i in order[j:j + a.micro_bs]])
        if bridge and not a.twin:
            bridge.n_passes = 2 if depth_rng.random() < a.t2_prob else a.K
        ntok += att.sum().item()
        loss = loss_fn(ids, lab, att) / a.grad_accum
        loss.backward()
        tot += loss.item()
    gn = torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 1.0).item()
    opt.step(); opt.zero_grad(set_to_none=True)
    # loss-spike guard: halve the gate LR when loss jumps > 2x its EMA *and* > EMA + 0.5 nats
    # (the margin ignores batch-mix noise: in the K=1 run, ordinary batches reached 2-3x EMA at ~0.3 loss)
    spike = ema is not None and step > 50 and tot > 2 * ema and tot > ema + 0.5
    if spike and (loop or bridge):
        groups[-1]["base_lr"] *= 0.5
    ema = tot if ema is None else 0.98 * ema + 0.02 * tot
    if step % 10 == 0 or spike or step == steps - 1:
        rec = {"step": step, "loss": round(tot, 4), "ema": round(ema, 4), "gnorm": round(gn, 3),
               "lr": opt.param_groups[0]["lr"], "tok_s": round(ntok / (time.time() - t0)),
               "min": round((time.time() - t0) / 60, 1)}
        if loop:
            rec["gate_abs_mean"] = [round(x, 4) for x in loop.gate.detach().abs().mean(1).tolist()]
            rec["gate_lr"] = groups[-1]["lr"]
        if bridge:
            with torch.no_grad():
                rec["gates"] = {k: {g: round(v, 4) for g, v in d.items()} for k, d in bridge.gates(max(a.K, 2)).items()}
            rec["gate_lr"] = groups[-1]["lr"]
        if spike:
            rec["SPIKE"] = "gate lr halved" if loop or bridge else "loss spike"
        if step % a.eval_every == 0 or step == steps - 1:
            rec["eval_loss"] = ({f"T{T}": round(eval_loss(T), 4) for T in range(1, a.K + 1)} if bridge and not a.twin
                                else round(eval_loss(), 4))
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()

if bridge:
    bridge.save(a.out)
else:
    model.save_pretrained(a.out)
if loop:
    loop.save(a.out)
json.dump(vars(a) | {"steps_run": steps, "lora_params": n_lora, "minutes": round((time.time() - t0) / 60, 1)},
          open(f"{a.out}/run.json", "w"), indent=1)
print("saved", a.out, flush=True)
