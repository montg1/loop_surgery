"""Retrofit recurrence into a pretrained decoder: loop layers [start, end) n_passes times.

    e   = input of layer `start` (prelude output)
    h   = span(e)                                   pass 1 = the original model
    for k in 2..n_passes:
        x = (h + e) / 2                             input injection (Yang et al. 2023 adds e each loop;
                                                    the mean keeps the residual scale the span was trained on)
        h = h + gate[k-2] * (span_k(x) - x)         gated residual update of the extra pass

gate starts at 0 -> h is bit-identical to the base model. Base weights are shared across passes (+LoRA when
PEFT is applied); the gate (n_passes-1, hidden) is the only new parameter. Extra passes use their own cache
slots (layer_idx >= num_hidden_layers) so conv/recurrent states and KV of different passes never mix.

Works through forward hooks, so the module tree / state_dict / PEFT adapter names are unchanged. Needs a
transformers version whose GradientCheckpointingLayer checkpoints `forward` (hooks outside the checkpoint),
e.g. 5.24. Run `python loopify.py` for the CPU self-check.
"""
import json
import torch
from torch import nn
from transformers.cache_utils import DYNAMIC_LAYER_TYPE_MAPPING, get_layer_types_and_kwargs


def _mixer(layer):  # the sub-module that owns layer_idx (cache slot)
    return layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn


class Loop(nn.Module):
    def __init__(self, text_model, start, end, n_passes, gate_init=0.0):
        super().__init__()
        self.gate = nn.Parameter(torch.full((max(n_passes - 1, 1), text_model.config.hidden_size), float(gate_init)))
        self._attach(text_model, start, end, n_passes)

    def _attach(self, text_model, start, end, n_passes):
        cfg = text_model.config
        assert 0 < start < end < cfg.num_hidden_layers, (start, end)
        self.start, self.end, self.n_passes, self.max_passes = start, end, n_passes, n_passes
        self.n_layers = cfg.num_hidden_layers
        self.cfg = cfg
        self.layers = list(text_model.layers[start:end])  # plain list: not registered twice
        self._busy, self._e, self._kw = False, None, {}
        self._hooks = []
        for j, layer in enumerate(self.layers):
            self._hooks.append(layer.register_forward_pre_hook(self._pre(j), with_kwargs=True))
        self._hooks.append(self.layers[-1].register_forward_hook(self._post, with_kwargs=True))

    def slot(self, k, j):  # cache index of span layer j in extra pass k (k >= 1)
        return self.n_layers + (k - 1) * len(self.layers) + j

    def _pre(self, j):
        def hook(mod, args, kwargs):
            if self._busy or self.n_passes <= 1:
                return
            if j == 0:
                self._e = args[0] if args else kwargs["hidden_states"]
            self._kw[j] = kwargs
        return hook

    def _post(self, mod, args, kwargs, out):
        if self._busy or self.n_passes <= 1:
            return
        assert self.n_passes <= self.max_passes, "more passes than trained gates"
        h, e = out, self._e
        cache = kwargs.get("cache")
        if cache is not None:
            self._ensure_slots(cache)
        self._busy = True
        try:
            for k in range(1, self.n_passes):
                x = (h + e) * 0.5
                y = x
                for j in range(len(self.layers)):
                    y = self._layer(k, j, y, self._kw[j])
                h = h + self.gate[k - 1].to(h.dtype) * (y - x)
        finally:
            self._busy, self._e, self._kw = False, None, {}
        return h

    def _layer(self, k, j, y, kw):  # span layer j in extra pass k, on that pass's own cache slot
        m = _mixer(self.layers[j])
        old, m.layer_idx = m.layer_idx, self.slot(k, j)
        try:
            return self.layers[j](y, **kw)
        finally:
            m.layer_idx = old

    def _ensure_slots(self, cache):
        need = self.slot(self.max_passes - 1, len(self.layers) - 1) + 1
        if len(cache.layers) >= need:
            return
        assert len(cache.layers) == self.n_layers, "unexpected cache layout"
        types, kws = get_layer_types_and_kwargs(self.cfg)
        for k in range(1, self.max_passes):
            for j in range(len(self.layers)):
                i = self.start + j
                cache.layers.append(DYNAMIC_LAYER_TYPE_MAPPING[types[i]](**kws[i]))

    def save(self, path):
        torch.save(self.gate.detach().cpu(), f"{path}/loop_gate.pt")
        json.dump({"start": self.start, "end": self.end, "n_passes": self.max_passes}, open(f"{path}/loop.json", "w"))


# ---- "gated_workspace" bridge (Looped-Qwen4 / jasontitus/loopedqwen, MIT), ported without LoRA ----

def _rms_match(src, ref, eps=1e-6):  # src rescaled per token to the RMS of ref
    rms = lambda t: t.pow(2).mean(-1, keepdim=True).add(eps).sqrt()
    return src * (rms(ref) / rms(src))


class _Gate(nn.Module):  # tanh(base + per_pass[p] + per_rem[r]); p = extra-pass index, r = passes still to come
    def __init__(self, n, hidden):
        super().__init__()
        self.base = nn.Parameter(torch.zeros(hidden))
        self.per_pass = nn.Parameter(torch.zeros(n, hidden))
        self.per_rem = nn.Parameter(torch.zeros(n, hidden))

    def forward(self, p, r):
        return torch.tanh(self.base + self.per_pass[p] + self.per_rem[r])


def _low_rank(d_in, hidden, rank):  # B is not zero: zero gates still pass gradient from step 0
    a, b = nn.Linear(d_in, rank, bias=False), nn.Linear(rank, hidden, bias=False)
    nn.init.normal_(a.weight, std=d_in ** -0.5)
    nn.init.normal_(b.weight, std=rank ** -0.5)
    return nn.Sequential(a, b)


class Entry(nn.Module):
    """Input of an extra pass: anchor + g_state*(s_hat - anchor) + g_mix*rms_match(B A [s, anchor], anchor),
    s = previous pass's span exit, s_hat = norm(s) at the anchor's RMS."""
    def __init__(self, hidden, rank, n, eps):
        super().__init__()
        self.norm_s, self.norm_a = nn.RMSNorm(hidden, eps=eps), nn.RMSNorm(hidden, eps=eps)
        self.proj = _low_rank(2 * hidden, hidden, rank)
        self.g_state, self.g_mix = _Gate(n, hidden), _Gate(n, hidden)

    def forward(self, anchor, s, p, r):
        a, ns = anchor.float(), self.norm_s(s.float())
        ref = a.detach()
        delta = self.proj(torch.cat([ns, self.norm_a(a)], -1))
        out = a + self.g_state(p, r) * (_rms_match(ns, ref) - a) + self.g_mix(p, r) * _rms_match(delta, ref)
        return out.to(anchor.dtype)


class Mixer(nn.Module):
    """Before a span layer of an extra pass: x + kappa*x + gamma*rms_match(B A norm(s), x)."""
    def __init__(self, hidden, rank, n, eps):
        super().__init__()
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self.proj = _low_rank(hidden, hidden, rank)
        self.gamma, self.kappa = _Gate(n, hidden), _Gate(n, hidden)

    def forward(self, x, s, p, r):
        xf = x.float()
        msg = _rms_match(self.proj(self.norm(s.float())), xf.detach())
        return (xf + self.kappa(p, r) * xf + self.gamma(p, r) * msg).to(x.dtype)


class Bridge(Loop):
    """Recurrence with a learned re-entry instead of (h+e)/2 and a fixed gate:
        pass 1 = the base span on e (prelude output) -> s_1
        pass k = span(Entry(e, s_{k-1})), with Mixer(x, s_{k-1}) before each full-attention layer of the span
    The coda gets s_T. All gates start at 0, so every depth is bit-identical to the base model at init. Base weights
    stay frozen (no LoRA). twin=True is the control arm: the same modules inside the single base pass with s = e,
    i.e. the same trainable capacity without extra depth."""
    def __init__(self, text_model, start, end, max_passes, rank=64, twin=False):
        nn.Module.__init__(self)
        cfg = text_model.config
        n = max(max_passes - 1, 1)
        self.rank, self.twin = rank, twin
        self.mix_at = [j for j in range(end - start) if cfg.layer_types[start + j] == "full_attention"]
        self.entry = Entry(cfg.hidden_size, rank, n, cfg.rms_norm_eps)
        self.mixers = nn.ModuleDict({str(j): Mixer(cfg.hidden_size, rank, n, cfg.rms_norm_eps) for j in self.mix_at})
        self._attach(text_model, start, end, max_passes)

    def _pre(self, j):
        def hook(mod, args, kwargs):
            if self._busy:
                return
            x = args[0] if args else kwargs["hidden_states"]
            if j == 0:
                self._e = x
            self._kw[j] = kwargs
            if not self.twin or (j and j not in self.mix_at):
                return
            e = self._e
            if j == 0:
                x = self.entry(e, e, 0, 0)
            if j in self.mix_at:
                x = self.mixers[str(j)](x, e, 0, 0)
            return ((x,) + args[1:], kwargs) if args else (args, {**kwargs, "hidden_states": x})
        return hook

    def _post(self, mod, args, kwargs, out):
        if self._busy:
            return
        e, kw, self._e, self._kw = self._e, self._kw, None, {}
        T = self.n_passes
        if self.twin or T <= 1:
            return
        assert T <= self.max_passes, "more passes than the cache slots / gates were built for"
        if kwargs.get("cache") is not None:
            self._ensure_slots(kwargs["cache"])
        s = out
        self._busy = True
        try:
            for k in range(1, T):
                p, r = k - 1, T - 1 - k
                y = self.entry(e, s, p, r)
                for j in range(len(self.layers)):
                    if j in self.mix_at:
                        y = self.mixers[str(j)](y, s, p, r)
                    y = self._layer(k, j, y, kw[j])
                s = y
        finally:
            self._busy = False
        return s

    def gates(self, T=3):  # mean |effective gate| per extra pass at depth T (training log)
        out = {}
        for k in range(1, T):
            p, r = k - 1, T - 1 - k
            out[f"p{k + 1}"] = {"state": self.entry.g_state(p, r).abs().mean().item(),
                                "mix": self.entry.g_mix(p, r).abs().mean().item(),
                                "gamma": sum(m.gamma(p, r).abs().mean().item() for m in self.mixers.values()) / len(self.mixers),
                                "kappa": sum(m.kappa(p, r).abs().mean().item() for m in self.mixers.values()) / len(self.mixers)}
        return out

    def save(self, path):
        torch.save({k: v.cpu() for k, v in self.state_dict().items()}, f"{path}/bridge.pt")
        json.dump({"start": self.start, "end": self.end, "max_passes": self.max_passes, "rank": self.rank,
                   "twin": self.twin}, open(f"{path}/bridge.json", "w"))


def text_model(model):
    """The decoder stack (has .layers and .config.layer_types), through PEFT / CausalLM wrappers."""
    for m in model.modules():
        if isinstance(getattr(m, "layers", None), nn.ModuleList) and hasattr(getattr(m, "config", None), "layer_types"):
            return m
    raise ValueError("no decoder stack found")


def loopify(model, start, end, n_passes, gate_init=0.0):
    """Wrap layers [start, end) of `model` to run n_passes times. Returns the Loop (holds the gate).
    Set loop.n_passes = 1..max at inference to compare depths on the same weights."""
    tm = text_model(model)
    loop = Loop(tm, start, end, n_passes, gate_init).to(next(tm.parameters()).device)
    tm.loop = loop  # registered so .to()/.parameters() see the gate
    return loop


def load_loop(model, path):
    c = json.load(open(f"{path}/loop.json"))
    loop = loopify(model, c["start"], c["end"], c["n_passes"])
    loop.gate.data.copy_(torch.load(f"{path}/loop_gate.pt"))
    return loop


def bridgify(model, start, end, max_passes, rank=64, twin=False):
    """Attach a Bridge (fp32, zero gates) to layers [start, end). Set bridge.n_passes = 1..max_passes per call."""
    tm = text_model(model)
    tm.loop = Bridge(tm, start, end, max_passes, rank, twin).to(next(tm.parameters()).device)
    return tm.loop


def load_bridge(model, path):
    c = json.load(open(f"{path}/bridge.json"))
    b = bridgify(model, c["start"], c["end"], c["max_passes"], c["rank"], c["twin"])
    b.load_state_dict(torch.load(f"{path}/bridge.pt"))
    return b


@torch.no_grad()
def greedy(model, ids, n_new, eos=None):
    """Cached greedy decode (batch 1). Returns (new token ids, per-step logits [n, V])."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    out, logits = [], []
    x = ids
    for _ in range(n_new):
        lg = model(input_ids=x, cache=cache, use_cache=True).logits[:, -1].float()
        t = lg.argmax(-1, keepdim=True)
        out.append(t.item()); logits.append(lg[0])
        if eos is not None and t.item() == eos:
            break
        x = t
    return out, torch.stack(logits)


@torch.no_grad()
def check_cache(model, ids, n_new=8, atol=1e-3):
    """Assert cached decoding == full recomputation (same tokens, logits within atol). Returns max |diff|."""
    toks, step_logits = greedy(model, ids, n_new)
    full = model(input_ids=torch.cat([ids, torch.tensor([toks], device=ids.device)], 1)).logits[0].float()
    ref = full[ids.shape[1] - 1: ids.shape[1] - 1 + len(toks)]
    diff = (ref - step_logits).abs().max().item()
    assert torch.equal(ref.argmax(-1), step_logits.argmax(-1)), "cached decode picked different tokens"
    assert diff < atol, f"cached vs full logits differ by {diff}"
    return diff


def _selftest():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(0)
    L, F = "linear_attention", "full_attention"
    cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                            layer_types=[L, L, L, F] * 2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                            linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=16,
                            linear_value_head_dim=16, eos_token_id=1, pad_token_id=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # with fla installed the delta-rule kernels are GPU-only
    tol = 1e-3 if dev == "cuda" else 1e-4  # chunked (prefill) vs recurrent (decode) kernels round differently
    model = Qwen3_5ForCausalLM(cfg).float().eval().to(dev)
    ids = torch.randint(2, 128, (1, 11), device=dev)
    base = model(input_ids=ids).logits

    loop = loopify(model, 2, 6, n_passes=3, gate_init=0.0)  # span holds 3 linear + 1 full layer
    assert torch.equal(model(input_ids=ids).logits, base), "gate=0 must be bit-identical to base"
    check_cache(model, ids)  # gate 0: extra passes still run and write their own slots

    loop.gate.data.normal_(0, 0.5)
    looped = model(input_ids=ids).logits
    assert (looped - base).abs().max() > 1e-3, "open gate should change the output"
    for n in (1, 2, 3):
        loop.n_passes = n
        d = check_cache(model, ids, atol=tol)
        print(f"n_passes={n}: cached vs full max|diff| = {d:.2e}")
    loop.n_passes = 1
    assert torch.equal(model(input_ids=ids).logits, base), "n_passes=1 must be the base model"

    # training path: gradient checkpointing on, gate gets gradient at 0 init
    loop.n_passes = 3
    loop.gate.data.zero_()
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model(input_ids=ids, labels=ids).loss.backward()
    assert loop.gate.grad is not None and loop.gate.grad.abs().sum() > 0, "gate must get gradient at 0"
    print("gate grad norm at init:", loop.gate.grad.norm().item())

    # bridge, both arms, on a fresh frozen model
    import tempfile
    for twin in (False, True):
        torch.manual_seed(0)
        model = Qwen3_5ForCausalLM(cfg).float().eval().to(dev).requires_grad_(False)
        base = model(input_ids=ids).logits
        b = bridgify(model, 2, 6, max_passes=4, rank=8, twin=twin)
        assert b.mix_at == [1], b.mix_at  # mixer before the span's full-attention layer (layer 3)
        depths = (1,) if twin else (1, 2, 3, 4)
        for n in depths:
            b.n_passes = n
            assert torch.equal(model(input_ids=ids).logits, base), f"zero gates must be bit-identical (twin={twin}, T={n})"
        b.n_passes = depths[-1]
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model(input_ids=ids, labels=ids).loss.backward()
        for name in ("entry.g_state.base", "entry.g_mix.base", "mixers.1.gamma.base", "mixers.1.kappa.base"):
            g = b.get_parameter(name).grad
            assert g is not None and g.abs().sum() > 0, f"{name} must get gradient at init (twin={twin})"
        model.eval()
        model.gradient_checkpointing_disable()
        with torch.no_grad():
            for name, q in b.named_parameters():
                if name.rsplit(".", 1)[-1] in ("base", "per_pass", "per_rem"):
                    q.normal_(0, 0.5)
        assert (model(input_ids=ids).logits - base).abs().max() > 1e-3, "open gates should change the output"
        for n in depths:
            b.n_passes = n
            d = check_cache(model, ids, atol=tol)
            print(f"bridge twin={twin} T={n}: cached vs full max|diff| = {d:.2e}")
        if not twin:
            b.n_passes = 1
            assert torch.equal(model(input_ids=ids).logits, base), "bridge at T=1 must be the base model"
        with tempfile.TemporaryDirectory() as tmp:  # save / load round trip
            b.save(tmp)
            torch.manual_seed(0)
            m2 = Qwen3_5ForCausalLM(cfg).float().eval().to(dev)
            b2 = load_bridge(m2, tmp)
            b.n_passes = b2.n_passes = depths[-1]
            assert torch.equal(m2(input_ids=ids).logits, model(input_ids=ids).logits), "save/load round trip"
    print("bridge params (hidden 64, rank 8):", sum(q.numel() for q in b.parameters()))
    print("loopify selftest ok")


if __name__ == "__main__":
    _selftest()
