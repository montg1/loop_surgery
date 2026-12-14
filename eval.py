"""Eval harness: accuracy + ms/token, at several loop depths on the same weights. Own inference path (cached
greedy decode, batch 1); vLLM / llama.cpp cannot run the modified loop.

  python eval.py --tag b_loop2 --adapter runs/b_loop2 --passes 1 2       -> results/b_loop2/n{1,2}.{jsonl,json}
  python eval.py --tag base                                               (no adapter = base model)
  python eval.py --tag base_g1 --loop 3 --gate 1 --passes 1 2 3          untrained base, layers 8-15 looped, fixed gate
  python eval.py --check --adapter runs/b_loop2 --passes 1 2              fp32: assert cached == full recompute
  python eval.py report                                                   -> results/README_table.md (+ McNemar)

Synthetic sets: exact match + partial credit (tasks.score). GSM8K: 4-shot CoT, number after '####'. MCQ benches: option log-likelihood after the
response prefix (base-model style, no format failures). CVE->CWE: greedy generation, last CWE-\\d+.
"""
import argparse, glob, json, math, os, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from loopify import check_cache, load_bridge, load_loop, loopify, text_model
from tasks import RESP, score

if len(sys.argv) > 1 and sys.argv[1] == "report":
    pass  # handled at the bottom
else:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--adapter", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--passes", type=int, nargs="+", default=[1])
    p.add_argument("--sets", nargs="+", default=["eval140", "eval_ext600", "bench"])
    p.add_argument("--limit", type=int, default=0, help="items per set (smoke test)")
    p.add_argument("--check", action="store_true")
    p.add_argument("--loop", type=int, default=0, help="no adapter: loop layers 8-15 of the untrained model, up to this many passes")
    p.add_argument("--gate", type=float, default=1.0, help="fixed gate value for --loop")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if a.check or dev == "cpu" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev)
    loop = None
    if a.adapter:
        if os.path.exists(f"{a.adapter}/bridge.json"):  # train.py --bridge: no LoRA
            loop = load_bridge(model, a.adapter)
        if os.path.exists(f"{a.adapter}/loop.json"):
            loop = load_loop(model, a.adapter)
        if os.path.exists(f"{a.adapter}/adapter_config.json"):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.adapter)
    elif a.loop:
        loop = loopify(model, 8, 16, n_passes=a.loop, gate_init=a.gate)
    model.eval()
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    EOS = tok.eos_token_id


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def gen(ids, max_new, stop_nl=True, force=False, stop=()):
    """Cached greedy decode. Returns (token ids, prefill seconds, decode seconds)."""
    cache = DynamicCache(config=model.config)
    x = torch.tensor([ids], device=dev)
    out, t0 = [], time.perf_counter()
    for i in range(max_new):
        t = model(input_ids=x, cache=cache, use_cache=True).logits[0, -1].argmax().item()
        if i == 0:
            sync(); t1 = time.perf_counter()
        out.append(t)
        if not force and (t == EOS or (stop_nl and "\n" in tok.decode([t])) or any(s in tok.decode(out[-6:]) for s in stop)):
            break
        x = torch.tensor([[t]], device=dev)
    sync()
    return out, t1 - t0, time.perf_counter() - t1


def part(n):  # rows are appended here as they finish; a rerun resumes after the last complete row
    return f"results/{a.tag}/n{n}.jsonl.part"


def run(n):
    done = [json.loads(l) for l in open(part(n), encoding="utf-8") if l.endswith("\n")] if os.path.exists(part(n)) else []
    with open(part(n), "w", encoding="utf-8") as f:  # drop a half-written last line
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in done)
    if done:
        print(f"n{n}: resuming after {len(done)} rows", flush=True)
    rows, prefix_ids, idx, fpart = list(done), {}, 0, open(part(n), "a", encoding="utf-8")
    for s in a.sets:
        items = [json.loads(l) for l in open(f"data/{s}.jsonl", encoding="utf-8")]
        if a.limit:
            items = [it for k, it in enumerate(items) if k % max(1, len(items) // a.limit) == 0][:a.limit]
        for it in items:
            idx += 1
            if idx <= len(done):
                continue
            ctx = enc(it["prompt"] + ("" if it["cat"] == "math" else RESP))  # math: few-shot "Question/Answer" text
            if it["cat"] == "mcq":  # option log-likelihood: one forward, compare the 4 letter tokens
                pre = it["prefix"]
                if pre not in prefix_ids:
                    base = enc(pre)
                    prefix_ids[pre] = [enc(pre + (" " if pre else "") + L)[len(base)] for L in "ABCD"]
                    assert all(enc(pre + (" " if pre else "") + L)[:len(base)] == base for L in "ABCD")
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([ctx + enc(pre)], device=dev)).logits[0, -1]
                lg4 = lg[prefix_ids[pre]].float()  # kept per row: letter-prior calibration offline
                pred = "ABCD"[lg4.argmax().item()]
                ok, part_, text = pred == it["answer"], float(pred == it["answer"]), pred
            elif it["cat"] == "math":  # greedy chain of thought until the blank line after '#### N'
                g, _, _ = gen(ctx, 256, stop_nl=False, stop=("\n\n", "Question:"))
                text = tok.decode(g, skip_special_tokens=True).strip()
                ok, part_ = score("math", text, it["answer"])
            elif it["cat"] == "cwe":
                g, _, _ = gen(ctx, 16)
                text = tok.decode(g, skip_special_tokens=True)
                m = re.findall(r"CWE-\d+", text, re.I)
                ok = bool(m) and m[-1].upper() == it["answer"]
                part_ = float(ok)
            else:
                g, _, _ = gen(ctx, 96)
                text = tok.decode(g, skip_special_tokens=True).strip()
                ok, part_ = score(it["cat"], text, it["answer"])
            rows.append({"set": it["set"], "cat": it["cat"], "d": it.get("d"), "answer": it["answer"],
                         "pred": text, "ok": bool(ok), "partial": part_, "src": s,
                         **({"logits": [round(v, 4) for v in lg4.tolist()]} if it["cat"] == "mcq" else {})})
            fpart.write(json.dumps(rows[-1], ensure_ascii=False) + "\n"); fpart.flush()
    fpart.close()
    # speed: 8 fixed prompts, 64 forced new tokens each
    sp = [json.loads(l) for l in open("data/eval140.jsonl", encoding="utf-8")][::18][:8]
    gen(enc(sp[0]["prompt"] + RESP), 8, force=True)  # warm-up
    pre_s = dec_s = 0.0
    for it in sp:
        _, ps, ds = gen(enc(it["prompt"] + RESP), 64, force=True)
        pre_s += ps; dec_s += ds
    summ = {"tag": a.tag, "passes": n, "ms_per_token": round(1000 * dec_s / (63 * len(sp)), 2),
            "prefill_ms": round(1000 * pre_s / len(sp), 1)}
    for s in sorted({r["src"] for r in rows}):
        for name in sorted({r["set"] for r in rows if r["src"] == s}):
            rr = [r for r in rows if r["src"] == s and r["set"] == name]
            key = s if name == "synthetic" else name
            summ[key] = {"n": len(rr), "acc": round(100 * sum(r["ok"] for r in rr) / len(rr), 1),
                         "partial": round(100 * sum(r["partial"] for r in rr) / len(rr), 1)}
            if name == "synthetic":
                summ[key]["by_cat"] = {c: round(100 * sum(r["ok"] for r in rr if r["cat"] == c) /
                                                max(1, sum(r["cat"] == c for r in rr)), 1) for c in sorted({r["cat"] for r in rr})}
                summ[key]["by_d"] = {d: round(100 * sum(r["ok"] for r in rr if r["d"] == d) /
                                              max(1, sum(r["d"] == d for r in rr)), 1) for d in sorted({r["d"] for r in rr})}
    return rows, summ


def mcnemar(x, y):  # exact two-sided test on paired booleans; returns (only_x, only_y, p)
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
    k = b + c
    if k == 0:
        return b, c, 1.0
    return b, c, min(1.0, 2 * sum(math.comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k)


def report(res="results"):
    S = {os.path.relpath(f, res)[:-5].replace(os.sep, "/"): json.load(open(f)) for f in sorted(glob.glob(f"{res}/*/n*.json"))}
    R = {k: [json.loads(l) for l in open(f"{res}/{k}.jsonl", encoding="utf-8")] for k in S}
    ov = json.load(open("data/bench_overlap.json")) if os.path.exists("data/bench_overlap.json") else []
    for rows in R.values():  # bench rows are in bench.jsonl order; clean = no near-duplicate in train (overlap.py)
        b = [r for r in rows if r["src"] == "bench"]
        if len(b) == len(ov):
            for r, o in zip(b, ov):
                r["clean"] = o < 0.5
    cols = [("eval140", "eval140"), ("eval140 d5", None), ("eval_ext600", "eval_ext600"),
            ("CyberMetric-500", "CyberMetric-500"), ("CTI-MCQ-250", "CTIBench-MCQ-250"),
            ("CVE2CWE-100", "CTIBench-CVE2CWE-100")]
    out = ["| model (loop passes) | " + " | ".join(c for c, _ in cols) + " | ms/token | prefill ms |",
           "|---" * (len(cols) + 3) + "|"]
    for k, s in S.items():
        cells = []
        for c, key in cols:
            if key is None:
                cells.append(str(s.get("eval140", {}).get("by_d", {}).get("5", "-")))
            else:
                v = s.get(key)
                clean = [r["ok"] for r in R[k] if r["set"] == key and r.get("clean")]
                cells.append("-" if not v else f"{v['acc']} ({v['partial']})" if key.startswith("eval") else
                             f"{v['acc']} ({100 * sum(clean) / len(clean):.1f})" if clean else str(v["acc"]))
        out.append(f"| {k} | " + " | ".join(cells) + f" | {s['ms_per_token']} | {s['prefill_ms']} |")
    out += ["", "Synthetic cells: exact-match % (partial-credit %). Benchmarks: accuracy % (accuracy on the clean subset:",
            f"items whose question has train 5-gram overlap < 0.5, see overlap.py; {sum(o < 0.5 for o in ov)}/{len(ov)} items).", "",
            "Paired exact McNemar vs the unlooped twin (only_loop / only_twin, p):", ""]
    twin = next((k for k in S if k.startswith("a_")), None)
    if twin:
        for k in S:
            if k == twin or k.startswith("base"):
                continue
            cells = []
            for c, key in cols:
                if key is None:
                    continue
                sel = lambda rows: [r["ok"] for r in rows if (r["src"] if key.startswith("eval") else r["set"]) == key]
                x, y = sel(R[k]), sel(R[twin])
                if x and len(x) == len(y):
                    b, cc, pv = mcnemar(x, y)
                    cells.append(f"{c}: {b}/{cc} p={pv:.3g}")
            out.append(f"- {k} vs {twin}: " + "; ".join(cells))
    open(f"{res}/README_table.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if len(sys.argv) > 1 and sys.argv[1] == "report":
    assert mcnemar([1, 1, 0, 1], [0, 1, 0, 1]) == (1, 0, 1.0) and mcnemar([1] * 10, [0] * 10)[2] < 0.01
    report()
elif a.check:
    ids = torch.tensor([enc(json.loads(open("data/eval140.jsonl", encoding="utf-8").readline())["prompt"] + RESP)], device=dev)
    for n in a.passes:
        if loop:
            loop.n_passes = n
        print(f"passes={n}: cached vs full recompute (fp32), max|dlogit| = {check_cache(model, ids, n_new=16, atol=5e-2):.2e}", flush=True)
    print("cache check ok")
else:
    os.makedirs(f"results/{a.tag}", exist_ok=True)
    for n in a.passes:
        if loop:
            loop.n_passes = n
        elif n > 1:
            continue
        t0 = time.time()
        rows, summ = run(n)
        summ["minutes"] = round((time.time() - t0) / 60, 1)
        if hasattr(loop, "gate"):
            summ["gate_abs_mean"] = [round(x, 4) for x in loop.gate.abs().mean(1).tolist()]
        elif loop:
            with torch.no_grad():
                summ["gates"] = loop.gates(max(n, 2))
        with open(f"results/{a.tag}/n{n}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        json.dump(summ, open(f"results/{a.tag}/n{n}.json", "w"), indent=1)
        os.remove(part(n))
        print(json.dumps(summ), flush=True)
