"""Near-duplicate check: for each benchmark eval item, max word-5-gram containment of its question / CVE text
against train rows of the same family (instruction boilerplate stripped).
  python overlap.py   -> prints a summary, writes data/bench_overlap.json (scores in bench.jsonl order)
eval.py report uses it for the "clean" columns (items with overlap < 0.5)."""
import json, re, sys
from collections import defaultdict

data = sys.argv[1] if len(sys.argv) > 1 else "data"
ev = [json.loads(l) for l in open(f"{data}/bench.jsonl", encoding="utf-8")]
tr = [json.loads(l) for l in open(f"{data}/train.jsonl", encoding="utf-8")]
fam = lambda s: s.split("-")[0] + ("-CWE" if "CWE" in s else "-MCQ" if "MCQ" in s else "")


def core(p):  # drop the shared instruction boilerplate, keep question/description + options
    p = p.split("\n\nChoose the correct answer")[0]  # CyberMetric
    p = p.split("**Question:**")[-1].split("**Important:**")[0]  # CTI-MCQ
    p = p.split("CVE Description:")[-1]  # CTI-RCM
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", p.lower()))


def sh(p, n=5):
    w = core(p).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


idx, trsh = defaultdict(lambda: defaultdict(list)), {}
for j, r in enumerate(tr):
    if r["set"].startswith(("CyberMetric", "CTIBench")):
        trsh[j] = sh(r["prompt"])
        for g in trsh[j]:
            idx[fam(r["set"])][g].append(j)

out = defaultdict(list)
for e in ev:
    s, f = sh(e["prompt"]), fam(e["set"])
    cnt = defaultdict(int)
    for g in s:
        for j in idx[f].get(g, ()):
            cnt[j] += 1
    best = max((c / len(s), j) for j, c in cnt.items()) if cnt else (0.0, None)
    out[e["set"]].append((best[0], e, tr[best[1]] if best[1] is not None else None))

for name, rows in out.items():
    v = sorted(x[0] for x in rows)
    print(name, "n", len(v), "| containment >=0.9:", sum(x >= 0.9 for x in v), ">=0.7:", sum(x >= 0.7 for x in v),
          ">=0.5:", sum(x >= 0.5 for x in v), "| median", round(v[len(v) // 2], 2))
    for c, e, t in sorted(rows, key=lambda x: -x[0])[:2]:
        print(f"  {c:.2f} EVAL: {core(e['prompt'])[:150]}\n       TRAIN: {core(t['prompt'])[:150] if t else ''}"
              f"\n       answers eval={e['answer']} train={t['answer'] if t else ''}")
score = {id(e): c for rows in out.values() for c, e, _ in rows}
json.dump([round(score[id(e)], 3) for e in ev], open(f"{data}/bench_overlap.json", "w"))
