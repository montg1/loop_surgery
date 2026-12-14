"""Verdict for the pointer-chasing probe, by the criteria fixed before the run (README "ทดลองเพิ่ม: pointer chasing").

  python hop_report.py [results_dir] [tag_prefix]      -> prints per-hop table + GO / NO-GO (needs seeds 0, 1, 2)

GO only if all hold on the deep bucket (hops 5-8, 800 items per model):
  1. loop@3 - twin >= +5 points, mean over seeds
  2. loop@3 > twin in every seed, paired exact McNemar p < 0.05 in every seed
  3. depth is used: loop@3 - loop@1 (same weights) >= +3 points mean, > 0 in every seed
"""
import json, math, os, sys

R = sys.argv[1] if len(sys.argv) > 1 else "results"
P = sys.argv[2] if len(sys.argv) > 2 else ""
BUCKETS = {"hops 1-4": range(1, 5), "hops 5-8": range(5, 9), "hops 9-12": range(9, 13)}


def mcnemar(x, y):  # same as eval.py: exact two-sided test on paired booleans -> (only_x, only_y, p)
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
    k = b + c
    return (b, c, 1.0) if k == 0 else (b, c, min(1.0, 2 * sum(math.comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k))


def load(tag, n):
    f = f"{R}/{P}{tag}/n{n}.jsonl"
    return [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else None


def ok(rows, hops):
    return [r["ok"] for r in rows if r["d"] in hops]


def pct(xs):
    return 100 * sum(xs) / len(xs) if xs else float("nan")


assert mcnemar([1, 1, 0, 1], [0, 1, 0, 1]) == (1, 0, 1.0) and mcnemar([1] * 10, [0] * 10)[2] < 0.01
res = {}
for s in (0, 1, 2):
    arms = {"twin": load(f"hop_s{s}_twin", 1), **{f"loop@{n}": load(f"hop_s{s}_k3", n) for n in (1, 2, 3)}}
    if all(arms.values()):
        res[s] = arms
if not res:
    sys.exit(f"no finished seeds under {R}/{P}hop_s*")

hops = sorted({r["d"] for r in next(iter(res.values()))["twin"]})
print("accuracy % by hop (rows: seed / arm)")
print("seed arm     " + " ".join(f"{h:>5}" for h in hops) + "  " + "  ".join(BUCKETS))
for s, arms in res.items():
    for a, rows in arms.items():
        print(f"{s:>4} {a:<7} " + " ".join(f"{pct(ok(rows, [h])):5.1f}" for h in hops) + "  " +
              "  ".join(f"{pct(ok(rows, b)):8.1f}" for b in BUCKETS.values()))

deep = BUCKETS["hops 5-8"]
g, d, sig = [], [], []
print("\nhops 5-8 per seed: loop@3 - twin (only_loop/only_twin, McNemar p) | loop@3 - loop@1")
for s, arms in res.items():
    x, y, x1 = ok(arms["loop@3"], deep), ok(arms["twin"], deep), ok(arms["loop@1"], deep)
    b, c, p = mcnemar(x, y)
    g.append(pct(x) - pct(y)); d.append(pct(x) - pct(x1)); sig.append(p < 0.05 and b > c)
    print(f"  seed {s}: {g[-1]:+.1f} ({b}/{c}, p={p:.3g}) | {d[-1]:+.1f}")
for s in res:
    m = {n: json.load(open(f"{R}/{P}hop_s{s}_k3/n{n}.json")) for n in (1, 3)}
    print(f"  seed {s}: ms/token loop@1 {m[1]['ms_per_token']} loop@3 {m[3]['ms_per_token']}; gate |mean| {m[3].get('gate_abs_mean')}")

if len(res) < 3:
    print(f"\n{len(res)}/3 seeds finished: no verdict yet")
else:
    c1, c2, c3 = sum(g) / 3 >= 5, all(sig), sum(d) / 3 >= 3 and min(d) > 0
    print(f"\n1. mean loop@3 - twin = {sum(g) / 3:+.1f} (need >= +5): {'pass' if c1 else 'FAIL'}")
    print(f"2. loop@3 > twin with p < 0.05 in every seed: {'pass' if c2 else 'FAIL'}")
    print(f"3. mean loop@3 - loop@1 = {sum(d) / 3:+.1f} (need >= +3, > 0 every seed): {'pass' if c3 else 'FAIL'}")
    print("VERDICT:", "GO" if c1 and c2 and c3 else "NO-GO")
