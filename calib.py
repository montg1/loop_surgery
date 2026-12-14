"""Letter-prior calibration of the MCQ runs (results of run_base_loop.sh, rows carry the A-D logits).

pred = argmax(log_softmax(ABCD logits) - its mean over the benchmark's items). This removes a model's standing
preference for one letter (the 1-pass base picks "A" for 172/250 CTI-MCQ items), so a loop cannot score by
moving that preference onto the most common gold letter. Uses no labels.

  python calib.py [results_dir] [tag]    -> raw vs calibrated accuracy, McNemar vs 1 pass, Holm (tag math: GSM8K, raw only)
"""
import collections, json, math, sys


def calibrate(rows):
    ls = [[v - math.log(sum(math.exp(u) for u in r["logits"])) for v in r["logits"]] for r in rows]
    mu = [sum(x[i] for x in ls) / len(ls) for i in range(4)]
    return ["ABCD"[max(range(4), key=lambda i: x[i] - mu[i])] for x in ls]


def mcnemar(x, y):  # exact two-sided; returns (only_x, only_y, p)
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y)); k = b + c
    return b, c, (1.0 if k == 0 else min(1.0, 2 * sum(math.comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k))


def _test():  # a model that adds +3 to "A" everywhere but ranks the rest right: calibration recovers the gold
    rows = [{"logits": [3 + (2 if g == "A" else 0)] + [2 if g == L else 0 for L in "BCD"], "answer": g} for g in "ABCDBCDC"]
    assert ["ABCD"[max(range(4), key=lambda i: r["logits"][i])] for r in rows].count("A") == len(rows)
    assert calibrate(rows) == [r["answer"] for r in rows]


if __name__ == "__main__":
    _test()
    res = sys.argv[1] if len(sys.argv) > 1 else "results_base_loop"
    tag = sys.argv[2] if len(sys.argv) > 2 else "base"  # GSM8K run: python calib.py <dir> math (no logits -> raw only)
    runs = [("1 pass", "g1/n1"), ("g0.25 @2", "g025/n2"), ("g0.25 @3", "g025/n3"), ("g0.5 @2", "g05/n2"),
            ("g0.5 @3", "g05/n3"), ("g1 @2", "g1/n2"), ("g1 @3", "g1/n3")]
    R = {k: [json.loads(l) for l in open(f"{res}/{tag}_{f}.jsonl", encoding="utf-8")] for k, f in runs}
    tests = []
    for bench in sorted({r["set"] for r in R["1 pass"]}):
        print(f"\n{bench}: config | raw acc | calibrated acc | calibrated picks | vs 1 pass (calibrated)")
        ref = None
        for k, _ in runs:
            rr = [r for r in R[k] if r["set"] == bench]
            cal = calibrate(rr) if "logits" in rr[0] else None
            ok = [p == r["answer"] for p, r in zip(cal, rr)] if cal else [r["ok"] for r in rr]
            raw = 100 * sum(r["ok"] for r in rr) / len(rr)
            line = f"  {k:9s} | {raw:5.1f} | {100 * sum(ok) / len(ok):5.1f} | {dict(sorted(collections.Counter(cal).items())) if cal else '-'}"
            if ref is None:
                ref = ok
            else:
                b, c, p = mcnemar(ok, ref); tests.append((p, k, bench)); line += f" | {b}/{c} p={p:.4f}"
            print(line)
    tests.sort(); m = len(tests)
    print(f"\nHolm over {m} calibrated tests:")
    for i, (p, k, bench) in enumerate(tests):
        hit = p < 0.05 / (m - i)
        print(f"  {bench:17s} {k:9s} p={p:.4f} threshold={0.05 / (m - i):.4f} {'PASS' if hit else 'fail'}")
        if not hit:
            break
