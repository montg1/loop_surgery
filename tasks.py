"""Cyber eval/train data. Defensive analysis tasks only: secure code review, alert triage, advisory impact,
incident timeline. Each synthetic item needs several dependent steps and has one exact answer; difficulty d
(1..5) scales the number of steps. Train uses d 1..4, eval d 1..5 (d5 = deeper than anything seen in training).

Also the three public benchmarks (same items as ../cyber_bench/cyber_bench.py):
CyberMetric-500, CTIBench MCQ-250 and CTIBench CVE->CWE-100 (random.Random(42) subsets). Their leftover rows
(CyberMetric-10000 minus every eval question, CTIBench rows outside the subsets) go to the train set.

    python tasks.py build   -> data/{train,eval140,eval_ext600,bench}.jsonl   (needs data/raw/, see README)
    python tasks.py test    -> self-check of generators and scorers
    python tasks.py gsm8k   -> data/gsm8k250.jsonl                             (needs data/raw/gsm8k/{train,test}.jsonl)
    python tasks.py hop     -> data/hop_{train,dev,eval}.jsonl                (pointer chasing, see run_hop.sh)
"""
import csv, json, random, re, sys
from datetime import datetime, timedelta, timezone

RESP = "\n\n### Response:\n"  # prompt + RESP + answer + eos


# ---------------------------------------------------------------- A. secure code review (taint -> CWE)
SINKS = {  # cwe: (vulnerable form, safe form or None, matching sanitizer or None)
    "CWE-89": ('cur.execute("SELECT * FROM users WHERE name = \'" + {v} + "\'")',
               'cur.execute("SELECT * FROM users WHERE name = %s", ({v},))', None),
    "CWE-78": ('os.system("ping -c 1 " + {v})', 'subprocess.run(["ping", "-c", "1", {v}])', "shlex.quote"),
    "CWE-22": ('data = open("/srv/files/" + {v}).read()', None, "os.path.basename"),
    "CWE-79": ('page = "<p>" + {v} + "</p>"', None, "html.escape"),
    "CWE-918": ('resp = requests.get({v})', None, None),
    "CWE-95": ('result = eval({v})', 'result = ast.literal_eval({v})', None),
}
SOURCES = ['request.args.get("q")', 'request.form["name"]', 'request.headers.get("X-Target")',
           'request.cookies.get("pref")', 'request.json["path"]']
CONSTS = ['"localhost"', '"report.txt"', 'CONFIG["default"]', '"guest"', 'os.environ["APP_HOME"]']
NAMES = ["val", "tmp", "item", "arg", "part", "key", "field", "token", "label", "buf", "node", "entry"]
HOPS = ['{o} = {i}.strip()', '{o} = {i}.lower()', '{o} = "x_" + {i}', '{o} = f"{{{i}}}.dat"',
        '{o} = {i}.replace(" ", "")', 'store["{k}"] = {i}\n    {o} = store["{k}"]', '{o} = [{i}][0]',
        '{o} = normalize({i})']


def gen_code(d, rng):
    n_sinks = 2 if d <= 2 else 3
    cwes = rng.sample(sorted(SINKS), n_sinks)
    vuln = rng.choice(cwes) if rng.random() < 0.85 else None
    names = iter(rng.sample([f"{n}{i}" for n in NAMES for i in range(1, 10)], 60))
    chains = []
    for c in cwes:
        bad_form, safe_form, san = SINKS[c]
        tainted = c == vuln or rng.random() < 0.6  # decoys often start tainted too (made safe below)
        cur = next(names)
        stmts = [f"{cur} = {rng.choice(SOURCES if tainted else CONSTS)}"]
        sanitize = tainted and c != vuln
        use_safe_form = sanitize and (san is None or (safe_form and rng.random() < 0.5))
        if sanitize and san is None and safe_form is None:  # no way to make this sink safe -> constant origin
            stmts[0] = f"{cur} = {rng.choice(CONSTS)}"; use_safe_form = False; sanitize = False
        san_at = rng.randrange(d) if sanitize and not use_safe_form else -1
        wrong_at = rng.randrange(d) if c == vuln and d >= 3 and rng.random() < 0.5 else -1
        for h in range(d):
            nxt = next(names)
            if h == san_at:
                stmts.append(f"{nxt} = {san}({cur})")
            elif h == wrong_at:  # sanitizer for a different sink: does not protect this one
                other = rng.choice([s for k, (_, _, s) in SINKS.items() if s and s != san])
                stmts.append(f"{nxt} = {other}({cur})")
            else:
                stmts.append(rng.choice(HOPS).format(o=nxt, i=cur, k=next(names)))
            cur = nxt
        stmts.append((safe_form if use_safe_form else bad_form).format(v=cur))
        chains.append(stmts)
    body, idx = [], [0] * len(chains)  # interleave chains, keeping each chain's order
    while any(i < len(ch) for i, ch in zip(idx, chains)):
        k = rng.choice([j for j, ch in enumerate(chains) if idx[j] < len(ch)])
        body.append(chains[k][idx[k]]); idx[k] += 1
    code = ("import os, subprocess, shlex, html, ast, requests\nfrom flask import request\n\n"
            "def normalize(s):\n    return s.replace(\"\\t\", \" \")\n\n"
            "def handle(cur, store):\n    " + "\n    ".join(body) + "\n    return \"ok\"\n")
    prompt = ("Secure code review. Trace untrusted input (request.*) through the code below. Report the CWE of "
              "the vulnerability where untrusted data reaches a dangerous sink without the protection that sink "
              "needs, or NONE if every sink is safe. There is at most one vulnerability.\n\n```python\n" + code +
              "```\nAnswer with the CWE ID or NONE.")
    return prompt, vuln or "NONE"


# ---------------------------------------------------------------- B. auth-log alert triage
def _ip(rng):
    return f"{rng.choice([10, 172, 192, 203])}.{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"


def _ipkey(s):
    return tuple(int(x) for x in s.split("."))


def gen_triage(d, rng):
    n = d + 1
    ips = list(dict.fromkeys(_ip(rng) for _ in range(n + 3)))[:n]
    roles = ["critical"] * (rng.random() < 0.8) + ["high"] * rng.randint(0, min(2, n - 1))
    roles = (roles + [rng.choice(["two_fail_ok", "ok_then_fail", "ok_only", "few_fail"]) for _ in ips])[:n]
    rng.shuffle(roles)
    events = []  # (ip, kind) per ip, in that ip's order
    for ip, r in zip(ips, roles):
        f = rng.randint(3, 3 + d)
        seq = {"critical": ["F"] * f + ["S"] + ["F"] * rng.randint(0, 1),
               "high": ["F"] * f,
               "two_fail_ok": ["F", "F", "S"],
               "ok_then_fail": ["S"] + ["F"] * rng.randint(3, 4),  # >=3 fails but no LATER success -> high
               "ok_only": ["S"] * rng.randint(1, 2),
               "few_fail": ["F"] * rng.randint(1, 2)}[r]
        events.append([(ip, k) for k in seq] + [(ip, "C")] * rng.randint(0, 1))
    merged, idx = [], [0] * n
    while any(i < len(e) for i, e in zip(idx, events)):
        k = rng.choice([j for j in range(n) if idx[j] < len(events[j])])
        merged.append(events[k][idx[k]]); idx[k] += 1
    t = datetime(2026, 3, 4, 2, 0, 0)
    users = ["root", "admin", "deploy", "alice", "bob", "svc_backup", "oracle"]
    lines = []
    for ip, k in merged:
        t += timedelta(seconds=rng.randint(3, 90))
        u = rng.choice(users)
        msg = {"F": f"Failed password for {u} from {ip} port {rng.randint(30000, 65000)} ssh2",
               "S": f"Accepted password for {u} from {ip} port {rng.randint(30000, 65000)} ssh2",
               "C": f"Connection closed by {ip} port {rng.randint(30000, 65000)} [preauth]"}[k]
        lines.append(f"{t:%b %d %H:%M:%S} bastion sshd[{rng.randint(1000, 9999)}]: {msg}")
    crit, high = [], []
    for ip in ips:
        seq = [k for i2, k in merged if i2 == ip]
        fails, is_crit = 0, False
        for k in seq:
            fails += k == "F"
            is_crit |= k == "S" and fails >= 3
        if is_crit:
            crit.append(ip)
        elif fails >= 3:
            high.append(ip)
    fmt = lambda xs: ",".join(sorted(xs, key=_ipkey)) or "NONE"
    prompt = ("Alert triage for the SSH log below. Rules: an IP is CRITICAL if it has a successful login after at "
              "least 3 failed logins from that IP; HIGH if it has at least 3 failed logins and is not CRITICAL; "
              "otherwise LOW.\n\n" + "\n".join(lines) +
              "\n\nAnswer as CRITICAL=<IPs>; HIGH=<IPs> (comma-separated, ascending, NONE if empty).")
    return prompt, f"CRITICAL={fmt(crit)}; HIGH={fmt(high)}"


# ---------------------------------------------------------------- C. advisory impact on an inventory
def _v(t):
    return ".".join(map(str, t))


def gen_vuln(d, rng):
    pkg = rng.choice(["libxmlparse", "authkit", "fastproxy", "imgtool", "logship", "netcfg"])
    ranges = []  # (low incl, fix excl)
    for major in sorted(rng.sample(range(1, 6), 1 if d <= 2 else 2)):
        lo = (major, rng.randint(0, 3), rng.randint(0, 5))
        ranges.append((lo, (major, lo[1] + rng.randint(1, 3), rng.randint(0, 9))))
    text = "; ".join(f">= {_v(lo)} and < {_v(fx)} (fixed in {_v(fx)})" for lo, fx in ranges)
    hosts = rng.sample(["web-01", "web-02", "api-01", "db-01", "mail-01", "vpn-01", "ci-01", "dns-01", "app-03"], d + 2)
    inv, gold = [], []
    for h in hosts:
        lo, fx = rng.choice(ranges)
        kind = rng.choice(["in", "in", "edge_lo", "edge_fix", "above", "below"])
        ver = {"in": (lo[0], rng.randint(lo[1], fx[1] - 1), rng.randint(0, 9)) if fx[1] > lo[1] else lo,
               "edge_lo": lo, "edge_fix": fx, "above": (fx[0], fx[1], fx[2] + 1),
               "below": (lo[0] - 1, rng.randint(0, 9), rng.randint(0, 9)) if lo[0] > 1 else (0, 9, 9)}[kind]
        name = pkg if d < 4 or rng.random() < 0.7 else pkg + "-utils"  # look-alike package (not affected)
        inv.append(f"- {h}: {name} {_v(ver)}")
        hit = name == pkg and next((fx2 for lo2, fx2 in ranges if lo2 <= ver < fx2), None)
        if hit:
            gold.append(f"{h}->{_v(hit)}")
    prompt = (f"Advisory SA-{rng.randint(1000, 9999)}: {pkg} has a remote code execution flaw in its request "
              f"parser. Affected versions: {text}. Upgrade to the fixed version of the same release line.\n\n"
              f"Inventory:\n" + "\n".join(inv) +
              "\n\nWhich hosts are affected, and what version must each be upgraded to? Answer as "
              "host->version; ... sorted by host name, or NONE.")
    return prompt, "; ".join(sorted(gold)) or "NONE"


# ---------------------------------------------------------------- D. incident timeline across time zones
EVENTS = ["phishing email delivered to finance mailbox", "macro document opened on WS-114",
          "powershell launched with encoded command", "outbound TLS beacon to 198.51.100.23",
          "new local admin account 'svc_upd' created", "LSASS memory read by unknown process",
          "RDP login from WS-114 to FS-02", "7z archive created in C:\\Users\\Public",
          "2.1 GB upload to external storage", "security event log cleared on FS-02",
          "scheduled task 'Updater' registered", "VPN login for user j.smith from new country"]
TZS = [0, 7, -5, 1, 9, -8, 3]


def gen_timeline(d, rng):
    n = d + 2
    for _ in range(100):
        start = datetime(2026, 3, 4, 6, 0, tzinfo=timezone.utc) + timedelta(minutes=rng.randint(0, 600))
        times, t = [], start
        for _ in range(n):
            t += timedelta(minutes=rng.randint(7, 95), seconds=rng.randint(0, 59))
            times.append(t)
        tzs = [rng.choice(TZS[:min(d + 1, len(TZS))]) for _ in range(n)]
        local = [tt.astimezone(timezone(timedelta(hours=z))) for tt, z in zip(times, tzs)]
        order = list(range(n)); rng.shuffle(order)  # E-label position -> event
        naive = sorted(range(n), key=lambda i: local[order[i]].replace(tzinfo=None))
        true = sorted(range(n), key=lambda i: times[order[i]])
        if d == 1 or naive != true:  # from d>=2 reading wall-clock times naively must give the wrong order
            break
    descs = rng.sample(EVENTS, n)  # random, so kill-chain order is no shortcut: only the timestamps matter
    lines = [f"E{i + 1}: [{local[order[i]].isoformat()}] {descs[i]}" for i in range(n)]
    prompt = ("Incident timeline. The evidence below comes from systems in different time zones. Order the "
              "events from earliest to latest by actual time.\n\n" + "\n".join(lines) +
              "\n\nAnswer with the event IDs in order, comma-separated.")
    return prompt, ",".join(f"E{i + 1}" for i in true)


GENS = {"code_review": gen_code, "log_triage": gen_triage, "vuln_impact": gen_vuln, "incident_timeline": gen_timeline}


# ---------------------------------------------------------------- E. pointer chasing (loop probe, not in GENS)
BOXES = "ABCDEFGHIJKLMNOP"


def gen_hop(k, rng):
    """16 boxes on one random cycle, arrows listed in random order; follow them k times from a random box.
    A fresh map per item (nothing to memorise), and k < 16 steps never revisit a box, so every hop is real."""
    cyc = rng.sample(BOXES, 16)
    nxt = {a: cyc[(i + 1) % 16] for i, a in enumerate(cyc)}
    cur = start = rng.choice(BOXES)
    for _ in range(k):
        cur = nxt[cur]
    prompt = ("Pointer chasing. Each box points to exactly one box:\n" +
              "\n".join(f"{a} -> {nxt[a]}" for a in rng.sample(BOXES, 16)) +
              f"\n\nStart at box {start} and follow the arrows {k} time{'s' * (k > 1)}. Which box do you reach? "
              "Answer with the letter only.")
    return prompt, cur


def make_hop(seed, per_hop):
    rng = random.Random(seed)
    return [{"set": "synthetic", "cat": "hop", "d": k, **dict(zip(("prompt", "answer"), gen_hop(k, rng)))}
            for k, n in per_hop.items() for _ in range(n)]


def hop():
    """-> data/hop_{train,dev,eval}.jsonl. Train/dev: hops 1..8. Eval: 200 per hop 1..8 (pre-registered test)
    + 50 per hop 9..12 (deeper than training; exploratory only)."""
    dev = make_hop(12, {k: 25 for k in range(1, 9)})
    ev = make_hop(13, {k: 200 if k <= 8 else 50 for k in range(1, 13)})
    held = {r["prompt"] for r in dev + ev}
    train = [r for r in make_hop(11, {k: 4000 for k in range(1, 9)}) if r["prompt"] not in held]
    random.Random(0).shuffle(train)
    for name, rows in [("hop_train", train), ("hop_dev", dev), ("hop_eval", ev)]:
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows))


# ---------------------------------------------------------------- scoring: (exact, partial credit 0..1)
def _norm(s):
    return re.sub(r"\s+", "", (s or "").strip().splitlines()[0] if (s or "").strip() else "").upper()


def _fields(s):  # "CRITICAL=a,b; HIGH=NONE" -> {"CRITICAL": {a,b}, "HIGH": set()}
    out = {}
    for part in _norm(s).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = set() if v in ("", "NONE") else set(v.split(","))
    return out


def math_answer(text):  # the number after '####' (GSM8K format), else the last number in the text
    t = text.split("####", 1)[1] if "####" in text else text
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    return (m[0] if "####" in text else m[-1]).replace(",", "") if m else ""


def score(cat, pred, gold):
    if cat == "math":
        a = math_answer(pred or "")
        ok = a != "" and float(a) == float(gold)
        return ok, float(ok)
    p, g = _norm(pred), _norm(gold)
    exact = p == g
    if cat == "log_triage":
        pf, gf = _fields(pred), _fields(gold)
        part = sum(pf.get(k) == v for k, v in gf.items()) / len(gf)
    elif cat == "vuln_impact":
        ps, gs = set(filter(None, p.split(";"))) - {"NONE"}, set(filter(None, g.split(";"))) - {"NONE"}
        part = 1.0 if ps == gs else (2 * len(ps & gs) / (len(ps) + len(gs)) if ps or gs else 1.0)
    elif cat == "incident_timeline":
        pl, gl = p.split(","), g.split(",")
        pos = {e: i for i, e in enumerate(pl)}
        pairs = [(a, b) for i, a in enumerate(gl) for b in gl[i + 1:]]
        part = sum(a in pos and b in pos and pos[a] < pos[b] for a, b in pairs) / len(pairs)
    else:
        part = float(exact)
    return exact, part


def make(seed, ds, per):
    rng, rows = random.Random(seed), []
    for cat, g in GENS.items():
        for d in ds:
            for _ in range(per):
                p, a = g(d, rng)
                rows.append({"set": "synthetic", "cat": cat, "d": d, "prompt": p, "answer": a})
    return rows


# ---------------------------------------------------------------- public benchmarks
def _subset_idx(n, k):
    return sorted(random.Random(42).sample(range(n), k))  # same as cyber_bench.subset()


def bench(raw="data/raw"):
    """-> (eval rows, train rows). MCQ eval is by option log-likelihood; CVE->CWE by greedy generation."""
    csv.field_size_limit(10 ** 8)
    cm_mcq = lambda q: ("Question: " + q["question"] + "\nOptions: " + ", ".join(f"{k}) {v}" for k, v in q["answers"].items())
                        + "\n\nChoose the correct answer (A, B, C, or D) only. Always return in this format: 'ANSWER: X' ")
    cm500 = json.load(open(f"{raw}/CyberMetric-500-v1.json", encoding="utf-8"))["questions"]
    cm10k = json.load(open(f"{raw}/CyberMetric-10000-v1.json", encoding="utf-8"))["questions"]
    ev, tr = [], []
    for q in cm500:
        ev.append({"set": "CyberMetric-500", "cat": "mcq", "prompt": cm_mcq(q), "prefix": "ANSWER:", "answer": q["solution"].strip()})
    seen = {q["question"].strip().lower() for q in cm500}
    for q in cm10k:
        k = q["question"].strip().lower()
        if k not in seen and set(q["answers"]) == set("ABCD"):
            seen.add(k)
            tr.append({"set": "CyberMetric-train", "cat": "mcq", "prompt": cm_mcq(q), "answer": "ANSWER: " + q["solution"].strip()})
    for f, name, k, cat in [("cti-mcq.tsv", "CTIBench-MCQ-250", 250, "mcq"), ("cti-rcm.tsv", "CTIBench-CVE2CWE-100", 100, "cwe")]:
        rows = list(csv.DictReader(open(f"{raw}/{f}", encoding="utf-8"), delimiter="\t"))
        idx = set(_subset_idx(len(rows), k))
        for i, r in enumerate(rows):
            gt = r["GT"].strip().upper()
            if i in idx:
                ev.append({"set": name, "cat": cat, "prompt": r["Prompt"], "prefix": "", "answer": gt})
            else:
                tr.append({"set": name.split("-")[0] + "-" + name.split("-")[1] + "-train", "cat": cat, "prompt": r["Prompt"], "answer": gt})
    return ev, tr


def gsm8k(raw="data/raw/gsm8k", k=250, shots=4):
    """-> data/gsm8k250.jsonl: k test items (same seeded subset rule as the benches), each prompt = the first
    `shots` train solutions (calculator <<...>> notes removed) + the question; greedy CoT, scored on '#### N'."""
    load = lambda f: [json.loads(l) for l in open(f"{raw}/{f}", encoding="utf-8")]
    sol = lambda r: re.sub(r"<<[^>]*>>", "", r["answer"])
    train = load("train.jsonl")
    head = "".join(f"Question: {r['question']}\nAnswer: {sol(r)}\n\n" for r in train[:shots])
    prompt = lambda r: head + f"Question: {r['question']}\nAnswer:"
    test = load("test.jsonl")
    sub = _subset_idx(len(test), k)
    rows = [{"set": f"GSM8K-{k}", "cat": "math", "prompt": prompt(test[i]),
             "answer": test[i]["answer"].split("####")[-1].strip().replace(",", "")} for i in sub]
    # bridge training (loss on the solution, same 4-shot context as the eval) + a held-out NLL set outside the subset
    dev = random.Random(7).sample(sorted(set(range(len(test))) - set(sub)), 200)
    files = {f"gsm8k{k}": rows,
             "gsm8k_train": [{"cat": "math", "prompt": prompt(r), "answer": " " + sol(r)} for r in train[shots:]],
             "gsm8k_dev200": [{"cat": "math", "prompt": prompt(test[i]), "answer": " " + sol(test[i])} for i in dev]}
    for name, rr in files.items():
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rr)
        print(name, len(rr), "prompt chars", len(rr[0]["prompt"]))


def build():
    train = make(1, [1, 2, 3, 4], 600)
    ev140, ext = make(2, [1, 2, 3, 4, 5], 7), make(3, [1, 2, 3, 4, 5], 30)
    bev, btr = bench()
    held = {r["prompt"] for r in ev140 + ext + bev}
    train = [r for r in train + btr if r["prompt"] not in held]
    random.Random(0).shuffle(train)
    for name, rows in [("train", train), ("eval140", ev140), ("eval_ext600", ext), ("bench", bev)]:
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), {s: sum(r["set"] == s for r in rows) for s in sorted({r["set"] for r in rows})})


def _test():
    rng = random.Random(5)
    for cat, g in GENS.items():
        answers = []
        for d in range(1, 6):
            for _ in range(50):
                p, a = g(d, rng)
                assert score(cat, a, a) == (True, 1.0), (cat, a)
                answers.append(a)
        print(cat, "distinct answers:", len(set(answers)), "| e.g.", answers[-1])
    # hand-checked cases for the rules
    assert score("log_triage", "CRITICAL=1.2.3.4; HIGH=NONE", "CRITICAL=1.2.3.4; HIGH=5.6.7.8") == (False, 0.5)
    assert score("incident_timeline", "E2,E1,E3", "E1,E2,E3")[1] == 2 / 3
    assert score("vuln_impact", "web-01->2.4.3", "web-01->2.4.3; db-01->3.1.0")[1] == 2 / 3
    assert score("math", " 16 - 3 - 4 = 9 eggs, 9 * 2 = $18.\n#### 18", "18") == (True, 1.0)
    assert score("math", "So she pays $1,250.50 in total.", "1250.5")[0] and not score("math", "#### 17", "18")[0]
    assert not score("math", "no number here", "3")[0]
    # code review ground truth: the vulnerable chain must start at request.* and the CWE's bad sink must be present
    for _ in range(200):
        p, a = gen_code(rng.randint(1, 5), rng)
        if a != "NONE":
            assert SINKS[a][0].split("{v}")[0] in p, a
    # timeline: true order differs from naive wall-clock order from d>=2
    p, a = gen_timeline(3, random.Random(1))
    print(p, "\n->", a)
    # pointer chasing: re-walk the map parsed back out of the prompt
    for k in (1, 5, 12):
        p, a = gen_hop(k, rng)
        m = dict(re.findall(r"^([A-P]) -> ([A-P])$", p, re.M))
        cur = re.search(r"Start at box ([A-P])", p)[1]
        seen = {cur}
        for _ in range(k):
            cur = m[cur]; seen.add(cur)
        assert cur == a and len(m) == 16 and len(set(m.values())) == 16 and len(seen) == k + 1
        assert score("hop", a + "\n", a)[0] and not score("hop", "Q", a)[0]
    print(p, "\n->", a)
    print("tasks selftest ok")


if __name__ == "__main__":
    {"build": build, "test": _test, "gsm8k": gsm8k, "hop": hop}[sys.argv[1]]()
