"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search). Writes $DQ_WORK/stats/*.pt.

  calibrate.py THREADS REQUESTS.jsonl [TOKENS=330000] [GROUPS_REGEX]

Which requests: grouped by their "purpose", each group in the order of sha1(id), one from each group in turn, until
the next one would pass the token budget (it is left out and the turn goes on). Requests that the release or gds
refuses are left out. Rare purposes are so taken whole and the budget goes to the common ones.

GROUPS_REGEX collects only the GEMM inputs it matches (L0.ffn_mid ...), for a machine that cannot hold every Hessian
beside the model; run it once per part, on the same requests and budget. A solve needs every part complete.

A checkpoint is written every 15 minutes and continued from when the same command is run again."""
import sys, os, re, time, json, hashlib, resource, collections, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; budget = int(sys.argv[3]) if len(sys.argv) > 3 else 330_000
pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True)
text = dq.Text(); by = collections.defaultdict(list); refused = 0
for r in dq.read_rows(src):
    try: n = len(text.encode(r["request"])[1])
    except ValueError: refused += 1; continue
    by[r.get("purpose", "")].append((hashlib.sha1(str(r["id"]).encode()).hexdigest(), n, r))
queues = [sorted(v, key=lambda x: x[0]) for _, v in sorted(by.items())]; pick = []; total = 0
while any(queues):
    for q in queues:
        if q:
            _, n, r = q.pop(0)
            if total + n <= budget: pick.append((n, r)); total += n
pick.sort(key=lambda x: -x[0])       # longest first: memory trouble shows at once
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
if pat: groups = {k: g for k, g in groups.items() if pat.search(k)}
for g in groups.values(): g.mode = "collect"
ident = {"source": f"{dec.mod.MODEL_NAME}@{dq.REV}", "requests_file": hashlib.sha256(open(src, "rb").read()).hexdigest(), "budget": budget, "eq": dq.EQ}
part = "meta.json" if pat is None else f"meta.{hashlib.sha1(pat.pattern.encode()).hexdigest()[:8]}.json"
mp = os.path.join(S, part); start = 0
if os.path.exists(mp):
    meta = json.load(open(mp))
    if all(meta.get(k) == v for k, v in ident.items()):
        if meta["complete"]: print("already complete"); sys.exit()
        start = meta["requests_done"]
        for name, g in groups.items():
            st = torch.load(f"{S}/{name}.pt"); assert st["done"] == start, "statistics of different checkpoints: delete the stats folder"
            g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
def save(done):
    if os.path.exists(mp): os.remove(mp)        # no marker while the files are of two ages
    meta = {**ident, "requests_done": done, "complete": done == len(pick), "requests_used": len(pick), "requests_refused": refused, "tokens": total,
            "groups_regex": pat.pattern if pat else None, "ids": [r["id"] for _, r in pick], "groups": {}}
    for name, g in groups.items():
        g.flush()
        torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples), "done": done}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    json.dump(meta, open(mp + ".tmp", "w"), indent=1); os.replace(mp + ".tmp", mp)
print(len(pick), "requests", total, "tokens;", refused, "refused;", len(groups), "GEMM inputs; from request", start, flush=True)
t0 = last = time.time(); toks = 0; todo = sum(n for n, _ in pick[start:])
with torch.inference_mode():
    for i, (n, r) in enumerate(pick):
        if i < start: continue
        torch.manual_seed(i); dec.answer(r["request"]); toks += n; el = time.time() - t0      # seeded per request: a continued pass draws the same rows
        if i % 5 == 0 or i + 1 == len(pick):
            print(f"calib {i + 1}/{len(pick)} tokens {toks}/{todo} {toks / el:.1f}/s left {(todo - toks) * el / toks / 60:.0f} min peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if time.time() - last > 900 and i + 1 < len(pick): save(i + 1); last = time.time(); print("checkpoint", i + 1, flush=True)
    save(len(pick))
if pat:      # every part done: one marker for the solver
    metas = [json.load(open(os.path.join(S, f))) for f in os.listdir(S) if f.startswith("meta.") and f != "meta.json" and f.endswith(".json")]
    metas = [m for m in metas if m["complete"] and all(m[k] == v for k, v in ident.items()) and m["ids"] == [r["id"] for _, r in pick]]
    have = {k: v for m in metas for k, v in m["groups"].items()}; want = {ql.group.name for ql in q.values()}
    if want <= set(have):
        json.dump({**metas[0], "groups_regex": None, "groups": have}, open(os.path.join(S, "meta.json"), "w"), indent=1); print("all parts complete")
    else: print("still to collect:", ", ".join(sorted(want - set(have))))
print("done", f"{time.time() - t0:.0f}s")
