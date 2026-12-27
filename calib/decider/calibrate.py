"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the rotated
activations (for GPTQ) and sample rows (for the activation step search). Writes $DQ_WORK/stats/*.pt and meta.json.

  calibrate.py THREADS REQUESTS.jsonl [--time N] [--resume]

--time N: run the N median-length requests, print tokens per second and the whole set's estimate, write nothing.
--resume: continue from the last checkpoint (written every ten minutes). Longest requests first; progress is in tokens.
A fresh pass refuses to start over weights already solved from an older one ($DQ_WORK/builds/cache*): move them away."""
import sys, os, glob, time, json, hashlib, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; opts = sys.argv[3:]; resume = "--resume" in opts; probe = int(opts[opts.index("--time") + 1]) if "--time" in opts else 0
S = os.path.join(dq.WORK, "stats"); META = os.path.join(S, "meta.json"); EVERY = 600
dec = dq.Decider(threads); todo, refused = [], 0
for r in dq.read_rows(src):
    try: _, _, items, n, _ = dq.prepare(dec.tok, r["request"], dec.serve)
    except ValueError: refused += 1; continue          # the release's own limits
    todo.append((n + sum(len(it["ids"]) - n for it in items), r))
todo.sort(key=lambda x: (-x[0], x[1]["id"])); total = sum(n for n, _ in todo)
print(f"{len(todo)} requests, {total} tokens (each context once), {refused} refused by the release", flush=True)
q, groups = dq.wrap(dec)
for g in groups.values(): g.mode = "collect"
if probe:
    mid = len(todo) // 2; some = todo[max(mid - probe // 2, 0):][:probe]; t = time.time()
    with torch.inference_mode():
        for _, r in some: dec.probabilities(r["request"])
        for g in groups.values(): g.flush()
    rate = sum(n for n, _ in some) / (time.time() - t); print(f"{sum(n for n, _ in some)} tokens at {rate:.0f}/s: the set takes about {total / rate / 60:.0f} minutes"); sys.exit()
ident = hashlib.sha256("\n".join([f"{dq.REPO}@{dq.REV}"] + [json.dumps(r["request"], sort_keys=True) for _, r in todo]).encode()).hexdigest()[:16]
os.makedirs(S, exist_ok=True); torch.manual_seed(0); start = done = 0
if resume:
    meta = json.load(open(META)); assert meta["set"] == ident, "the checkpoint is of another request set"
    start, done = meta["requests_done"], meta["tokens"]
    for name, g in groups.items():
        st = torch.load(f"{S}/{name}.pt"); assert st["done"] == start, f"{name}: a checkpoint cut short; start afresh"
        g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
else:
    old = [p for d in glob.glob(os.path.join(dq.WORK, "builds", "cache*")) for p in glob.glob(d + "/*.pt")]
    if old: sys.exit(f"{len(old)} matrices solved from an older pass are in {dq.WORK}/builds; move them away first")
    if os.path.exists(META): os.remove(META)            # the old pass is not complete from here on
def save(k):
    meta = {"requests_done": k, "complete": k == len(todo), "requests_used": k, "requests_refused": refused, "tokens": done, "set": ident, "source": f"{dq.REPO}@{dq.REV}", "groups": {}}
    for name, g in groups.items():
        g.flush(); samples = torch.cat(g.samples); g.samples = [samples]
        torch.save({"H": g.H, "n": g.n, "samples": samples, "done": k}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": len(samples)}
    json.dump(meta, open(META + ".tmp", "w"), indent=1); os.replace(META + ".tmp", META)
t0 = last = time.time(); before = done
with torch.inference_mode():
    for i, (n, r) in enumerate(todo[start:], start):
        dec.probabilities(r["request"]); done += n; t = time.time()
        if i % 10 == 0 or i + 1 == len(todo):
            rate = (done - before) / (t - t0)
            print(f"calib {done}/{total} tokens, request {i + 1}/{len(todo)}, {rate:.0f}/s, {(total - done) / rate / 60:.0f} min left, peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if t - last > EVERY and i + 1 < len(todo): save(i + 1); last = time.time(); print("checkpoint", i + 1, flush=True)
    save(len(todo))
print("done", done, "tokens", len(todo), "requests", refused, "refused", f"{time.time() - t0:.0f}s")
