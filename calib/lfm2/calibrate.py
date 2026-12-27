"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search). Writes $LQ_WORK/stats/*.pt.

  calibrate.py THREADS REQUESTS.jsonl [GROUP_REGEX]

GROUP_REGEX: only the GEMM inputs it matches. The whole of d1-3B's Hessians is about 15 GB (30 of them 10752 wide)
beside 13 GB of float32 weights; to stay under a memory limit run it in parts, e.g. '^L([0-9]|1[0-4])\\.' then
'^L(1[5-9]|2[0-9])\\.', over the same requests: meta.json keeps what each part covered."""
import sys, os, time, json, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
threads, src = int(sys.argv[1]), sys.argv[2]; only = sys.argv[3] if len(sys.argv) > 3 else None
S = os.path.join(lq.WORK, "stats"); os.makedirs(S, exist_ok=True)
dec = lq.Decider(threads); q, groups = lq.wrap(dec, only)
for g in groups.values(): g.mode = "collect"
rows = sorted(lq.read_rows(src), key=lambda r: -len(json.dumps(r["request"])))     # longest first: memory trouble shows at once
torch.manual_seed(0); t0 = time.time(); toks = 0
with torch.inference_mode():
    for i, r in enumerate(rows):
        toks += dec.probabilities(r["request"])[1]
        if i % 10 == 0: print(f"calib {i}/{len(rows)} {time.time() - t0:.0f}s tokens {toks} peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
    for g in groups.values(): g.flush()
path = f"{S}/meta.json"; meta = json.load(open(path)) if os.path.exists(path) else {"groups": {}}
if meta["groups"]: assert (meta["requests_used"], meta["tokens"]) == (len(rows), toks), "parts of one calibration must read the same requests"
meta.update({"requests_used": len(rows), "tokens": toks, "source": f"{lq.REPO}@{lq.REV}", "versions": lq.versions()})
for name, g in groups.items():
    torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples)}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
    meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
json.dump(meta, open(path, "w"), indent=1)
print("done", toks, "tokens", len(rows), "requests", len(groups), "inputs", f"{time.time() - t0:.0f}s")
