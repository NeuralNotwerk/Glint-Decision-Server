"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search). Writes $DQ_WORK/stats/*.pt.

  calibrate.py THREADS REQUESTS.jsonl [START]     START = continue from the checkpoint written after that many requests"""
import sys, os, time, json, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True)
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
for g in groups.values(): g.mode = "collect"
rows = dq.read_rows(src); rows.sort(key=lambda r: -r["state_chars"])      # longest first: memory trouble shows at once
torch.manual_seed(0); t0 = time.time(); toks = used = refused = 0
if start:
    meta = json.load(open(f"{S}/meta.json")); assert meta["requests_done"] == start, meta["requests_done"]
    toks, used, refused = meta["tokens"], meta["requests_used"], meta["requests_refused"]
    for name, g in groups.items():
        st = torch.load(f"{S}/{name}.pt"); g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
def save(done):
    meta = {"requests_done": done, "complete": done == len(rows), "requests_used": used, "requests_refused": refused, "tokens": toks, "source": f"{dq.REPO}@{dq.REV}", "groups": {}}
    for name, g in groups.items():
        g.flush()
        torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples)}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    json.dump(meta, open(f"{S}/meta.json", "w"), indent=1)
with torch.inference_mode():
    for i, r in enumerate(rows):
        if i < start: continue
        try:
            _, _, usage = dec.probabilities(r["request"]); toks += usage["input_tokens"]; used += 1
        except ValueError:
            refused += 1          # the release's own limits (a state over 8,192 tokens)
        if i % 10 == 0: print(f"calib {i}/{len(rows)} {time.time() - t0:.0f}s tokens {toks} refused {refused} peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if i + 1 in (120, 250, 380): save(i + 1); print("checkpoint", i + 1, flush=True)
    save(len(rows))
print("done", toks, "tokens", used, "requests", refused, "refused", f"{time.time() - t0:.0f}s")
