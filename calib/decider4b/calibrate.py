"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search). Writes $DQ_WORK/stats/*.pt.

  calibrate.py THREADS REQUESTS.jsonl [START]     START = continue from the checkpoint written after that many requests
                                                  ("last" = whichever that is); one every CHECKPOINT_SECONDS (600)"""
import sys, os, time, json, hashlib, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; start = sys.argv[3] if len(sys.argv) > 3 else 0; every = float(os.environ.get("CHECKPOINT_SECONDS", 600))
S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True)
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
for g in groups.values(): g.mode = "collect"
rows = dq.read_rows(src); rows.sort(key=lambda r: -r["state_chars"])      # longest first: memory trouble shows at once
sha = hashlib.sha256(open(src, "rb").read()).hexdigest(); torch.manual_seed(0); t0 = last = time.time(); toks = used = refused = 0
if start:
    meta = json.load(open(f"{S}/meta.json")); start = meta["requests_done"] if start == "last" else int(start)
    assert meta["requests_done"] == start and meta.get("request_sha256", sha) == sha, "the checkpoint is of another request file, or of another request"
    toks, used, refused = meta["tokens"], meta["requests_used"], meta["requests_refused"]
    for name, g in groups.items():
        st = torch.load(f"{S}/{name}.pt"); assert st.get("done", start) == start, f"{name}: a checkpoint cut short; start afresh"
        g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
elif os.path.exists(f"{S}/meta.json"): os.remove(f"{S}/meta.json")          # the old pass is not complete from here on
total = sum(r.get("tokens", 0) for r in rows)          # counted beforehand by `gds tokens`, where the request file says so; h2o's second reads come on top
def save(done):
    meta = {"requests_done": done, "complete": done == len(rows), "requests_used": used, "requests_refused": refused, "tokens": toks, "request_sha256": sha, "source": f"{dq.REPO}@{dq.REV}", "groups": {}}
    for name, g in groups.items():
        g.flush()
        torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples), "done": done}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    json.dump(meta, open(f"{S}/meta.json.tmp", "w"), indent=1); os.replace(f"{S}/meta.json.tmp", f"{S}/meta.json")
toks0 = toks
with torch.inference_mode():
    for i, r in enumerate(rows):
        if i < start: continue
        try:
            _, _, usage = dec.probabilities(r["request"]); toks += usage["input_tokens"]; used += 1
        except ValueError:
            refused += 1          # the release's own limits (a state over 8,192 tokens)
        rate = (toks - toks0) / (time.time() - t0); left = f"{total} {rate:.0f}/s {max(total - toks, 0) / max(rate, 1e-9) / 60:.0f} min left" if total else f"? {rate:.0f}/s"
        if i % 10 == 0 or i + 1 == len(rows): print(f"calib {i + 1}/{len(rows)} {time.time() - t0:.0f}s tokens {toks}/{left} refused {refused} peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if time.time() - last >= every and i + 1 < len(rows): save(i + 1); last = time.time(); print("checkpoint", i + 1, flush=True)
    save(len(rows))
print("done", toks, "tokens", used, "requests", refused, "refused", f"{time.time() - t0:.0f}s")
