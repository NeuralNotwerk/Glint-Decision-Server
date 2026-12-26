"""One pass of the calibration set through the full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search). Writes /work/stats/*.pt."""
import sys, time, json, torch; sys.path.insert(0, "/work/scripts"); import d1q
threads, src = int(sys.argv[1]), sys.argv[2]
m = d1q.load(threads); q, groups = d1q.wrap(m)
for g in groups.values(): g.mode = "collect"
rows = d1q.read_rows(src); torch.manual_seed(0); t0 = time.time(); toks = 0
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0     # continue from a checkpoint written after `start` requests
if start:
    meta = json.load(open("/work/stats/meta.json")); assert meta["requests_done"] == start, meta["requests_done"]; toks = meta["tokens"]
    for name, g in groups.items():
        st = torch.load(f"/work/stats/{name}.pt"); g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
def save():
    meta = {"requests_done": done, "tokens": toks, "groups": {}}
    for name, g in groups.items():
        g.flush()
        torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples)}, f"/work/stats/{name}.pt")
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    json.dump(meta, open("/work/stats/meta.json", "w"), indent=1)
import resource; done = 0
with torch.inference_mode():
    for i, r in enumerate(rows):
        if i < start: continue
        out = m.system_one(r["request"]["state"], r["request"]["questions"]); toks += out["usage"]["input_tokens"]; done = i + 1
        for g in groups.values(): g._seen = None
        if i % 20 == 0: print(f"calib {i}/{len(rows)} {time.time() - t0:.0f}s tokens {toks} peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if done in (70, 250, 380): save(); print("checkpoint", done, flush=True)
with torch.inference_mode(): save()
print("done", toks, "tokens", f"{time.time() - t0:.0f}s")
