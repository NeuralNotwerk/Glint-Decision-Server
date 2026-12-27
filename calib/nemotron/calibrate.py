"""One pass of the calibration set through the full-precision model, a layer at a time: for every GEMM input, the
Hessian of the rotated activations (for GPTQ) and sample rows (for the activation step search). Writes
$DQ_WORK/stats/L<i>.<input>.pt, layer by layer.

  calibrate.py THREADS REQUESTS.jsonl

Every sequence of every request goes through layer 0 before layer 1 starts, so all their hidden states are in memory
together: 16 KB a token for the 8B model (600,000 tokens: 10 GB), and the state is repeated in front of each question.
DQ_MAX_TOKENS (default 600000) refuses a larger set by its size, before anything is loaded: give a smaller set, or
raise it with the memory at hand. Statistics take 1.1 GB of disk a layer, 36 GB in all, most of it the feed-forward
middle (14,336 wide); build.py --drop removes a layer's once it is solved."""
import sys, os, json, time, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True)
dec = dq.Decider(threads); torch.manual_seed(0); t0 = time.time(); seqs, used, refused = [], 0, 0
for r in dq.read_rows(src):
    try: batches = dq.prepare(dec.tok, dec.cfg, r["request"], dec.config.max_position_embeddings)
    except ValueError: refused += 1; continue
    used += 1; seqs += [b.model_inputs["input_ids"][0].tolist() for b in batches]
tokens = sum(map(len, seqs)); limit = int(os.environ.get("DQ_MAX_TOKENS", "600000"))
print(f"{used} requests, {refused} refused, {len(seqs)} sequences, {tokens} tokens", flush=True)
if tokens > limit: sys.exit(f"{tokens} tokens are more than DQ_MAX_TOKENS={limit}")
meta = {"requests_used": used, "requests_refused": refused, "sequences": len(seqs), "tokens": tokens, "source": f"{dq.REPO}@{dq.REV}", "complete": False, "layers": 0, "groups": {}}
def save_meta():
    json.dump(meta, open(f"{S}/meta.json.tmp", "w"), indent=1); os.replace(f"{S}/meta.json.tmp", f"{S}/meta.json")
save_meta()
def wrap(i, layer):
    q, groups = dq.wrap_layer(i, layer)
    for g in groups.values(): g.mode = "collect"
    def after():
        for name, g in groups.items():
            g.flush(); torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples)}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
            meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}; g.H = None
        meta["layers"] = i + 1; save_meta()
        print(f"calib layer {i} {time.time() - t0:.0f}s peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
    return (lambda k: dq.fresh(groups)), after
with torch.inference_mode(): dec.run(seqs, wrap)
meta["complete"] = True; save_meta(); print("done", tokens, "tokens", f"{time.time() - t0:.0f}s")
