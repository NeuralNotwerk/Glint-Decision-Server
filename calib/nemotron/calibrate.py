"""One pass of the calibration set through the full-precision model, a layer at a time: for every GEMM input, the
Hessian of the rotated activations (for GPTQ) and sample rows (for the activation step search). Writes
$DQ_WORK/stats/L<i>.<input>.pt, layer by layer.

  calibrate.py THREADS REQUESTS.jsonl

Every sequence of every request goes through layer 0 before layer 1 starts, so all their hidden states are in memory
together: 16 KB a token for the 8B model (600,000 tokens: 10 GB), and the state is repeated in front of each question.
DQ_MAX_TOKENS (default 600000) refuses a larger set by its size, before anything is loaded: give a smaller set, or
raise it with the memory at hand. Statistics take 1.1 GB of disk a layer, 36 GB in all, most of it the feed-forward
middle (14,336 wide); build.py --drop removes a layer's once it is solved. After a layer the hidden states go to
$DQ_WORK/stats/hidden.pt (DQ_STREAM=1 keeps them in a mapped file meanwhile, for the same statistics): started again with the same requests, the pass continues at the next layer."""
import sys, os, json, time, hashlib, resource, torch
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
path, key = f"{S}/hidden.pt", hashlib.sha256(json.dumps([dq.REV, seqs]).encode()).hexdigest(); first, hidden = 0, None
if os.path.exists(path) and os.path.exists(f"{S}/meta.json"):
    old, c = json.load(open(f"{S}/meta.json")), torch.load(path, mmap=dq.STREAM)
    if c["key"] == key and old["layers"] >= c["layer"]:
        first, hidden = c["layer"], c["hidden"]; torch.set_rng_state(c["rng"]); meta["layers"] = first
        meta["groups"] = {n: g for n, g in old["groups"].items() if int(n[1:].split(".")[0]) < first}; print("continuing at layer", first, flush=True)
    del c
save_meta(); L = dec.config.num_hidden_layers
def keep(i, hs):
    if i + 1 < L: torch.save({"key": key, "layer": i + 1, "hidden": hs, "rng": torch.get_rng_state()}, path + ".tmp"); os.replace(path + ".tmp", path)
def wrap(i, layer):
    q, groups = dq.wrap_layer(i, layer)
    for g in groups.values(): g.mode = "collect"
    def after():
        for name, g in groups.items():
            g.flush(); torch.save({"H": g.H.float().cpu(), "n": g.n, "samples": torch.cat(g.samples)}, f"{S}/{name}.pt.tmp"); os.replace(f"{S}/{name}.pt.tmp", f"{S}/{name}.pt")
            meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}; g.H = None
        meta["layers"] = i + 1; save_meta()
        el = time.time() - t0
        print(f"calib layer {i} {tokens * (i + 1)}/{tokens * L} token-layers {el:.0f}s, {el * (L - i - 1) / (i + 1 - first):.0f}s left, peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
    did = [0]
    def before(k):
        dq.fresh(groups)
        if time.time() - t0 - said[0] > 120: said[0] = time.time() - t0; print(f"  layer {i}: {did[0]}/{tokens} tokens {said[0]:.0f}s", flush=True)
        did[0] += len(seqs[k])
    return before, after
said = [0.0]; dec.watch = keep
with torch.inference_mode(): dec.run(seqs, wrap, first, hidden)
meta["complete"] = True; save_meta()
if os.path.exists(path): os.remove(path)
print("done", tokens, "tokens", f"{time.time() - t0:.0f}s")
