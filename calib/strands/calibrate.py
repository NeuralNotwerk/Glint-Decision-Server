"""One pass of the calibration set through the merged full-precision model: for every GEMM input, the Hessian of the
rotated activations (for GPTQ) and sample rows (for the activation step search).

  calibrate.py THREADS REQUESTS.jsonl [resume]        CHECKPOINT_SECONDS (default 600) between checkpoints

Writes $DQ_WORK/stats/<generation>/ and then stats/meta.json, which names it: a checkpoint is complete or not there.
A new pass marks the old one superseded, so nothing solves or packs from statistics that are being replaced."""
import sys, os, time, json, resource, hashlib, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; resume = sys.argv[3:] == ["resume"]; every = float(os.environ.get("CHECKPOINT_SECONDS", 600))
S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True); M = os.path.join(S, "meta.json")
def write(path, obj):
    with open(path + ".tmp", "w") as f: json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)
assert not dq.EQ, "statistics are of the release's own weights; dq.eq_stats turns them into an equalised model's"
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
for g in groups.values(): g.mode = "collect"
rows = dq.read_rows(src); rows.sort(key=lambda r: -len(json.dumps(r["request"])))      # longest first: memory trouble shows at once
sha = hashlib.sha256(open(src, "rb").read()).hexdigest(); source = f"{dq.REPO}@{dq.REV}"
torch.manual_seed(0); start = toks = used = refused = 0
if resume:
    meta = json.load(open(M)); assert not meta.get("superseded") and meta["request_sha256"] == sha and meta["source"] == source, "the checkpoint is of another pass"
    start, toks, used, refused = meta["requests_done"], meta["tokens"], meta["requests_used"], meta["requests_refused"]
    assert set(meta["groups"]) == set(groups)
    for name, g in groups.items():
        st = torch.load(os.path.join(S, meta["generation"], f"{name}.pt")); assert st["n"] == meta["groups"][name]["hessian_rows"], name
        g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
    torch.set_rng_state(torch.tensor(meta["rng_state"], dtype=torch.uint8))
elif os.path.exists(M):
    old = json.load(open(M)); old.update(complete=False, superseded=True); write(M, old)
def save(done):
    gen = f"pass-{done}-{time.time_ns()}"; tmp = os.path.join(S, f".{gen}.tmp"); os.makedirs(tmp)
    meta = {"requests_done": done, "complete": done == len(rows), "requests_used": used, "requests_refused": refused, "tokens": toks, "source": source,
            "request_sha256": sha, "generation": gen, "rng_state": torch.get_rng_state().tolist(), "groups": {}}
    for name, g in groups.items():
        g.flush(); torch.save({"H": g.H, "n": g.n, "samples": torch.cat(g.samples)}, os.path.join(tmp, f"{name}.pt"))
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    os.replace(tmp, os.path.join(S, gen)); write(M, meta)
    for old in os.listdir(S):
        if old.startswith("pass-") and old != gen: shutil.rmtree(os.path.join(S, old))
total = 0
for r in rows:
    try: st, qs, _, _ = dq.prepare(dec.tok, r["request"], dec.config.max_length); total += len(st) + sum(map(len, qs))
    except ValueError: pass
t0 = last = time.time(); toks0 = toks
with torch.inference_mode():
    for i, r in enumerate(rows):
        if i < start: continue
        try: toks += dec.probabilities(r["request"])[2]["input_tokens"]; used += 1
        except ValueError: refused += 1          # what the release refuses (a prompt over its window)
        dt = time.time() - t0; rate = (toks - toks0) / max(dt, 1e-9)
        if i % 10 == 0 or i + 1 == len(rows): print(f"calib {i + 1}/{len(rows)} requests, {toks}/{total} tokens, {rate:.0f}/s, {(total - toks) / max(rate, 1e-9) / 60:.0f} min left, refused {refused}, peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if time.time() - last >= every and i + 1 < len(rows): save(i + 1); last = time.time(); print("checkpoint", i + 1, flush=True)
    save(len(rows))
print("done", toks, "tokens", used, "requests", refused, "refused", f"{time.time() - t0:.0f}s")
