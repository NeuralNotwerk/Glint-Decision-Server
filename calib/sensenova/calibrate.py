"""One pass of calibration requests through the release's float32 model.

  calibrate.py THREADS REQUESTS.jsonl [START]
Writes per-GEMM-input Hessians and sample rows under $DQ_WORK/stats.
DQ_STREAM=1 needs less memory (dq.py, `stream`).

Each checkpoint is a complete generation directory. `meta.json` is replaced
only after that directory is complete, so an interrupted write cannot pair old
metadata with a mixture of old and new group files.
"""
import sys, os, time, json, resource, torch, hashlib, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
S = os.path.join(dq.WORK, "stats"); os.makedirs(S, exist_ok=True)
dec = dq.SenseNova(threads); q, groups = dq.wrap(dec); dq.stream(dec)
for g in groups.values(): g.mode = "collect"
rows = dq.read_rows(src); rows.sort(key=lambda r: len(str(r["request"].get("state", ""))))
request_sha256 = hashlib.sha256(open(src, "rb").read()).hexdigest()
torch.manual_seed(0); t0 = time.time(); toks = used = refused = 0
if not start and os.path.exists(f"{S}/meta.json"):
    # a new pass: the old pass is no longer what this folder holds, so nothing may solve or pack from it
    old = json.load(open(f"{S}/meta.json")); old["complete"] = False; old["superseded"] = True
    with open(f"{S}/meta.json.tmp", "w") as f: json.dump(old, f, indent=1)
    os.replace(f"{S}/meta.json.tmp", f"{S}/meta.json")
if start:
    start_meta = json.load(open(f"{S}/meta.json"))
    assert start_meta["requests_done"] == start, start_meta["requests_done"]
    assert start_meta.get("request_sha256", request_sha256) == request_sha256, "request file changed since checkpoint"
    toks, used, refused = start_meta["tokens"], start_meta["requests_used"], start_meta["requests_refused"]
    assert set(start_meta["groups"]) == set(groups), "checkpoint groups do not match this model"
    base = os.path.join(S, start_meta["generation"]) if start_meta.get("generation") else S
    for name, g in groups.items():
        st = torch.load(os.path.join(base, f"{name}.pt"))
        assert st["n"] == start_meta["groups"][name]["hessian_rows"], name
        g.H, g.n, g.samples = st["H"].clone(), st["n"], [st["samples"]]
    if "rng_state" in start_meta:
        torch.set_rng_state(torch.tensor(start_meta["rng_state"], dtype=torch.uint8))
def save(done):
    generation = f"checkpoint-{done}-{time.time_ns()}"
    tmp = os.path.join(S, f".{generation}.tmp")
    if os.path.exists(tmp): shutil.rmtree(tmp)
    os.makedirs(tmp)
    meta = {"requests_done": done, "complete": done == len(rows), "requests_used": used, "requests_refused": refused, "tokens": toks,
            "source": f"{dq.REPO}@{dq.REV}", "request_sha256": request_sha256, "generation": generation,
            "rng_state": torch.get_rng_state().tolist(), "groups": {}}
    for name, g in groups.items():
        g.flush()
        samples = torch.cat(g.samples) if g.samples else torch.empty(0)
        torch.save({"H": g.H, "n": g.n, "samples": samples}, os.path.join(tmp, f"{name}.pt"))
        meta["groups"][name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": sum(len(s) for s in g.samples)}
    with open(os.path.join(tmp, "meta.json"), "w") as f: json.dump(meta, f, indent=1)
    final = os.path.join(S, generation)
    os.replace(tmp, final)
    meta_tmp = os.path.join(S, "meta.json.tmp")
    with open(meta_tmp, "w") as f: json.dump(meta, f, indent=1)
    os.replace(meta_tmp, os.path.join(S, "meta.json"))
    # The old generation remains until the new manifest is published. After
    # that, only the current generation is needed for resume.
    for old in os.listdir(S):
        if old.startswith("checkpoint-") and old != generation:
            shutil.rmtree(os.path.join(S, old))
last_save = t0
size = [r.get("tokens") or len(str(r["request"])) // 4 for r in rows]        # for the time left only
with torch.inference_mode():
    for i, r in enumerate(rows):
        if i < start: continue
        print(f"start {i + 1}/{len(rows)} {r.get('id', i)} {time.time() - t0:.0f}s", flush=True)
        try:
            encoded = list(dec.proc.encode(r["request"]))
            print(f"questions {i + 1}/{len(rows)} {len(encoded)} sequences {sum(q.inputs['input_ids'].numel() for _, q in encoded)} tokens", flush=True)
            _, usage = dec.probabilities(r["request"]); toks += usage["input_tokens"]; used += 1
        except (ValueError, TypeError):
            refused += 1
        el = time.time() - t0
        print(f"calib {i + 1}/{len(rows)} {el:.0f}s, {el * sum(size[i + 1:]) / sum(size[start:i + 1]):.0f}s left, tokens {toks}/{sum(size)} refused {refused} peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
        if time.time() - last_save >= 600:
            save(i + 1); last_save = time.time(); print("checkpoint", i + 1, flush=True)
    save(len(rows))
print("done", toks, "tokens", used, "requests", refused, "refused", f"{time.time() - t0:.0f}s")
