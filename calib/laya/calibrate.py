"""One pass of the calibration set through the float model: per GEMM input the Hessian of its rotated rows and sample
rows. Writes $LQ_WORK/stats/.   calibrate.py THREADS REQUESTS.jsonl [TOKEN_BUDGET]

Requests are taken in the file's order after sorting by a hash of their id, until TOKEN_BUDGET tokens (0: all), then
run. A checkpoint every 10 minutes; started again with the same arguments it continues. meta.json says "complete"
only after the last request, and build.py refuses statistics that are not."""
import sys, os, time, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
S = os.path.join(lq.WORK, "stats"); os.makedirs(S, exist_ok=True); budget = int(sys.argv[3]) if len(sys.argv) > 3 else 0
m = lq.Laya(int(sys.argv[1])); q, groups = lq.wrap(m); torch.manual_seed(0); work, total, refused = [], 0, 0
for r in sorted(lq.read_rows(sys.argv[2]), key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest()):
    try: p = lq.prepare(m.tok, m.cfg, r["request"])
    except ValueError: refused += 1; continue
    n = sum(len(x[2]) for x in p)
    if budget and total + n > budget: continue
    work.append((r["id"], p, n)); total += n
key = hashlib.sha1(json.dumps([lq.REV, [w[0] for w in work]]).encode()).hexdigest(); meta_path = os.path.join(S, "meta.json"); start = toks = 0
if os.path.exists(meta_path):
    old = json.load(open(meta_path))
    if old["pass"] == key and not old["complete"]:
        start, toks = old["done"], old["tokens"]; st = torch.load(os.path.join(S, "stats.pt"))
        for n, g in groups.items(): g.H, g.n, g.samples = st[n]["H"], st[n]["n"], [st[n]["samples"]]
    else: os.remove(meta_path)
@torch.inference_mode()
def save(done):
    st = {}
    for n, g in groups.items(): g.flush(); g.samples = [torch.cat(g.samples)]; st[n] = {"H": g.H, "n": g.n, "samples": g.samples[0]}
    torch.save(st, os.path.join(S, "stats.pt.tmp")); os.replace(os.path.join(S, "stats.pt.tmp"), os.path.join(S, "stats.pt"))
    json.dump({"pass": key, "done": done, "complete": done == len(work), "requests": len(work), "refused": refused, "tokens": toks,
               "source": f"{lq.REPO}@{lq.REV}"}, open(meta_path, "w"), indent=1)
for g in groups.values(): g.mode = "collect"
print(f"{len(work)} requests, {total} tokens, {refused} refused", flush=True); t0 = last = time.time(); t_toks = toks
with torch.inference_mode():
    for i, (_, p, n) in enumerate(work[start:], start):
        for _, qq, ids, markers in p: m.logits(qq, ids, markers)
        toks += n; el = time.time() - t0
        if i % 10 == 0: print(f"calib {toks}/{total} tokens {el:.0f}s, {(total - toks) * el / max(toks - t_toks, 1):.0f}s left", flush=True)
        if time.time() - last > 600: save(i + 1); last = time.time()
save(len(work)); print("done", toks, "tokens", f"{time.time() - t0:.0f}s")
