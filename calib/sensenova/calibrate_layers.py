"""The statistics of calibrate.py with little memory: every sequence through one layer, then the next layer.

  DQ_STREAM=1 calibrate_layers.py THREADS REQUESTS.jsonl
Same files, same meta.json, same float32 arithmetic (the release's own forward runs; only which layer does its work
changes), so build.py and pack.py do not care which of the two ran. Which rows are drawn from a sequence differs, since the
random numbers are drawn in another order. The hidden states of all sequences lie in two mapped files under
$DQ_WORK/hidden (each 10 KiB a token at width 2,560); memory is one layer, its Hessians and one sequence. Continues after the
last finished layer.

DQ_DEVICE=cuda runs the layer there and keeps the hidden states there too: minutes in place of hours, so it does not
continue but starts again. It draws the very rows calibrate.py draws, so its statistics can be compared with a CPU pass.
"""
import sys, os, time, json, hashlib, resource, shutil, torch
from torch.utils._pytree import tree_map
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src = int(sys.argv[1]), sys.argv[2]; S = os.path.join(dq.WORK, "stats"); HID = os.path.join(dq.WORK, "hidden")
assert dq.STREAM, "DQ_STREAM=1 is what this is for"
dec = dq.SenseNova(threads); q, groups = dq.wrap(dec); widen, drop = dq.stream(dec, hooks=False); layers = dec.model.model.language_model.layers
rows = dq.read_rows(src); rows.sort(key=lambda r: len(str(r["request"].get("state", "")))); digest = hashlib.sha256(open(src, "rb").read()).hexdigest()
seqs, used, refused = [], 0, 0
for r in rows:
    try: e = dec.passes(r["request"])
    except (ValueError, TypeError): refused += 1; continue
    used += 1; seqs += e
start = [0]
for n, _ in seqs: start.append(start[-1] + n)
toks, width = start[-1], dec.model.model.config.text_config.hidden_size; state = f"{HID}/state.json"; first = 0; gen = f"layers-{time.time_ns()}"
os.makedirs(HID, exist_ok=True); os.makedirs(S, exist_ok=True)
if os.path.exists(state) and not dq.DEVICE:
    st = json.load(open(state)); assert (st["request_sha256"], st["tokens"]) == (digest, toks), f"{HID} is of another request set: remove it"
    first, gen = st["layers_done"], st["generation"]; print(f"continuing after {first} layers", flush=True)
elif os.path.exists(f"{S}/meta.json"):       # nothing may solve or pack from the pass this one replaces
    old = json.load(open(f"{S}/meta.json")); old["complete"] = False; old["superseded"] = True; json.dump(old, open(f"{S}/meta.json.tmp", "w"), indent=1); os.replace(f"{S}/meta.json.tmp", f"{S}/meta.json")
out = os.path.join(S, gen); os.makedirs(out, exist_ok=True)
def mapped(k):
    if dq.DEVICE: return torch.empty(toks, width, device=dq.DEVICE)
    path = f"{HID}/h{k}.bin"
    if not os.path.exists(path): open(path, "wb").close(); os.truncate(path, 4 * toks * width)
    return torch.from_file(path, shared=True, size=toks * width, dtype=torch.float32).view(toks, width)
hidden = [mapped(0), mapped(1)]; now = [0, 0, 0]                   # layer i reads hidden[i % 2] and writes the other
def only(i, layer, real):
    """A layer's forward in the release's own loop: the one being measured does its work on the kept states, the others pass on."""
    def forward(x, *a, **k):
        if i != now[0]: return x
        n = now[1]; at = slice(start[n], start[n + 1]); h = x if i == 0 else hidden[i % 2][at].clone()[None]
        if dq.DEVICE: h = h.to(dq.DEVICE); a, k = tree_map(to, (a, k))
        assert x.shape == (1, start[n + 1] - start[n], width), "one whole sequence at a time, without padding"
        y = real(h, *a, **k); hidden[(i + 1) % 2][at] = (y[0] if isinstance(y, tuple) else y)[0]; now[2] += 1
        return x if dq.DEVICE else y                       # what the last layer gives goes to the read-out, whose result nobody reads
    return forward
to = lambda t: t.to(dq.DEVICE) if isinstance(t, torch.Tensor) else t
def drawing():
    """collect() of every group with calibrate.py's draws: it goes through all layers of a sequence before the next one."""
    torch.manual_seed(0); draws = []
    order = [[n for n in groups if n.split(".")[0] == f"L{i}"] for i in range(len(layers))]
    order = [sorted(o, key=lambda n: ("_in" not in n) + 2 * n.split(".")[1].startswith("ffn")) for o in order]     # as a layer runs them
    for n, _ in seqs:
        d = {}
        for o in order:
            for name in o: d[name] = (torch.randperm(n)[:256].int() if n > 256 else torch.arange(n).int(), torch.randint(0, min(n, 256), (6,)))
        draws.append(d)
    def collect(g, x):
        rows = x.reshape(-1, g.d); idx, pick = draws[now[1]][g.name]; assert rows.shape[0] == seqs[now[1]][0]
        assert called[-1:] != [g.name]; called.append(g.name)
        r = dq.d1q.rotate(rows[idx.long().to(rows.device)].float(), g.s); g.buf.append(r); g.nbuf += len(r); g.samples.append(r[pick.to(r.device)].half().cpu())
        if g.nbuf >= 2048: flush(g)
    def flush(g):                                          # products of 2,048 rows in float32, their sum in float64
        if g.H is None: g.H = torch.zeros(g.d, g.d, dtype=torch.float64, device=dq.DEVICE)
        if g.buf: r = torch.cat(g.buf); g.H += r.T @ r; g.n += len(r); g.buf, g.nbuf = [], 0
    for g in groups.values(): g.s = g.s.to(dq.DEVICE); g.collect = lambda x, g=g: collect(g, x); g.flush = lambda g=g: flush(g)
    return order
called = []; order = drawing() if dq.DEVICE else None
for i, l in enumerate(layers): l.forward = only(i, l, l.forward)
t0 = time.time(); meta_groups = json.load(open(state))["groups"] if first else {}
with torch.inference_mode():
    for i in range(first, len(layers)):
        torch.manual_seed(i); mine = {n: g for n, g in groups.items() if n.split(".")[0] == f"L{i}"}
        for g in mine.values(): g.mode = "collect"
        widen(layers[i])
        for n, (_, run) in enumerate(seqs):
            now[:] = [i, n, 0]
            for g in mine.values(): g._seen = g._last = None
            called.clear(); run(); assert now[2] == 1, f"layer {i} ran {now[2]} times in one pass"
            assert not order or called == order[i], called
        drop(layers[i])
        for name, g in mine.items():
            g.flush(); samples = torch.cat(g.samples); torch.save({"H": g.H.float().cpu(), "n": g.n, "samples": samples}, f"{out}/{name}.pt")
            meta_groups[name] = {"d": g.d, "hessian_rows": g.n, "sample_rows": len(samples)}; g.mode, g.H, g.samples, g.buf = "off", None, [], []
        if not dq.DEVICE:
          with open(state + ".tmp", "w") as f: json.dump({"request_sha256": digest, "tokens": toks, "layers_done": i + 1, "generation": gen, "groups": meta_groups}, f)
          os.replace(state + ".tmp", state)
        el = time.time() - t0
        print(f"layer {i + 1}/{len(layers)} {toks} tokens {el:.0f}s, {el / (i + 1 - first) * (len(layers) - i - 1):.0f}s left, peak_rss_gb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
assert set(meta_groups) == set(groups)
meta = {"requests_done": len(rows), "complete": True, "requests_used": used, "requests_refused": refused, "tokens": toks, "source": f"{dq.REPO}@{dq.REV}",
        "request_sha256": digest, "generation": gen, "by_layer": True, **({"device": dq.DEVICE} if dq.DEVICE else {}), "groups": meta_groups}
json.dump(meta, open(f"{S}/meta.json.tmp", "w"), indent=1); os.replace(f"{S}/meta.json.tmp", f"{S}/meta.json")
for old in os.listdir(S):
    if old != gen and os.path.isdir(f"{S}/{old}"): shutil.rmtree(f"{S}/{old}")
if not os.environ.get("DQ_KEEP_HIDDEN"): shutil.rmtree(HID)      # kept for a test against the whole forward
print("done", toks, "tokens", used, "requests", refused, "refused", f"{time.time() - t0:.0f}s")
