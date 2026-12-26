"""Checks before any long run.   selftest.py THREADS REQUESTS.jsonl [N]
 1. one question at a time through the written-out head gives the release's padded batch's logits;
 2. the rotated (and padded) float GEMMs reproduce the model; collect mode does not disturb it;
 3. GPTQ beats its starting point on matrices of each kind, from these requests' own statistics."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
m = lq.Laya(int(sys.argv[1])); preps = []
for r in lq.read_rows(sys.argv[2]):
    try: preps.append(lq.prepare(m.tok, m.cfg, r["request"]))
    except ValueError: pass
preps.sort(key=len); preps = preps[::-(-len(preps) // (int(sys.argv[3]) if len(sys.argv) > 3 else 12))]
cat = lambda zs: torch.cat([z.reshape(-1) for z in zs])
with torch.inference_mode():
    want = cat([cat(m.release_logits(p)) for p in preps]); run = lambda: cat([m.logits(q, i, k) for p in preps for _, q, i, k in p])
    dist = lambda z: f"{(z - want).abs().max().item():.2e}"
    print(len(preps), "requests,", sum(len(p) for p in preps), "questions, longest", max(len(x[2]) for p in preps for x in p), "tokens; logits up to", f"{want.abs().max().item():.2f}")
    print("one at a time vs the release's batch:", dist(run())); q, groups = lq.wrap(m); print("off", dist(run()))
    for mode in ("quant", "collect"):         # quant without bits or codes: the rotated float path
        for g in groups.values(): g.mode = mode
        print("rotated float" if mode == "quant" else mode, dist(run()))
    for name in ("L0.attn.Wqkv", "L1.attn.Wo", "L1.mlp.Wi", "L1.mlp.Wo", "H0.in_proj", "H1.linear2"):
        g = groups[q[name].group.name]; g.flush(); c, s, e0, e1 = d1q.gptq(q[name].rotated(), g.H, 8, 0.01)
        print(name, list(c.shape), "hessian rows", g.n, f"output error start {e0:.2e} solved {e1:.2e}")
