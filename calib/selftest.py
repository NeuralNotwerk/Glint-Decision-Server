"""Checks before any long run: the rotated float GEMM reproduces the model, and GPTQ beats its starting point.
Wrap BEFORE the first forward: the release's engine changes the module tree on its first call."""
import sys, torch, json; sys.path.insert(0, "/work/scripts"); import d1q
rows = d1q.read_rows("/work/calib.jsonl"); rows.sort(key=lambda r: r["state_chars"]); r = rows[5]
run = lambda m: m.system_one(r["request"]["state"], r["request"]["questions"])["answers"]
with torch.inference_mode():
    m = d1q.load(int(sys.argv[1])); a = run(m); del m
    m = d1q.load(int(sys.argv[1])); q, groups = d1q.wrap(m)
    for g in groups.values(): g.mode = "quant"      # no bits, no qweight: rotated float path
    b = run(m)
    for g in groups.values(): g.mode = "collect"; g._last = None
    c = run(m)
    for g in groups.values(): g.mode = "off"; g._last = None
    d = run(m)
    k = next(iter(a)); f = lambda z: z[k].get("noul", z[k].get("confidence"))
    print("float", f(a), "rotated", f(b), "collect", f(c), "off", f(d), "linears", len(q), "groups", len(groups))
    g = groups["L2.attn_in"]; ql = q["L2.self_attn.q_proj"]; print("hessian rows", g.n, "samples", sum(len(s) for s in g.samples))
    W = d1q.rotate_weight(ql.lin.weight, g.s)
    for bits in (4, 8):
        codes, scale, e0, e1 = d1q.gptq(W, g.H, bits, 0.01)
        print(bits, "bit gptq: rel output err start", e0, "after", e1, "codes range", codes.min().item(), codes.max().item())
        print("  alpha", d1q.best_alpha(torch.cat(g.samples), bits))
