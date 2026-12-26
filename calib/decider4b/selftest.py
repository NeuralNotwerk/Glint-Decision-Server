"""Checks before any long run.   selftest.py THREADS REQUESTS.jsonl
 1. continuing each question from the state's cache gives the release's row-per-question answers;
 2. the rotated float GEMM path reproduces the model; collect mode does not disturb it;
 3. GPTQ beats its starting point on one linear from this request's own statistics."""
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
rows = dq.read_rows(sys.argv[2]); pick = [r for r in rows if 2 <= len(r["request"]["questions"]) <= 6 and r["state_chars"] < 3000][:3]
flat = lambda out: [v for p in out[0] for v in p]
with torch.inference_mode():
    dec = dq.Decider(int(sys.argv[1]))
    for r in pick:
        t = time.time(); a = dec.probabilities(r["request"], rows=True); ta = time.time() - t
        t = time.time(); b = dec.probabilities(r["request"]); tb = time.time() - t
        d = max(abs(x - y) for x, y in zip(flat(a), flat(b)))
        print(f"rows vs cached: max |dp| {d:.2e}; {a[2]['expanded_input_tokens']} tokens in {ta:.1f}s ({a[2]['expanded_input_tokens'] / ta:.0f}/s), "
              f"{b[2]['input_tokens']} in {tb:.1f}s ({b[2]['input_tokens'] / tb:.0f}/s)", flush=True)
    r = pick[0]; a = flat(dec.probabilities(r["request"]))
    q, groups = dq.wrap(dec)
    for g in groups.values(): g.mode = "quant"        # no bits, no qweight: rotated float path
    b = flat(dec.probabilities(r["request"]))
    for g in groups.values(): g.mode = "collect"
    c = flat(dec.probabilities(r["request"]))
    for g in groups.values(): g.mode = "off"
    d = flat(dec.probabilities(r["request"]))
    md = lambda x: max(abs(u - v) for u, v in zip(a, x))
    print(f"rotated {md(b):.2e} collect {md(c):.2e} off {md(d):.2e}; linears {len(q)} groups {len(groups)}")
    for gname, lname in (("L0.gdn_in", "L0.linear_attn.in_proj_qkv"), ("L3.attn_out", "L3.self_attn.o_proj"), ("L5.ffn_mid", "L5.mlp.down_proj")):
        if gname not in groups: continue          # a model of fewer layers (tiny.py)
        g = groups[gname]; g.flush(); ql = q[lname]; W = d1q.rotate_weight(ql.lin.weight, g.s); t = time.time()
        codes, scale, e0, e1 = d1q.gptq(W, g.H, 8, 0.01)
        print(lname, "hessian rows", g.n, "gptq rel output err start", f"{e0:.3e}", "after", f"{e1:.3e}", "codes", codes.min().item(), codes.max().item(),
              "alpha", d1q.best_alpha(torch.cat(g.samples), 8), f"{time.time() - t:.0f}s", flush=True)
