"""Checks of the adapter before any long run.   selftest.py THREADS REQUESTS.jsonl
 1. one sequence at a time gives the answers of the release's own `Decider.decide`;
 2. the rotated float GEMM path reproduces the model, and collecting statistics does not disturb it;
 3. GPTQ beats its starting point on linears of this request's own statistics."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
dec = dq.Deciding(int(sys.argv[1])); rows = dq.read_rows(sys.argv[2])[:3]
flat = lambda answers: [v for a in answers.values() for v in ([a["noul"]] if a["type"] == "noul" else a["probabilities"].values())]
worst = lambda a, b: max(abs(u - v) for u, v in zip(a, b, strict=True))
with torch.inference_mode():
    for r in rows:
        a = flat(dec.answer(r["request"])["answers"]); b = flat(dec.dec.decide(r["request"])["answers"])
        print(f"{r['id']}: against decide() (padded batches), largest difference {worst(a, b):.2e} over {len(a)}", flush=True)
    r = rows[-1]["request"]; a = flat(dec.answer(r)["answers"]); q, groups = dq.wrap(dec); got = {}
    for mode in ("quant", "collect", "off"):                                     # quant without bits: rotated, in float
        for g in groups.values(): g.mode = mode
        for ql in q.values(): ql.qweight = d1q.rotate_weight(ql.lin.weight, ql.group.s) if mode == "quant" else None
        got[mode] = worst(a, flat(dec.answer(r)["answers"]))
    print("rotated %(quant).2e collecting %(collect).2e off %(off).2e" % got, len(q), "linears", len(groups), "inputs")
    for lname in ("L0.linear_attn.in_proj_qkv", "L3.self_attn.o_proj", "L3.mlp.down_proj"):
        if lname not in q: continue
        ql = q[lname]; g = ql.group; g.flush(); codes, scale, e0, e1 = dq.gptq(d1q.rotate_weight(ql.lin.weight, g.s), g.H, 8, 0.01)
        print(lname, "rows", g.n, f"output error at the start {e0:.3e}, solved {e1:.3e}", "alpha", dq.best_alpha(torch.cat(g.samples), 8))
