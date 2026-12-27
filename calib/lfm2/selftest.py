"""Checks before any long run.   selftest.py THREADS REQUESTS.jsonl [LAYER ...]     (LAYER: GPTQ is tried on it)
 1. the release's tree pass gives what one chain per question gives (what `gds` relies on for either way of running);
 2. the rotated float GEMM path reproduces the model; collect mode does not disturb it;
 3. GPTQ beats its starting point on one linear from these requests' own statistics."""
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
rows = lq.read_rows(sys.argv[2]); flat = lambda ps: [v for p in ps for v in p]; md = lambda a, b: max(abs(x - y) for x, y in zip(a, b))
pick = sorted((r for r in rows if len(r["request"]["questions"]) > 1), key=lambda r: len(str(r)))[:3]
with torch.inference_mode():
    dec = lq.Decider(int(sys.argv[1])); m = dec.model
    for r in pick:
        rec = lq.Recorder({"text_config": {"vocab_size": m.config.text_config.vocab_size}, "model_type": "lfm2_vl"})
        qs = list(lq.questions_of(r["request"]).values()); run = lq.release("runner").SystemOne(model=rec, tokenizer=dec.tok, device="cpu")
        run.run([(r["request"].get("state"), qs, ())]); trunk, branches = rec.calls[0]
        t = time.time(); tree = flat(dec.probabilities(r["request"])[0]); dt = time.time() - t
        chain = [v for q, b in zip(qs, branches) for v in dec.runner._readout(q, m(input_ids=torch.tensor([trunk + b]), logits_to_keep=1).logits[0, -1].float())]
        print(f"tree vs one chain per question: max |dp| {md(tree, chain):.2e}; {len(trunk)} + {[len(b) for b in branches]} tokens, tree {dt:.1f}s", flush=True)
    a = flat(dec.probabilities(pick[0]["request"])[0]); q, groups = lq.wrap(dec); out = []
    for mode in ("rotated", "collect", "off"):        # any mode but off, collect and an empty quant runs rotate(x) @ rotate(w)
        for g in groups.values(): g.mode = mode
        out.append(f"{mode} {md(a, flat(dec.probabilities(pick[0]['request'])[0])):.2e}")
    print("rotated float path / collecting / off:", "  ".join(out), f"; linears {len(q)} inputs {len(groups)}", flush=True)
    for i in sys.argv[3:]:
        for ql in [x for x in q.values() if x.name.startswith(f"L{i}.")]:
            g = ql.group; g.flush(); codes, scale, e0, e1 = lq.gptq(d1q.rotate_weight(ql.lin.weight, g.s), g.H, 8, 0.01)
            print(ql.name, "rows", g.n, f"gptq relative output error {e0:.3e} -> {e1:.3e}", flush=True)
