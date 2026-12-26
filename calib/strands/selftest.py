"""Checks before any long run.   selftest.py THREADS REQUESTS.jsonl [N=3]
 1. the merged model gives the answers of the release with its adapter applied at run time;
 2. continuing each question from the state's cache gives the row-per-question answers;
 3. the rotated float GEMM path reproduces the model, and collecting statistics does not disturb it."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
rows = dq.read_rows(sys.argv[2])[:int(sys.argv[3]) if len(sys.argv) > 3 else 3]; threads = int(sys.argv[1])
def run(dec, **k): return [v for r in rows for p in dec.probabilities(r["request"], **k)[0] for v in p]
far = lambda a, b: max(abs(x - y) for x, y in zip(a, b, strict=True))
with torch.inference_mode():
    dec = dq.Decider(threads, merge=False); release = run(dec, rows=True); del dec
    dec = dq.Decider(threads); full = run(dec, rows=True); cached = run(dec)
    print(f"{len(rows)} requests, {len(full)} option probabilities"); print(f"merged vs adapter at run time: max |dp| {far(full, release):.2e}"); print(f"cached state vs rows:          max |dp| {far(cached, full):.2e}")
    q, groups = dq.wrap(dec)
    for mode in ("collect", "rotated"):
        for g in groups.values(): g.mode = "quant" if mode == "rotated" else mode
        if mode == "rotated":            # a weight in the rotated basis and no bits: x' W'^T in float. Without a weight QLinear runs the original
            for ql in q.values(): ql.qweight = d1q.rotate_weight(ql.lin.weight, ql.group.s); ql.lin = None
        print(f"{mode:8s} max |dp| {far(run(dec), cached):.2e}")
print("linears", len(q), "groups", len(groups))
