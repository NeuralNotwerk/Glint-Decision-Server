"""Answers of the E4M3 build on a request set (CPU; the float linears run with weight = scale[row] * e4m3(byte)).

  eval_fp8.py THREADS REQUESTS.jsonl [NAME]     -> /work/out/<requests stem>.<NAME or e4m3>.jsonl"""
import sys, os, torch; sys.path.insert(0, "/work/scripts"); import d1q, fp8
threads, src = int(sys.argv[1]), sys.argv[2]; name = sys.argv[3] if len(sys.argv) > 3 else "e4m3"
stem = os.path.basename(src).rsplit(".", 1)[0]
m = d1q.load(threads); q, groups = d1q.wrap(m); rows = d1q.read_rows(src)
with torch.no_grad():
    for ql in q.values():
        c = torch.load(f"/work/builds/cache/{ql.name}.e4m3.pt")
        w = (fp8.decode(c["codes"]) * c["scale"].double()[:, None]).float()
        assert w.shape == ql.lin.weight.shape and torch.isfinite(w).all(), ql.name
        ql.lin.weight.copy_(w)
for g in groups.values(): g.mode = "off"       # QLinear then calls the float linear, which now holds the E4M3 weight
d1q.answer_all(m, rows, f"/work/out/{stem}.{name}.jsonl", log=name)
print("done", name, flush=True)
