"""Golden vectors for a GPU runner: one real request through a build on CPU. Per weight GEMM: the input
row codes and steps, and the exact int32 dot products `acc`, which a kernel must reproduce bit for bit from `codes`
and the container's weight codes. A float build has the output `y` instead, met within a tolerance (formats.golden).   golden.py CONFIG_NAME REQUEST_INDEX_IN_DEV"""
import sys, re, json, torch; import d1q, formats
from safetensors.torch import save_file, load_file
name, idx = sys.argv[1], int(sys.argv[2]); cfg = json.load(open(f"{d1q.WORK}/configs_final.json"))[name]
m = d1q.load(d1q.THREADS); q, groups = d1q.wrap(m); r = d1q.read_rows(f"{d1q.WORK}/dev.jsonl")[idx]; T = {}
for ql in q.values():
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, ql.group.name): w, a = wa
    formats.install(ql, w, a, torch.load(f"{d1q.WORK}/builds/cache/{ql.name}.w{w}a{a}.pt"), keep=True)
    def fwd(x, ql=ql):
        y, kept = formats.golden(ql.group, x, ql.solved); T.update({f"{ql.name}.{k}": v for k, v in kept.items()}); return y
    ql.forward = fwd
with torch.inference_mode(): out = m.system_one(r["request"]["state"], r["request"]["questions"])
save_file(T, f"{d1q.WORK}/builds/golden.{name}.safetensors", metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"], default=float), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], json.dumps(out["answers"], default=float)[:300])
