"""Golden vectors for one real request through an integer build on CPU.

  golden.py CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID
Saves each GEMM input, codes, steps and exact int32 sums under $DQ_WORK/builds.
"""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, formats
from safetensors.torch import save_file
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
r = next(x for x in dq.read_rows(sys.argv[3]) if x["id"] == sys.argv[4])
dec = dq.SenseNova(8); q, groups = dq.wrap(dec); dq.install(q, groups, cfg, exact=True); dq.stream(dec); arch = dec.model.model.config.text_config.to_dict(); P = {}
for ql in q.values():
    def fwd(x, ql=ql):
        y, kept = formats.golden(ql.group, x, ql.solved)
        for cname, rows in dq.container_linears(ql.name, y.shape[-1], arch):
            for k, v in kept.items(): P.setdefault(f"{cname}.{k}", []).append(v[:, rows] if rows is not None and k in ("acc", "y") else v)
        return y
    ql.forward = fwd
with torch.inference_mode(): out = dec.answer(r["request"])
T = {k: torch.cat(v).contiguous() for k, v in P.items()}
dst = os.path.join(dq.WORK, "builds", f"golden.{name}.safetensors")
save_file(T, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(T) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
