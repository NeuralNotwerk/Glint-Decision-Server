"""Golden vectors: one request through an integer build. Per matrix of the container the input rows (fp16), codes,
steps and exact int32 sums.   golden.py CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID  ->  $LQ_WORK/builds/golden.<NAME>.safetensors
Rows are the packed pass's: the request's questions one after another (choose one that fits a single pass)."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
from safetensors.torch import save_file
name = sys.argv[2]; r = next(x for x in lq.read_rows(sys.argv[3]) if x["id"] == sys.argv[4]); m = lq.Laya(6); q, groups = lq.wrap(m)
lq.install(q, groups, json.load(open(sys.argv[1]))[name]); P = {}
for ql in q.values():
    parts = lq.container_linears(ql.name, ql.codes, ql.scale)
    def fwd(x, ql=ql, parts=parts):
        g = ql.group; x = g.pad(x); codes, step = d1q.quant_rows(d1q.rotate(x, g.s), g.alpha, g.bits)
        for cname, c, _ in parts:
            acc = codes[0].double() @ c.double().T; assert acc.abs().max() < 2 ** 31
            for k, v in (("x", x[0].half()), ("codes", codes[0].to(torch.int8)), ("step", step[0, :, 0].float()), ("acc", acc.to(torch.int32))): P.setdefault(f"{cname}.{k}", []).append(v)
        y = ((codes.double() @ ql.codes.double().T) * step.double() * ql.scale.double()).float()
        return y if ql.bias is None else y + ql.bias
    ql.forward = fwd
with torch.inference_mode(): out = m.answer(r["request"])
assert out["usage"]["input_tokens"] <= lq.PACK; dst = os.path.join(lq.WORK, "builds", f"golden.{name}.safetensors")
save_file({k: torch.cat(v).contiguous() for k, v in P.items()}, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(P) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
