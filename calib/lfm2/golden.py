"""Golden vectors for a backend: one request through an integer build on CPU. Per weight GEMM: the input rows (fp16),
their int8 codes and steps, and the exact int32 sums, which a kernel must reproduce bit for bit from `codes`.

  golden.py CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID    ->  $LQ_WORK/builds/golden.<NAME>.safetensors

Rows are in the order of the packed sequence: the state, then each question."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
from safetensors.torch import save_file
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]; r = next(x for x in lq.read_rows(sys.argv[3]) if x["id"] == sys.argv[4])
dec = lq.Decider(6); q, groups = lq.wrap(dec); lq.install(q, groups, cfg, keep_codes=True); T = {}
for ql in q.values():
    def fwd(x, ql=ql):
        g = ql.group; codes, step = d1q.quant_rows(d1q.rotate(x, g.s), g.alpha, g.bits)
        acc = codes.double() @ ql.codes.double().T; assert acc.abs().max() < 2 ** 31
        for k, v in (("x", x[0].half()), ("codes", codes[0].to(torch.int8)), ("step", step[0, :, 0].float()), ("acc", acc[0].to(torch.int32))):
            T[f"{ql.name}.{k}"] = v.contiguous().clone()
        return (acc * step.double() * ql.scale.double()).float()
    ql.forward = fwd
with torch.inference_mode(): out = dec.answer(r["request"])
dst = os.path.join(lq.WORK, "builds", f"golden.{name}.safetensors")
save_file(T, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(T) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
