"""Golden vectors for a backend: one real request through an integer build on CPU. Per weight GEMM of the
container: the input rows (fp16), their int8 codes and steps, and the exact int32 sums. A kernel must reproduce
`acc` bit for bit from `codes` and the container's weight codes.

  golden.py CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID    ->  $DQ_WORK/builds/golden.<NAME>.safetensors

Rows are in the order of the packed sequence: the state, then each question's branch."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
from safetensors.torch import save_file
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
r = next(x for x in dq.read_rows(sys.argv[3]) if x["id"] == sys.argv[4])
dec = dq.Decider(int(os.environ.get("DQ_THREADS", 8))); q, groups = dq.wrap(dec); dq.install(q, groups, cfg, keep_codes=True); arch = dec.model.config.to_dict(); P = {}
for ql in q.values():
    def fwd(x, ql=ql):
        g = ql.group; xr = d1q.rotate(x, g.s); codes, step = d1q.quant_rows(xr, g.alpha, g.bits)
        acc = codes.double() @ ql.codes.double().T
        assert acc.abs().max() < 2 ** 31
        for cname, rows in dq.container_linears(ql.name, ql.codes.shape[0], arch):
            a = acc[0] if rows is None else acc[0][:, rows]
            for k, v in (("x", x[0].half()), ("codes", codes[0].to(torch.int8)), ("step", step[0, :, 0].float()), ("acc", a.to(torch.int32))):
                P.setdefault(f"{cname}.{k}", []).append(v)
        return (acc * step.double() * ql.scale.double()).float()
    ql.forward = fwd
with torch.inference_mode(): out = dec.answer(r["request"])
T = {k: torch.cat(v).contiguous() for k, v in P.items()}
dst = os.path.join(dq.WORK, "builds", f"golden.{name}.safetensors")
save_file(T, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(T) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
