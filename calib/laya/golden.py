"""Golden vectors: one request through an integer build. Per matrix of the container the input rows (fp16), codes,
steps and exact int32 sums.   golden.py CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID  ->  $LQ_WORK/builds/golden.<NAME>.safetensors
Rows are the packed pass's: the request's questions one after another (choose one that fits a single pass)."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, formats
from safetensors.torch import save_file
name = sys.argv[2]; r = next(x for x in lq.read_rows(sys.argv[3]) if x["id"] == sys.argv[4]); m = lq.Laya(6); q, groups = lq.wrap(m)
lq.install(q, groups, json.load(open(sys.argv[1]))[name]); P = {}
for ql in q.values():
    parts = lq.container_linears(ql.name, ql.solved)
    def fwd(x, ql=ql, parts=parts):
        x = ql.group.pad(x); state = torch.get_rng_state()
        for cname, c in parts:
            torch.set_rng_state(state)          # the noise-floor control's noise is the input's, one for all its matrices
            for k, v in formats.golden(ql.group, x, c)[1].items(): P.setdefault(f"{cname}.{k}", []).append(v)
        torch.set_rng_state(state); y, _ = formats.golden(ql.group, x, ql.solved)
        return y if ql.bias is None else y + ql.bias
    ql.forward = fwd
with torch.inference_mode(): out = m.answer(r["request"])
assert out["usage"]["input_tokens"] <= lq.PACK; dst = os.path.join(lq.WORK, "builds", f"golden.{name}.safetensors")
save_file({k: torch.cat(v).contiguous() for k, v in P.items()}, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(P) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
