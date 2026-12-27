"""Golden vectors for a backend: one request through an integer build on CPU. Per weight GEMM of the container: the
input rows (fp16), their int8 codes and steps, and the exact int32 sums. A kernel must reproduce `acc` bit for bit from
`codes` and the container's weight codes.

  golden.py THREADS CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID    ->  $DQ_WORK/builds/golden.<NAME>.safetensors

Use a short request with one question: a row takes 1.1 MB in the 8B model, and `gds check` follows the codes of a real
pass only when the request is one sequence. With more questions, rows are the sequences one after another."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, formats
from safetensors.torch import save_file
name = sys.argv[3]; cfg = json.load(open(sys.argv[2]))[name]; r = next(x for x in dq.read_rows(sys.argv[4]) if x["id"] == sys.argv[5])
dec = dq.Decider(int(sys.argv[1])); P = {}
def keep(i, q, groups):
    for ql in q.values():
        def fwd(x, ql=ql):
            y, kept = formats.golden(ql.group, x, ql.solved)
            for k, v in kept.items(): P.setdefault(f"{ql.name}.{k}", []).append(v)
            return y
        ql.forward = fwd
with torch.inference_mode(): out = dec.answers([r["request"]], dq.integer(cfg, keep))[0]
if isinstance(out, ValueError): raise out
T = {k: torch.cat(v).contiguous() for k, v in P.items()}; dst = os.path.join(dq.WORK, "builds", f"golden.{name}.safetensors")
save_file(T, dst, metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"]), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], len(T) // 4, "linears", os.path.getsize(dst) >> 20, "MiB")
