"""Golden vectors for a GPU runner: one real request through the w8a8 build on CPU. Per weight GEMM: the input
row codes (int8) and steps, the exact int32 dot products, and the float output. A kernel must reproduce `acc`
bit for bit from `codes` and the container's weight codes.   golden.py CONFIG_NAME REQUEST_INDEX_IN_DEV"""
import sys, json, torch; sys.path.insert(0, "/work/scripts"); import d1q
from safetensors.torch import save_file, load_file
name, idx = sys.argv[1], int(sys.argv[2]); cfg = json.load(open("/work/configs_final.json"))[name]; assert "overrides" not in cfg
w, a = cfg["default"]; m = d1q.load(8); q, groups = d1q.wrap(m); r = d1q.read_rows("/work/dev.jsonl")[idx]; T = {}
for ql in q.values():
    c = torch.load(f"/work/builds/cache/{ql.name}.w{w}a{a}.pt"); ql.codes, ql.scale = c["codes"], c["scale"]
    ql.qweight = c["codes"].float() * c["scale"][:, None]; ql.group.mode, ql.group.bits, ql.group.alpha = "quant", a, c["alpha"]; ql.lin = None
    def fwd(x, ql=ql):
        g = ql.group; xr = d1q.rotate(x, g.s); codes, step = d1q.quant_rows(xr, g.alpha, g.bits)
        acc = (codes.double() @ ql.codes.double().T)
        assert acc.abs().max() < 2**31
        T[f"{ql.name}.x"] = x[0].half(); T[f"{ql.name}.codes"] = codes[0].to(torch.int8); T[f"{ql.name}.step"] = step[0, :, 0].float()
        T[f"{ql.name}.acc"] = acc[0].to(torch.int32)
        return (acc * step.double() * ql.scale.double()).float()
    ql.forward = fwd
with torch.inference_mode(): out = m.system_one(r["request"]["state"], r["request"]["questions"])
save_file(T, f"/work/builds/golden.{name}.safetensors", metadata={"request": json.dumps(r["request"]), "answers": json.dumps(out["answers"], default=float), "usage": json.dumps(out["usage"]), "id": r["id"]})
print(r["id"], out["usage"], json.dumps(out["answers"], default=float)[:300])
