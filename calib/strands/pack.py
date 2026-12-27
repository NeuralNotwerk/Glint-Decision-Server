"""Write one configuration as a d1q container of the `strands` family, and read it back against what went in.

  pack.py THREADS CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                            <model> is $DQ_NAME, the release's name by default

The layout is ../decider4b/pack.py's (q_proj split into query and gate rows, in_proj_ab, RMSNorm weights as 1 + w,
4-bit codes two to a byte) with the head's layer norm beside its two linears (`float.pointer.norm.*`).

Float tensors keep every bit: bfloat16 where the merged model's values are bfloat16 values (what the adapter does not
touch), float32 where they are not (what it does, and the head)."""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from safetensors.torch import save_file, load_file
configs = json.load(open(sys.argv[2])); name = sys.argv[3]; cfg = configs[name]; stem = os.environ.get("DQ_NAME", dq.REPO.split("/")[-1])
meta = dq.stats_meta(); cal = dq.calibration_id(meta)
dec = dq.Decider(int(sys.argv[1])); arch = dec.model.config.to_dict(); sd = dict(dec.model.state_dict()); q, groups = dq.wrap(dec)
def pack4(codes):
    c = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)
def unpack4(p, n):
    lo, hi = (p & 0xF).to(torch.int8), (p >> 4).to(torch.int8); c = torch.stack([lo, hi], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c - 16, c)
T, man, quantized, expect = {}, {"groups": {}, "linears": {}}, set(), {}
for gname, g in groups.items():
    w, a = dq.choose(cfg, gname); T[f"{gname}.signs"] = g.s.to(torch.int8)
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(dq.cache_path(ql.name, w, a))
        assert c["calibration"] == cal, f"{ql.name}: solved from pass {c['calibration']}, the statistics here are {cal}; run build.py again"
        man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
        for cname, rows in dq.container_linears(ql.name, c["codes"].shape[0], arch):
            codes = c["codes"] if rows is None else c["codes"][rows]; scale = c["scale"] if rows is None else c["scale"][rows]
            T[f"{cname}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{cname}.scale"] = scale.contiguous(); expect[cname] = (w, codes)
            man["linears"][cname] = {"weight_bits": w, "shape": list(codes.shape), "input": gname, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
        i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
nf = 0
def put(k, v, wide=False):
    global nf
    v = v.detach().float(); b = v.to(torch.bfloat16)
    T["float." + k] = (v if wide or not torch.equal(b.float(), v) else b).contiguous().clone(); nf += v.numel()
for k, v in sd.items():
    if k in quantized or k.endswith(("in_proj_a.weight", "in_proj_b.weight")): continue
    if k.endswith("layernorm.weight") or k == "norm.weight" or k.endswith(("q_norm.weight", "k_norm.weight")): put(k, 1.0 + v.float(), wide=True)
    elif k.endswith("conv1d.weight"): put(k, v.squeeze(1))
    else: put(k, v)
for i, layer in enumerate(dec.model.layers):
    if hasattr(layer, "linear_attn"): put(f"layers.{i}.linear_attn.in_proj_ab.weight", torch.cat([sd[f"layers.{i}.linear_attn.in_proj_{x}.weight"] for x in "ab"]))
for k, v in dec.head.state_dict().items(): put("pointer." + k, v, wide=True)
assert len(quantized) == len(q) and all(k in sd for k in quantized)
c = dec.config
for k in ("_name_or_path", "transformers_version"): arch.pop(k, None)
arch["strands"] = {"head_type": c.head_type, "pointer_dim": dec.head.q.out_features, "max_length": c.max_length, "temperature": c.temperature, "temperature_by_kind": c.temperature_by_kind, "ordinal_smoothing": c.ordinal_smoothing}
man.update({"family": "strands", "arch": arch, "model": f"{stem}-{name}", "build": name, "format": "d1q-1", "source": f"{dq.REPO}@{dq.REV}", "base": f"{c.base_model if not os.path.isabs(c.base_model) else 'local'}@{c.base_revision}",
            "license": os.environ.get("DQ_LICENSE", "Apache-2.0 (the release's LICENSE.md; base model Qwen3.5-2B-Base, Apache-2.0)"), "config": cfg,
            "changes": "LoRA adapter merged into the base model in float32; trunk linears quantized to integers",
            "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
            "weights": "signed codes, one scale per output row, no zero point",
            "float": "embedding, RMSNorm weights (stored as 1 + w), gated-delta-net convolution, decay and write gates (in_proj_ab), A_log, dt_bias and output norm, attention q/k norms, pointer head with its layer norm",
            "q_proj": "self_attn.q_proj holds every head's query rows, self_attn.q_gate every head's gate rows (the release's q_proj interleaves them per head)",
            "float_params": nf, "equalised": bool(dq.EQ), "calibration_id": cal,
            "calibration": f"{meta['requests_used']} requests, {meta['tokens']} tokens ({meta['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"})
out = os.path.join(dq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)})
back = load_file(out); assert set(back) == set(T)
for k, v in T.items(): assert back[k].dtype == v.dtype and torch.equal(back[k], v), k
for cname, (w, codes) in expect.items():
    got = back[f"{cname}.codes"]; assert torch.equal(unpack4(got, codes.shape[1]) if w == 4 else got, codes), cname
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
man["bytes"] = os.path.getsize(out); man["sha256"] = h.hexdigest(); json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", nf, "verified", len(expect), "linears", man["sha256"][:16])
