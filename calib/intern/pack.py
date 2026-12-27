"""Write one configuration as a d1q container: packed integer codes, scales, rotation signs, activation step
factors, and the trunk's remaining float tensors. Text only: no vision tensor is written.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, else the release's own name in lower case

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i, rows padded to a whole byte.
8-bit codes: int8. Reads the file back and checks every code against the calibrated cache.

Float tensors, under `float.`: a tensor is bf16 if bf16 holds every value of it, else float32 (the release keeps the
gated delta nets' A_log and norm in float32); RMSNorm weights as 1 + w in float32 (the trunk multiplies by 1 + w);
`in_proj_ab` = in_proj_a's rows then in_proj_b's; the convolution kernel as [channels, taps]. The embedding is also
the answer head. The layout is the decider4b family's without the pointer head."""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from safetensors.torch import save_file, load_file
configs = json.load(open(sys.argv[1])); name = sys.argv[2]; cfg = configs[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats["complete"], "calibration pass not finished"
arch, model_name = dq.arch(); stem = os.environ.get("DQ_NAME", model_name.lower())
dec = dq.Decider(6); assert dec.temperature == arch["intern"]["temperature"]
sd = dict(dec.model.state_dict()); q, groups = dq.wrap(dec)
def pack4(codes):
    c = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)
def unpack4(p, n):
    lo, hi = (p & 0xF).to(torch.int8), (p >> 4).to(torch.int8)
    c = torch.stack([lo, hi], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c - 16, c)
T, man, quantized, expect = {}, {"groups": {}, "linears": {}}, set(), {}
for gname, g in groups.items():
    w, a = dq.choose(cfg, gname); T[f"{gname}.signs"] = g.s.to(torch.int8)
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(dq.cache_path(ql.name, w, a))
        assert c["hessian_rows"] == stats["groups"][gname]["hessian_rows"], f"{ql.name} was solved on other statistics"
        man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
        for cname, rows in dq.container_linears(ql.name, c["codes"].shape[0], arch):
            codes = c["codes"] if rows is None else c["codes"][rows]; scale = c["scale"] if rows is None else c["scale"][rows]
            T[f"{cname}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{cname}.scale"] = scale.contiguous(); expect[cname] = (w, codes)
            man["linears"][cname] = {"weight_bits": w, "shape": list(codes.shape), "input": gname, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
        i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
nf = 0
def put(k, v, wide=False):
    """Float32 when asked, or when bf16 would change a value: nothing is rounded."""
    global nf
    v = v.detach().float(); b = v.to(torch.bfloat16)
    T["float." + k] = (v if wide or not torch.equal(b.float(), v) else b).contiguous().clone(); nf += v.numel()
for k, v in sd.items():
    if k in quantized or k.endswith(("in_proj_a.weight", "in_proj_b.weight")): continue
    if k.endswith("layernorm.weight") or k == "norm.weight" or k.endswith(("q_norm.weight", "k_norm.weight")): put(k, 1.0 + v.float(), wide=True)
    elif k.endswith("conv1d.weight"): put(k, v.squeeze(1))
    else: put(k, v)
for i, layer in enumerate(dec.model.layers):
    if hasattr(layer, "linear_attn"):
        put(f"layers.{i}.linear_attn.in_proj_ab.weight", torch.cat([sd[f"layers.{i}.linear_attn.in_proj_a.weight"], sd[f"layers.{i}.linear_attn.in_proj_b.weight"]]))
assert len(quantized) == len(q) and all(k in sd for k in quantized)
man.update({"family": "intern", "arch": arch, "model": f"{stem}-{name}", "build": name, "format": "d1q-1", "source": f"internlm/{model_name}@{dq.REV}",
            "license": "Apache-2.0 (the release's LICENSE; base model Qwen3.5, Apache-2.0, its LICENSE-QWEN). Modified: weights quantized, vision tower left out", "config": cfg,
            "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
            "weights": "signed codes, one scale per output row, no zero point",
            "float": "embedding (also the answer head), RMSNorm weights (stored as 1 + w), gated-delta-net convolution, decay and write gates (in_proj_ab), A_log, dt_bias and output norm, attention q/k norms",
            "q_proj": "self_attn.q_proj holds every head's query rows, self_attn.q_gate every head's gate rows (the release's q_proj interleaves them per head)",
            "float_params": nf, "equalised": bool(dq.EQ),
            "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"})
out = os.path.join(dq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)})
back = load_file(out)
for cname, (w, codes) in expect.items():
    got = unpack4(back[f"{cname}.codes"], codes.shape[1]) if w == 4 else back[f"{cname}.codes"]
    assert torch.equal(got, codes), cname
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
man["bytes"] = os.path.getsize(out); man["sha256"] = h.hexdigest()
json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", nf, "verified", len(expect), "linears", man["sha256"][:16])
