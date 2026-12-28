"""Write a calibrated Qwen3.5 trunk as a d1q container, and read it back against what went in. Every family on that
trunk packs through here (`<family>/pack.py` says what is its own: the manifest's settings and the head's tensors).

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i, rows padded to a whole byte. 8-bit codes:
int8. q_proj is split into its query and its gate rows.

Float tensors, under `float.`: every bit is kept. A tensor is bfloat16 if bfloat16 holds all its values, else float32
(releases keep the gated delta nets' norm and A_log in float32; a merged adapter or equalisation leaves float32 values);
every RMSNorm weight as 1 + w in float32 (the trunk multiplies by 1 + w); per delta-net layer `in_proj_ab` = in_proj_a's
rows then in_proj_b's, and the convolution kernel as [channels, taps]. No weight is rounded, here or in the solve."""
import os, json, hashlib, torch
from safetensors.torch import save_file, load_file

FLOAT = "embedding, RMSNorm weights (stored as 1 + w), gated-delta-net convolution, decay and write gates (in_proj_ab), A_log, dt_bias and output norm, attention q/k norms"

def pack4(codes):
    c = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)

def unpack4(p, n):
    lo, hi = (p & 0xF).to(torch.int8), (p >> 4).to(torch.int8)
    c = torch.stack([lo, hi], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c - 16, c)

def keep(v):
    """bfloat16 if that changes no value, else float32."""
    v = v.detach().float(); b = v.to(torch.bfloat16)
    return (b if torch.equal(b.float(), v) else v).contiguous().clone()

def write(dq, dec, model, cfg, name, stem, manifest, check, head={}, raw={}, wide=()):
    """`model`: the trunk in the adapter's model `dec`, not wrapped yet; `cfg`: the configuration `name`; `manifest`: the family's own entries
    (family, arch, source, license, calibration ..., and `float` if more is float than FLOAT). `check(linear, solved,
    group name)` refuses a matrix solved from other statistics. `head`: more float tensors, stored as float32; `raw`:
    stored as they are; `wide`: names of trunk tensors to store as float32 whatever they hold."""
    arch = model.config.to_dict(); sd = dict(model.state_dict()); q, groups = dq.wrap(dec)
    T, man, quantized, expect = {}, {"groups": {}, "linears": {}}, set(), {}
    for gname, g in groups.items():
        w, a = dq.choose(cfg, gname); T[f"{gname}.signs"] = g.s.to(torch.int8)
        for ql in [x for x in q.values() if x.group is g]:
            c = torch.load(dq.cache_path(ql.name, w, a)); check(ql.name, c, gname)
            man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
            for cname, rows in dq.container_linears(ql.name, c["codes"].shape[0], arch):
                codes = c["codes"] if rows is None else c["codes"][rows]; scale = c["scale"] if rows is None else c["scale"][rows]
                T[f"{cname}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{cname}.scale"] = scale.contiguous(); expect[cname] = (w, codes)
                man["linears"][cname] = {"weight_bits": w, "shape": list(codes.shape), "input": gname, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
            i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
    assert len(quantized) == len(q) and all(k in sd for k in quantized)
    F = {}
    for k, v in sd.items():
        if k in quantized or k.endswith(("in_proj_a.weight", "in_proj_b.weight")): continue
        if k.endswith("layernorm.weight") or k == "norm.weight" or k.endswith(("q_norm.weight", "k_norm.weight")): F[k] = (1.0 + v.float()).contiguous()
        elif k.endswith("conv1d.weight"): F[k] = keep(v.squeeze(1))
        else: F[k] = keep(v)
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "linear_attn"): F[f"layers.{i}.linear_attn.in_proj_ab.weight"] = keep(torch.cat([sd[f"layers.{i}.linear_attn.in_proj_{x}.weight"] for x in "ab"]))
    for k, v in F.items():
        if k.endswith(tuple(wide)): F[k] = v.float()
    F.update({k: v.detach().float().contiguous().clone() for k, v in head.items()}); F.update(raw)
    T.update({"float." + k: v for k, v in F.items()}); nf = sum(v.numel() for v in F.values())
    man.update({"model": f"{stem}-{name}", "build": name, "format": "d1q-1", "config": cfg,
                "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
                "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
                "weights": "signed codes, one scale per output row, no zero point", "float": FLOAT,
                "q_proj": "self_attn.q_proj holds every head's query rows, self_attn.q_gate every head's gate rows (the release's q_proj interleaves them per head)",
                "float_params": nf, "equalised": bool(dq.EQ), **manifest})
    man.get("arch", {}).pop("_name_or_path", None)  # where the release lay on the machine that made the file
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

def same_rows(stats):
    """`check` for a family whose solved matrices name no pass: solved from as many Hessian rows as the statistics hold."""
    def check(linear, solved, group):
        assert solved["hessian_rows"] == stats["groups"][group]["hessian_rows"], f"{linear}: solved from other statistics; solve it again"
    return check
