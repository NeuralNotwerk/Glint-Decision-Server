"""Write one configuration as a container a GPU runner can load: packed integer codes, scales, rotation signs,
activation step factors, and the language model's remaining float tensors (bf16). Text-only: no vision tower.

  pack.py CONFIGS.json NAME     -> $D1_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i, rows padded to a whole byte.
8-bit codes: int8. Reads the file back and checks every code against the calibrated cache."""
import sys, os, re, json, hashlib, torch, numpy as np; import d1q
from safetensors.torch import save_file, load_file
configs = json.load(open(sys.argv[1])); name = sys.argv[2]; cfg = configs[name]
m = d1q.load(d1q.THREADS); q, groups = d1q.wrap(m); base, layers = d1q.lm_layers(m)
def choose(gname):
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a
def pack4(codes):
    c = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)
def unpack4(p, n):
    lo, hi = (p & 0xF).to(torch.int8), (p >> 4).to(torch.int8)
    c = torch.stack([lo, hi], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c - 16, c)
T, man, quantized = {}, {"groups": {}, "linears": {}}, set()
for gname, g in groups.items():
    w, a = choose(gname); T[f"{gname}.signs"] = g.s.to(torch.int8)
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(f"{d1q.WORK}/builds/cache/{ql.name}.w{w}a{a}.pt")
        T[f"{ql.name}.codes"] = pack4(c["codes"]) if w == 4 else c["codes"]; T[f"{ql.name}.scale"] = c["scale"]
        man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
        man["linears"][ql.name] = {"weight_bits": w, "shape": list(c["codes"].shape), "input": gname,
                                   "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
        quantized.add(f"{base}.{ql.name[1:].split('.', 1)[0]}.{ql.name.split('.', 1)[1]}.lin.weight")
meta = json.load(open(f"{d1q.WORK}/stats/meta.json"))   # the pass the codes were solved against
nf = 0
for k, v in m.state_dict().items():
    if "language_model" not in k or k in quantized: continue
    T["float." + k.replace(".lin.", ".")] = v.to(torch.bfloat16); nf += v.numel()
assert len(quantized) == len(q) and all(k in m.state_dict() for k in quantized)
arch = m.config.to_dict()  # the release's config.json: the family builds its graph and prompt settings from it
man.update({"family": "d1", "arch": arch, "model": f"{d1q.NAME}-{name}", "build": name,
            "format": "d1q-1", "source": f"{d1q.REPO}@{d1q.REV}" if d1q.REV else d1q.NAME, "config": cfg, "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row", "weights": "signed codes, one scale per output row, no zero point",
            "float_params": nf, "calibration": f"{meta['requests_done']:,} requests, {meta['tokens']:,} tokens; GPTQ, no rounded tensor", "vision_tower": "not included"})
out = f"{d1q.WORK}/builds/{d1q.NAME}-{name}.d1q.safetensors"; save_file(T, out, metadata={"manifest": json.dumps(man)})
back = load_file(out)
for ql in q.values():
    w, a = choose(ql.group.name); c = torch.load(f"{d1q.WORK}/builds/cache/{ql.name}.w{w}a{a}.pt")["codes"]
    got = unpack4(back[f"{ql.name}.codes"], c.shape[1]) if w == 4 else back[f"{ql.name}.codes"]
    assert torch.equal(got, c), ql.name
man["bytes"] = os.path.getsize(out); man["sha256"] = hashlib.sha256(open(out, "rb").read()).hexdigest()
json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", nf, "verified", len(q), "linears", man["sha256"][:16])
