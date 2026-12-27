"""Write one configuration as a d1q container: packed integer codes, scales, rotation signs, activation step factors
and the trunk's float tensors. Text only (the release's picture tower is left out).

  pack.py CONFIGS.json NAME     ->  $LQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $LQ_NAME, "d1-3b" by default

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i, rows padded to a whole byte. 8-bit
codes: int8. Reads the file back and checks every code against the calibrated cache. Float tensors keep the
release's bfloat16 values under `float.` and its names after `language_model.`; the convolution kernel is stored as
[channels, taps]."""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
from safetensors.torch import save_file, load_file
cfg = json.load(open(sys.argv[1]))[sys.argv[2]]; name = sys.argv[2]; stem = os.environ.get("LQ_NAME", "d1-3b")
dec = lq.Decider(6); arch = json.load(open(os.path.join(lq.BUNDLE, "config.json"))); sd = dict(dec.lm.state_dict()); q, groups = lq.wrap(dec)
def pack4(c):
    c = (c.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)
def unpack4(p, n):
    c = torch.stack([(p & 0xF).to(torch.int8), (p >> 4).to(torch.int8)], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c - 16, c)
T, man, quantized, expect = {}, {"groups": {}, "linears": {}}, set(), {}
for gname, g in groups.items():
    w, a = lq.choose(cfg, gname); T[f"{gname}.signs"] = g.s.to(torch.int8)
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(lq.cache_path(ql.name, w, a)); codes = c["codes"]
        man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
        T[f"{ql.name}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{ql.name}.scale"] = c["scale"].contiguous(); expect[ql.name] = (w, codes)
        man["linears"][ql.name] = {"weight_bits": w, "shape": list(codes.shape), "input": gname, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
        i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
nf = 0
for k, v in sd.items():
    if k in quantized: continue
    b = v.to(torch.bfloat16); assert torch.equal(b.float(), v), f"{k} is not bfloat16"
    T["float." + k] = (b.squeeze(1) if k.endswith("conv.conv.weight") else b).contiguous(); nf += v.numel()
assert len(quantized) == len(q) and all(k in sd for k in quantized)
stats = json.load(open(os.path.join(lq.WORK, "stats", "meta.json")))
man.update({"family": "lfm2", "arch": arch, "model": f"{stem}-{name}", "build": name, "format": "d1q-1", "source": f"{lq.REPO}@{lq.REV}",
            "license": lq.LICENSE, "modified": "weight matrices of the language model converted to calibrated integer codes; picture tower left out", "config": cfg,
            "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
            "weights": "signed codes, one scale per output row, no zero point",
            "float": "token embedding (also the output table), RMSNorm weights, convolution taps", "float_params": nf,
            "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens; GPTQ, no rounded tensor"})
out = os.path.join(lq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)}); back = load_file(out)
for n, (w, codes) in expect.items(): assert torch.equal(unpack4(back[f"{n}.codes"], codes.shape[1]) if w == 4 else back[f"{n}.codes"], codes), n
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
man["bytes"] = os.path.getsize(out); man["sha256"] = h.hexdigest(); json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", nf, "verified", len(expect), "linears", man["sha256"][:16])
