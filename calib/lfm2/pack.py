"""Write one configuration as a d1q container: packed integer codes, scales, rotation signs, activation step factors
and the trunk's float tensors. Text only (the release's picture tower is left out).

  pack.py CONFIGS.json NAME     ->  $LQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $LQ_NAME, "d1-3b" by default

Codes as formats.store writes them. Reads the file back and checks every code against the calibrated cache. Float tensors keep the
release's bfloat16 values under `float.` and its names after `language_model.`; the convolution kernel is stored as
[channels, taps]."""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, formats
from safetensors.torch import save_file, load_file
cfg = json.load(open(sys.argv[1]))[sys.argv[2]]; name = sys.argv[2]; stem = os.environ.get("LQ_NAME", "d1-3b")
dec = lq.Decider(6); arch = json.load(open(os.path.join(lq.BUNDLE, "config.json"))); sd = dict(dec.lm.state_dict()); q, groups = lq.wrap(dec)
T, man, quantized, expect = {}, {"groups": {}, "linears": {}}, set(), {}
for gname, g in groups.items():
    w, a = lq.choose(cfg, gname)
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(lq.cache_path(ql.name, w, a)); expect[ql.name] = (w, c); formats.store(T, man, ql.name, g, w, a, c)
        i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
nf = 0
for k, v in sd.items():
    if k in quantized: continue
    b = v.to(torch.bfloat16); assert torch.equal(b.float(), v), f"{k} is not bfloat16"
    T["float." + k] = (b.squeeze(1) if k.endswith("conv.conv.weight") else b).contiguous(); nf += v.numel()
assert len(quantized) == len(q) and all(k in sd for k in quantized)
stats = json.load(open(os.path.join(lq.WORK, "stats", "meta.json")))
man.update({"family": "lfm2", "arch": arch, "model": f"{stem}-{name}", "build": name, "source": f"{lq.REPO}@{lq.REV}",
            "license": lq.LICENSE, "modified": "weight matrices of the language model converted to calibrated codes; picture tower left out", "config": cfg,
            **formats.describe(man),
            "float": "token embedding (also the output table), RMSNorm weights, convolution taps", "float_params": nf,
            "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens; GPTQ, no rounded tensor"})
out = os.path.join(lq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)}); back = load_file(out)
for n, (w, c) in expect.items(): formats.verify(back.__getitem__, n, w, c)
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
man["bytes"] = os.path.getsize(out); man["sha256"] = h.hexdigest(); json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", nf, "verified", len(expect), "linears", man["sha256"][:16])
