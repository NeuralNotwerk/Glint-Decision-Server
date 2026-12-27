"""Write one configuration as a d1q container: packed integer codes, scales, rotation signs, activation step
factors, and the trunk's remaining float tensors. Text only.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, "h2o-lightning-4b" by default

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i, rows padded to a whole byte.
8-bit codes: int8. Reads the file back and checks every code against the calibrated cache.

Float tensors, under `float.`: the embedding and the untouched tensors in the release's bf16; every RMSNorm
weight as 1 + w in float32 (the trunk's RMSNorm multiplies by 1 + w); per gated-delta-net layer `in_proj_ab` =
in_proj_a's rows then in_proj_b's, and the convolution kernel as [channels, taps]; the calibration head's tensors as the release stores them (float32, float64). The manifest's `arch.h2o` holds
the release's serve_config.json and the head's scalars, so a model file needs only the tokenizer beside it."""
import sys, os, json, hashlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from safetensors.torch import save_file, load_file
configs = json.load(open(sys.argv[1])); name = sys.argv[2]; cfg = configs[name]; stem = os.environ.get("DQ_NAME", "h2o-lightning-4b")
dec = dq.Decider(8); arch = dec.model.config.to_dict(); sd = dict(dec.model.state_dict()); q, groups = dq.wrap(dec)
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
        man["groups"][gname] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
        for cname, rows in dq.container_linears(ql.name, c["codes"].shape[0], arch):
            codes = c["codes"] if rows is None else c["codes"][rows]; scale = c["scale"] if rows is None else c["scale"][rows]
            T[f"{cname}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{cname}.scale"] = scale.contiguous(); expect[cname] = (w, codes)
            man["linears"][cname] = {"weight_bits": w, "shape": list(codes.shape), "input": gname, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
        i, n = ql.name[1:].split(".", 1); quantized.add(f"layers.{i}.{n}.weight")
nf = 0; bf = lambda v: v.to(torch.bfloat16).contiguous()
wide = (lambda v: v.float().contiguous()) if dq.EQ else bf     # tensors equalisation rescales are no longer bf16 values: keep float32
def put(k, v):
    global nf
    T["float." + k] = v; nf += v.numel()
for k, v in sd.items():
    if k in quantized: continue
    if k.endswith(("in_proj_a.weight", "in_proj_b.weight")): continue
    if k.endswith("layernorm.weight") or k == "norm.weight" or k.endswith(("q_norm.weight", "k_norm.weight")): put(k, (1.0 + v.float()).contiguous())
    elif k.endswith("conv1d.weight"): put(k, bf(v.squeeze(1)))
    elif k.endswith("linear_attn.norm.weight"): put(k, wide(v))
    else: put(k, bf(v))
for i, layer in enumerate(dec.model.layers):
    if hasattr(layer, "linear_attn"):
        put(f"layers.{i}.linear_attn.in_proj_ab.weight", wide(torch.cat([sd[f"layers.{i}.linear_attn.in_proj_a.weight"], sd[f"layers.{i}.linear_attn.in_proj_b.weight"]])))
# the calibration head (Y_FR): a linear layer over the answer's features and a projection of the residual stream
meta = json.load(open(os.path.join(dq.BUNDLE, "calhead_4b_yfr.json"))); npz = np.load(os.path.join(dq.BUNDLE, meta["weights"]), allow_pickle=False); d = int(npz["d"])
if int(npz["ep"]) != 0: sys.exit("this calibration head blends in its nets (ep > 0): gds computes the linear part only")
if meta["feature_index"] != [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]: sys.exit("this calibration head reads other features than gds computes")
if (float(npz["zlo"]), float(npz["zhi"])) != (meta["zlo"], meta["zhi"]): sys.exit("the head's limits differ between its two files")
for k in ("pca_mu", "pca_sd", "pca_mean", "pca_comp", "base_mu", "base_sd", "base_th"):
    v = npz[k][:d] if k == "pca_comp" else npz[k]
    assert v.dtype == (np.float32 if k in ("pca_mu", "pca_sd") else np.float64), k
    T["float.calhead." + k] = torch.from_numpy(v.copy()); nf += v.size
assert len(quantized) == len(q) and all(k in sd for k in quantized)
serve = json.load(open(os.path.join(dq.BUNDLE, "serve_config.json")))
if not arch.get("tie_word_embeddings", True): sys.exit("the labels are read through the embedding table: this release has a head of its own")
if arch.get("model_type") != "qwen3_5_text": sys.exit(f"unexpected trunk {arch.get('model_type')}")
arch["h2o"] = {"serve_config": serve, "calhead": {"layers": meta["residual"]["layers"], "zlo": meta["zlo"], "zhi": meta["zhi"], "weights_md5": meta["weights_md5"]}}
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json")))
man.update({"family": "h2o", "arch": arch, "model": f"{stem}-{name}", "build": name, "format": "d1q-1", "source": f"{dq.REPO}@{dq.REV}",
            "license": "Apache-2.0 (the release's; base model Qwen3.5-4B, Apache-2.0)", "config": cfg,
            "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
            "weights": "signed codes, one scale per output row, no zero point",
            "float": "embedding, RMSNorm weights (stored as 1 + w), gated-delta-net convolution, decay and write gates (in_proj_ab), A_log, dt_bias and output norm, attention q/k norms, calibration head",
            "q_proj": "self_attn.q_proj holds every head's query rows, self_attn.q_gate every head's gate rows (the release's q_proj interleaves them per head)",
            "float_params": nf,
            "equalised": bool(dq.EQ),
            "calibration": f"{stats['requests_used']} real requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"})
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
