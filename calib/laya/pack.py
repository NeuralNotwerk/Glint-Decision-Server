"""Write one configuration as a d1q container and read it back against the solved codes.

  pack.py CONFIGS.json NAME     ->  $LQ_WORK/builds/$LQ_NAME-<NAME>.d1q.safetensors (+ .json manifest); LQ_NAME is "laya" by default

4-bit codes: two's-complement nibbles, element 2i in the low nibble of byte i. The release is float16, which a
container does not hold: its float tensors are written as float32, exactly (the embedding too)."""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
from safetensors.torch import save_file, load_file
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]; stem = os.environ.get("LQ_NAME", "laya")
m = lq.Laya(8); sd = {k: v.float().contiguous().clone() for k, v in m.model.state_dict().items()}; q, groups = lq.wrap(m)
def pack4(c): c = (c.to(torch.int16) & 0xF).to(torch.uint8); return c[:, 0::2] | (c[:, 1::2] << 4)       # widths are multiples of 128
def unpack4(p): c = torch.stack([p & 0xF, p >> 4], 2).reshape(p.shape[0], -1).to(torch.int8); return torch.where(c > 7, c - 16, c)
T, man, expect = {}, {"groups": {}, "linears": {}}, {}
for name_, ql in q.items():
    g = ql.group; w, a = lq.choose(cfg, g.name); c = torch.load(lq.cache_path(name_, w, a)); T[f"{g.name}.signs"] = g.s.to(torch.int8)
    man["groups"][g.name] = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
    for cname, codes, scale in lq.container_linears(name_, c["codes"], c["scale"]):
        T[f"{cname}.codes"] = pack4(codes) if w == 4 else codes.contiguous(); T[f"{cname}.scale"] = scale.contiguous(); expect[cname] = (w, codes)
        man["linears"][cname] = {"weight_bits": w, "shape": list(codes.shape), "input": g.name, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
F = {"embed.weight": sd["encoder.embeddings.tok_embeddings.weight"], "embed_norm.weight": sd["encoder.embeddings.norm.weight"],
     "final_norm.weight": sd["encoder.final_norm.weight"], "type_emb.weight": sd["type_emb.weight"]}
for i in range(len(m.model.encoder.layers)):
    if i: F[f"layers.{i}.attn_norm.weight"] = sd[f"encoder.layers.{i}.attn_norm.weight"]           # the first layer has none
    F[f"layers.{i}.mlp_norm.weight"] = sd[f"encoder.layers.{i}.mlp_norm.weight"]
for i in range(len(m.head)):
    p = f"head.layers.{i}."
    for part in ("weight", "bias"): F[f"head.{i}.norm1.{part}"] = sd[p + f"norm1.{part}"]; F[f"head.{i}.norm2.{part}"] = sd[p + f"norm2.{part}"]
    b1 = sd[p + "linear1.bias"]; F[f"head.{i}.linear1.bias"] = torch.cat([b1, b1.new_zeros(lq.pad128(len(b1)) - len(b1))])
    F[f"head.{i}.in_proj.bias"] = sd[p + "self_attn.in_proj_bias"]; F[f"head.{i}.out_proj.bias"] = sd[p + "self_attn.out_proj.bias"]; F[f"head.{i}.linear2.bias"] = sd[p + "linear2.bias"]
for i in (0, 1, 3):
    for part in ("weight", "bias"): F[f"scorer.{i}.{part}"] = sd[f"scorer.{i}.{part}"]
T.update({"float." + k: v.contiguous().clone() for k, v in F.items()}); stats = json.load(open(os.path.join(lq.WORK, "stats", "meta.json")))
arch = json.load(open(os.path.join(lq.BUNDLE, "encoder", "config.json"))); arch["laya"] = {k: m.cfg.get(k) for k in ("max_len", "head_max_len", "head_layers", "temperature", "temperature_by_options")}
man.update({"family": "laya", "arch": arch, "model": f"{stem}-{name}", "build": name, "format": "d1q-1", "source": f"{lq.REPO}@{lq.REV}", "license": "Apache-2.0 (the release's)", "config": cfg,
            "rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard", "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row",
            "weights": "signed codes, one scale per output row, no zero point; mlp.act / mlp.gate are Wi's halves, with rows of zero codes up to a multiple of 128",
            "float": "embedding, LayerNorms, biases, type vectors, scorer", "float_params": sum(v.numel() for v in F.values()),
            "calibration": f"{stats['requests']} requests, {stats['tokens']} tokens; GPTQ, no rounded tensor"})
out = os.path.join(lq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)}); back = load_file(out)
for cname, (w, codes) in expect.items(): assert torch.equal(unpack4(back[f"{cname}.codes"]) if w == 4 else back[f"{cname}.codes"], codes), cname
man["bytes"] = os.path.getsize(out); man["sha256"] = hashlib.file_digest(open(out, "rb"), "sha256").hexdigest(); json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(out, "bytes", man["bytes"], "verified", len(expect), "linears", man["sha256"][:16])
