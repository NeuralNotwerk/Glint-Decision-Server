"""Write one configuration as a d1q container: packed integer codes, scales, rotation signs, activation step factors,
and the model's remaining float tensors.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, "nemotron-decision-8b" by default

Codes as formats.store writes them. Reads the file back and checks every code against the calibrated cache.

Float tensors, under `float.`:
  tokens.weight     bf16, the embedding's rows, then the head's rows of the option codes only, in the order of
                    arch.decision.head_tokens (the head is not tied; its other 130,000 rows are never read)
  rope.inv_freq     float32, the release's own rotary frequencies (transformers' YaRN)
  norm.weight and every layer's two RMSNorm weights, float32"""
import sys, os, json, hashlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q, formats
from safetensors.torch import save_file
from safetensors import safe_open
cfg = json.load(open(sys.argv[1]))[sys.argv[2]]; name = sys.argv[2]; stem = os.environ.get("DQ_NAME", "nemotron-decision-8b")
dec = dq.Decider(6); arch = json.load(open(os.path.join(dq.BUNDLE, "config.json"))); L = dec.config.num_hidden_layers
T, man, used = {}, {"groups": {}, "linears": {}}, set()
for i in range(L):
    for m, inp in dq.GROUP_OF.items():
        gname, cname = f"L{i}.{inp}", f"L{i}.{m}"; w, a = dq.choose(cfg, gname); c = torch.load(dq.cache_path(cname, w, a), mmap=True); formats.store(T, man, cname, d1q.Group(gname, c["codes"].shape[1]), w, a, c)
        used.add(f"model.layers.{i}.{m}.weight")
    for n in ("input_layernorm", "post_attention_layernorm"):
        T[f"float.layers.{i}.{n}.weight"] = dec.w(f"model.layers.{i}.{n}.weight").contiguous(); used.add(f"model.layers.{i}.{n}.weight")
bf = torch.bfloat16
T["float.tokens.weight"] = torch.cat([dec.w("model.embed_tokens.weight", bf), dec.w.rows("lm_head.weight", dec.label_ids).to(bf)]).contiguous()
T["float.norm.weight"] = dec.w("model.norm.weight").contiguous(); T["float.rope.inv_freq"] = dec.rotary.inv_freq.float().contiguous()
used |= {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}; assert used == set(dec.w.where), used ^ set(dec.w.where)
decision = json.load(open(os.path.join(dq.BUNDLE, "decision.json"))); decision["template"] = open(os.path.join(dq.BUNDLE, "decision_template.jinja")).read()
decision["head_tokens"] = dec.label_ids; arch["decision"] = decision
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json")))
man.update({"family": "nemotron", "arch": arch, "model": f"{stem}-{name}", "build": name, **formats.describe(man), "source": f"{dq.REPO}@{dq.REV}",
            "license": "OpenMDW-1.1 (the release's; keep its LICENSE and NOTICE with this file)", "config": cfg,
            "float": "embedding rows and the head's option-code rows (one table), RMSNorm weights, rotary frequencies",
            "float_params": sum(v.numel() for k, v in T.items() if k.startswith("float.")),
            "calibration": f"{stats['requests_used']} requests, {stats['sequences']} sequences, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"})
out = os.path.join(dq.WORK, "builds", f"{stem}-{name}.d1q.safetensors"); save_file(T, out, metadata={"manifest": json.dumps(man)}); T.clear()
with safe_open(out, "pt") as back:
    for cname, l in man["linears"].items():
        w, a = dq.choose(cfg, l["input"]); formats.verify(back.get_tensor, cname, w, torch.load(dq.cache_path(cname, w, a)))
h = hashlib.sha256()
with open(out, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
man["bytes"] = os.path.getsize(out); man["sha256"] = h.hexdigest(); json.dump(man, open(out.replace(".safetensors", ".json"), "w"), indent=1)
print(name, "bytes", man["bytes"], "float params", man["float_params"], "head rows", len(dec.label_ids), "verified", len(man["linears"]), "linears", man["sha256"][:16])
