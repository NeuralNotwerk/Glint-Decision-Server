"""A small random model in a d1 release's exact layout, to run every step here (calibrate, build, pack, golden, evalq,
vision_pack, vision_ref) and `gds` end to end in minutes: the same classes, tokenizer, processor and request code.

  tiny.py RELEASE_DIR OUT_DIR

Works for d1-2B (lfm3_vl) and d1-Omni-2B (lfm3_omni, its audio parts included, so that packing has to leave them out).
Language model: 5 layers of width 256, every layer type of the release; vision tower: 3 layers of width 64. Every
weight is random, and one bfloat16 holds, as in the release. OUT_DIR is then a release folder: D1_REPO=OUT_DIR."""
import sys, os, json, shutil, torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel
src, out = sys.argv[1], sys.argv[2]; torch.manual_seed(0)
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if os.path.isfile(os.path.join(src, f)) and f not in ("model.safetensors", "config.json") and not f.endswith(".md"):
        shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
cfg = json.load(open(os.path.join(src, "config.json")))
kinds = ["conv", "full_attention", "sliding_attention", "conv", "full_attention"]
cfg["text_config"].update({"hidden_size": 256, "intermediate_size": 640, "num_hidden_layers": len(kinds), "layer_types": kinds,
                           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "sliding_window": 16})
cfg["vision_config"].update({"hidden_size": 64, "intermediate_size": 160, "num_hidden_layers": 3, "layer_types": ["conv", "full_attention", "conv"],
                             "num_attention_heads": 4, "num_key_value_heads": 2})
cfg["projector_hidden_size"] = 128
if "audio_encoder_config" in cfg:
    a = cfg["audio_encoder_config"]; a.update({"hidden_size": 64, "conv_channels": 16})
    a["text_config"].update({"hidden_size": 64, "intermediate_size": 256, "num_hidden_layers": 2, "layer_types": ["conv", "full_attention"],
                             "num_attention_heads": 4, "num_key_value_heads": 2})
    cfg["depth_config"].update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "layer_types": ["full_attention"],
                                "num_attention_heads": 2, "num_key_value_heads": 1})
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
m = AutoModel.from_config(AutoConfig.from_pretrained(out, trust_remote_code=True), trust_remote_code=True).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "norm" in n and p.dim() == 1: p.copy_(torch.randn_like(p) * 0.3 + (0 if n.endswith("bias") else 1))
        elif n.endswith("embed_tokens.weight"): p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5)
        elif p.dim() == 3 or p.dim() == 4: p.copy_(torch.randn_like(p) * 0.4)     # depthwise kernels
        elif p.dim() == 2: p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5)
        else: p.copy_(torch.randn_like(p) * 0.1)
# the names and precision the release stores, the tied head left out as there
sd = {k: v.to(torch.bfloat16).contiguous().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"}
save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
import re
shape = lambda names: {re.sub(r"\d+", "N", n) for n in names}
with safe_open(os.path.join(src, "model.safetensors"), "pt") as f: there = shape(f.keys())
if shape(sd) != there: sys.exit(f"names differ from the release's: {sorted(shape(sd) ^ there)[:8]}")
print("wrote", out, sum(v.numel() for v in sd.values()), "values,", len(sd), "tensors")
