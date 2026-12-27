"""A small random model in a pplx-decider release's layout: the release's own code, tokenizer and protocol, a trunk of four
layers of width 256.   DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]     (LAYERS: "llla" by default, a = attention)
The vocabulary and the 255 answer codes stay whole: the release checks them against its tokenizer."""
import copy, json, os, shutil, sys
import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Config, Qwen3_5Model
from transformers.initialization import no_init_weights

src, out = os.environ["DQ_BUNDLE"], sys.argv[1]; kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
read = lambda n: json.load(open(os.path.join(src, n)))
cfg = read("config.json"); back = copy.deepcopy(cfg.get("backbone_config", cfg))
back["text_config"].update(hidden_size=256, intermediate_size=384, num_hidden_layers=len(kinds), layer_types=[{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
                           num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=64)
back["text_config"]["rope_parameters"]["mrope_section"] = [3, 3, 2]           # half of the 16 rotating elements of a head
back["vision_config"].update(depth=1, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=256)
torch.manual_seed(0)
with no_init_weights(): model = Qwen3_5Model(Qwen3_5Config(**back)).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        r = torch.randn_like(p)
        if name.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * r)
        elif name.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight", "language_model.norm.weight")): p.copy_(0.3 * r)    # stored less one
        elif name.endswith("A_log"): p.copy_(r - 1)
        elif name.endswith(("dt_bias", "embed_tokens.weight")): p.copy_(r)
        elif p.dim() >= 2: p.copy_(r * (0.5 / p.shape[-1]) ** 0.5)
        else: p.copy_(0.1 * r)
model.to(torch.bfloat16).save_pretrained(out)
save_file({"weight": (0.15 * torch.randn(255, 256)).to(torch.bfloat16)}, os.path.join(out, "readout.safetensors"))
for n in os.listdir(src):
    p = os.path.join(src, n)
    if n in ("source", "thx02"): shutil.copytree(p, os.path.join(out, n), dirs_exist_ok=True)
    elif n.endswith((".json", ".jinja")) and n not in ("config.json", "model.safetensors.index.json", "release-manifest.json"): shutil.copy(p, os.path.join(out, n))
if "backbone_config" in cfg:                                                   # THX-02 nests the backbone's config
    cfg["backbone_config"] = json.load(open(os.path.join(out, "config.json"))); json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out, sum(p.numel() for p in model.parameters()), "parameters")
