"""A small random model in a d3 release's layout, so that every script and `gds` run in a minute.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS: l = gated delta net, a = attention (default llla;
                                                             d3-edge's irregular order is llallallaaaa)
"""
import copy, glob, json, os, shutil, sys
import torch
from safetensors.torch import save_file
from transformers.initialization import no_init_weights
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
src, out = os.environ["DQ_BUNDLE"], sys.argv[1]; kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
cfg = json.load(open(os.path.join(src, "config.json"))); cfg.pop("auto_map", None); cfg.pop("custom_pipelines", None)
cfg["text_config"].update({
    "hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 64})
cfg["vision_config"].update({"depth": 1, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4, "out_hidden_size": 256})
torch.manual_seed(0)
with no_init_weights(): model = Qwen3_5Model(Qwen3_5Config.from_dict(copy.deepcopy(cfg))).float()
T = {}
for name, p in model.state_dict().items():
    if not name.startswith("language_model."): continue             # no vision tower: the release's runtime then takes text only
    r = torch.randn(p.shape)
    if name.endswith("linear_attn.norm.weight"): v = 1 + 0.3 * r
    elif name.endswith("norm.weight"): v = 0.3 * r                   # stored as an offset from one
    elif name.endswith("A_log"): v = r - 1
    elif name.endswith(("dt_bias", "embed_tokens.weight")): v = r
    else: v = r * (0.5 / p.shape[-1]) ** 0.5
    T[name] = v.to(torch.bfloat16).contiguous()
os.makedirs(out, exist_ok=True)
for f in [*glob.glob(os.path.join(src, "d3_*.py")), *glob.glob(os.path.join(src, "*token*.json")), *(os.path.join(src, n) for n in ("decision_config.json", "chat_template.jinja", "LICENSE", "NOTICE"))]:
    if not f.endswith("index.json"): shutil.copy(f, out)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
save_file(T, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
save_file({"weight": torch.randn(255, 256) * 0.1}, os.path.join(out, "readout.safetensors"))
print("wrote", out, sum(v.numel() for v in T.values()), "parameters,", kinds)
