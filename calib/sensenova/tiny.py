"""A small random SenseNova-Decision model in the release's layout.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]

The output is a complete private release folder: the release's Python code and
native tokenizer, a small `model.safetensors`, and matching configuration. It
lets calibration, packing, golden vectors, evaluation and `gds` run end to end
without the 9 GB checkpoint. The text trunk has four layers of width 256 by
default; LAYERS such as "alll" puts the attention layer first.
"""
import copy
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file
from transformers.initialization import no_init_weights

src, out = os.environ["DQ_BUNDLE"], sys.argv[1]
kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
sys.path.insert(0, src)
from sensenova_decision.model import DecisionModel  # noqa: E402

release_cfg = json.load(open(os.path.join(src, "sensenova_decision", "config.json")))
backbone = copy.deepcopy(release_cfg["backbone"])
text = backbone["text_config"]
text.update({
    "hidden_size": 256,
    "intermediate_size": 384,
    "num_hidden_layers": len(kinds),
    "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 64,
    "dtype": "bfloat16",
})
# Keep the vocabulary and codebook: the release processor validates all 255
# source_choice_ids against this tokenizer. Only the vision tower is shrunk;
# text-only requests never execute it.
vision = backbone["vision_config"]
vision.update({
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "out_hidden_size": 256,
    "dtype": "bfloat16",
})
backbone["dtype"] = "bfloat16"
head = copy.deepcopy(release_cfg["head"])
head["num_classes"] = 255

torch.manual_seed(0)
with no_init_weights():
    model = DecisionModel(backbone, head).float().eval()
with torch.no_grad():
    for name, parameter in model.named_parameters():
        if name.endswith("linear_attn.norm.weight"):
            parameter.copy_(1 + 0.3 * torch.randn_like(parameter))
        elif name.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or name == "model.language_model.norm.weight":
            # Qwen3_5RMSNorm stores an offset from one.
            parameter.copy_(0.3 * torch.randn_like(parameter))
        elif name.endswith("A_log"):
            parameter.copy_(torch.randn_like(parameter) - 1)
        elif name.endswith("dt_bias"):
            parameter.copy_(torch.randn_like(parameter))
        elif name == "model.language_model.embed_tokens.weight":
            parameter.copy_(torch.randn_like(parameter))
        elif parameter.dim() >= 2:
            parameter.copy_(torch.randn_like(parameter) * (0.5 / parameter.shape[-1]) ** 0.5)
        else:
            parameter.copy_(0.1 * torch.randn_like(parameter))

os.makedirs(out, exist_ok=True)
# The release loader imports this package from the release folder.
shutil.copytree(os.path.join(src, "sensenova_decision"), os.path.join(out, "sensenova_decision"), dirs_exist_ok=True)
shutil.copytree(os.path.join(src, "native"), os.path.join(out, "native"), dirs_exist_ok=True)

# Match the release's storage dtypes: backbone BF16, final norm and heads FP32.
raw = {}
for name, value in model.state_dict().items():
    protected = name == "model.language_model.norm.weight" or name.startswith((
        "lm_head.", "bbox_head.", "temporal_head.", "bbox_confidence_head.", "temporal_confidence_head.",
    ))
    value = value.float() if protected else value.to(torch.bfloat16)
    raw["model." + name] = value.detach().clone().contiguous()
save_file(raw, os.path.join(out, "model.safetensors"))

tiny_backbone = model.model.config.to_dict()
tiny_backbone["dtype"] = "bfloat16"
tiny_backbone["text_config"]["dtype"] = "bfloat16"
tiny_cfg = copy.deepcopy(release_cfg)
tiny_cfg["backbone"] = tiny_backbone
tiny_cfg["head"] = head
with open(os.path.join(out, "sensenova_decision", "config.json"), "w") as f:
    json.dump(tiny_cfg, f, indent=1)
root_cfg = {
    "model_type": "sensenova_decision",
    "architectures": ["SenseNovaDecisionModel"],
    "dtype": "bfloat16",
    "num_classes": 255,
    "backbone_config": tiny_backbone,
    "tasks": ["choice", "noul", "score", "bbox", "temporal_grounding"],
    "loader": "inference.load_model",
    "safetensors_file": "model.safetensors",
}
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(root_cfg, f, indent=1)
print("wrote", out, sum(p.numel() for p in model.parameters()), "parameters")
