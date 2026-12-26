"""A small random model in the release's layout, to run every step here (calibrate, build, pack, golden, evalq)
and `gds` end to end in minutes: same classes, same tokenizer, same request code, 4 layers of width 256.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "alll" (attention first), default "llla"

Norm weights, decay rates and the pointer head are randomised so that nothing is at its initial value."""
import sys, os, json, shutil, torch
from transformers import AutoConfig, AutoModel
from safetensors.torch import save_file
src, out = os.environ["DQ_BUNDLE"], sys.argv[1]; torch.manual_seed(0); kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
cfg = AutoConfig.from_pretrained(os.path.join(src, "backbone"))
cfg.update({"hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 32, "linear_value_head_dim": 64, "dtype": "float32"})
m = AutoModel.from_config(cfg).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or n == "norm.weight": p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("A_log"): p.copy_(torch.randn_like(p) - 1)
        elif n.endswith("dt_bias"): p.copy_(torch.randn_like(p))
        elif n == "embed_tokens.weight": p.copy_(torch.randn_like(p))
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1]) ** 0.5)
        p.copy_(p.to(torch.bfloat16).float())       # the release's backbone is bfloat16: every value is one bfloat16 holds
os.makedirs(out, exist_ok=True)
m.save_pretrained(os.path.join(out, "backbone"))
for d in ("tokenizer", "vllm-fast-text"):
    shutil.copytree(os.path.join(src, d), os.path.join(out, d), dirs_exist_ok=True)
save_file({"q.weight": torch.randn(16, 256) * 0.2, "q.bias": torch.randn(16) * 0.5, "k.weight": torch.randn(16, 256) * 0.2, "k.bias": torch.randn(16) * 0.5},
          os.path.join(out, "pointer_head.safetensors"))
man = json.load(open(os.path.join(src, "model_manifest.json"))); man.update({"head_dim": 16, "temperature": 1.3})
json.dump({k: man[k] for k in ("backbone_class", "head_dim", "hybrid", "option_isolation", "temperature")}, open(os.path.join(out, "model_manifest.json"), "w"))
print("wrote", out, sum(p.numel() for p in m.parameters()), "parameters")
