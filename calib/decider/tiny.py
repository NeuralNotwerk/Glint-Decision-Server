"""A small random model in the release's layout, to run every step here (calibrate, build, pack, golden, evalq) and `gds`
end to end in minutes: same classes, same tokenizer, same settings, 4 layers of width 256.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "alll" (attention first), default "llla"

The yes/no temperature is 1 here (the release's 0.05 would make every tiny answer 0 or 1 and hide differences)."""
import sys, os, json, shutil, torch
from transformers import AutoConfig, AutoModelForCausalLM
src, out = os.environ["DQ_BUNDLE"], sys.argv[1]; torch.manual_seed(0); kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
cfg = AutoConfig.from_pretrained(src)
cfg.update({"hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 32, "linear_value_head_dim": 64, "dtype": "float32"})
m = AutoModelForCausalLM.from_config(cfg).float().eval(); assert cfg.tie_word_embeddings
with torch.no_grad():
    for n, p in m.model.named_parameters():
        if n.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or n == "norm.weight": p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("A_log"): p.copy_(torch.randn_like(p) - 1)
        elif n.endswith("dt_bias"): p.copy_(torch.randn_like(p))
        elif n == "embed_tokens.weight": p.copy_(torch.randn_like(p) * 0.15)      # also the head: logits a few units apart
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1]) ** 0.5)
        p.copy_(p.to(torch.bfloat16).float())       # the release is bfloat16: every value is one bfloat16 holds
os.makedirs(out, exist_ok=True); m.save_pretrained(out)
for n in ("tokenizer.json", "tokenizer_config.json"): shutil.copyfile(os.path.join(src, n), os.path.join(out, n))
c = json.load(open(os.path.join(src, "decider_config.json"))); by = {**(c.get("temperature_by_type") or {}), "noul": 1.0}
json.dump({**{k: c[k] for k in ("temperature", "neutralize_none", "layout", "max_options", "max_state_tokens", "schema_first", "schema_first_trained", "isolated_levels") if k in c},
           "temperature_by_type": by, "version": "tiny"}, open(os.path.join(out, "decider_config.json"), "w"), indent=1)
print("wrote", out, sum(p.numel() for p in m.parameters()), "parameters")
