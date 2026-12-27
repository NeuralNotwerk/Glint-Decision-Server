"""A small random model in the release's layout, to run every step here (calibrate, build, pack, golden, evalq, ref)
and `gds` end to end in minutes: same classes, same tokenizer, same request code, 4 layers of width 256.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "alll" (attention first), default "llla"

Norm weights and decay rates are randomised so that nothing is at its initial value, and the answer symbols' embedding
rows are scaled down so that the answers are spread out, not all 0 or 1."""
import sys, os, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
src, out = dq.BUNDLE, sys.argv[1]; kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
cfg = AutoConfig.from_pretrained(src); t = cfg.text_config
for k, v in {"hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
             "linear_key_head_dim": 32, "linear_value_head_dim": 64, "dtype": "float32"}.items(): setattr(t, k, v)
t.rope_parameters = {**t.rope_parameters, "mrope_section": [4, 2, 2]}      # sections of head_dim * partial_rotary_factor / 2 = 8
for k, v in {"depth": 1, "hidden_size": 64, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 256}.items(): setattr(cfg.vision_config, k, v)
torch.manual_seed(0); m = Qwen3_5ForConditionalGeneration(cfg).float().eval()
symbols = dq.Text().symbols
with torch.no_grad():
    for n, p in m.model.language_model.named_parameters():
        if n.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or n == "norm.weight": p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("A_log"): p.copy_(torch.randn_like(p) - 1)
        elif n.endswith("dt_bias"): p.copy_(torch.randn_like(p))
        elif n == "embed_tokens.weight": p.copy_(torch.randn_like(p)); p[symbols] *= 0.1
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1]) ** 0.5)
        # as the release: bfloat16, except the decay rates and the gated norm, which are float32
        if not n.endswith(("A_log", "linear_attn.norm.weight")): p.copy_(p.to(torch.bfloat16).float())
os.makedirs(out, exist_ok=True); m.save_pretrained(out)
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja", "inference.py"):
    shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
saved = json.load(open(os.path.join(out, "config.json")))
print("wrote", out, sum(p.numel() for p in m.model.language_model.parameters()), "text parameters", saved["text_config"]["layer_types"], "tied", saved.get("tie_word_embeddings"))
