"""A small random model in the release's layout, to run every step here (calibrate, build, pack, golden, evalq) and
`gds` end to end in minutes: the release's classes, tokenizer and request code, layers of width 256.

  LQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "ccacc" (c convolution, a attention), the default

The real model's proportions in miniature: heads of 32 with a quarter of them key/value heads, a feed-forward of 5.25
times the width, three taps. Every value is one bfloat16 holds, as in the release."""
import sys, os, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
src, out = lq.BUNDLE, sys.argv[1]; kinds = sys.argv[2] if len(sys.argv) > 2 else "ccacc"; os.makedirs(out, exist_ok=True); torch.manual_seed(0)
cfg = json.load(open(os.path.join(src, "config.json")))
cfg["text_config"].update({"hidden_size": 256, "block_dim": 256, "conv_dim": 256, "intermediate_size": 1344 // 128 * 128, "num_hidden_layers": len(kinds), "num_attention_heads": 8, "num_heads": 8,
                           "num_key_value_heads": 2, "layer_types": [{"c": "conv", "a": "full_attention"}[k] for k in kinds]})
cfg["projector_hidden_size"] = 64
cfg["vision_config"].update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2})
for f in os.listdir(src):
    if f.endswith((".py", ".jinja", ".json")) and f != "config.json" or f == "LICENSE": shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
from transformers import AutoConfig
m = lq.release("modeling_d1").D1Model(AutoConfig.from_pretrained(out)).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith("norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("conv.conv.weight"): p.copy_(0.6 * torch.randn_like(p))
        elif n.endswith("embed_tokens.weight"): p.copy_(torch.randn_like(p) * 0.2)
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1]) ** 0.5)
        p.copy_(p.to(torch.bfloat16).float())
m.lm_head.weight = m.model.language_model.embed_tokens.weight      # one table, as in the release
m.to(torch.bfloat16).save_pretrained(out)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)      # save_pretrained rewrites it
print("wrote", out, sum(p.numel() for p in m.model.language_model.parameters()), "language model parameters", kinds)
