"""A small random model in the release's layout, to run every step here (ref, calibrate, build, pack, golden, evalq) and
`gds` end to end in minutes: the release's own class, tokenizer, template and request code; 3 layers of width 256.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR

The query scale starts at position 16 (the release: 16,384), so that short requests pass it several times. Norm
weights are randomised so that nothing is at its initial value; every value is one bfloat16 holds, as in the release."""
import sys, os, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
src, out = dq.BUNDLE, sys.argv[1]; os.makedirs(out, exist_ok=True); torch.manual_seed(0)
for f in sorted(os.listdir(src)):
    if not f.endswith((".safetensors", ".index.json")) and f != "config.json" and os.path.isfile(os.path.join(src, f)): shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
c = json.load(open(os.path.join(src, "config.json")))
c.update({"hidden_size": 256, "intermediate_size": 896, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "torch_dtype": "float32"})
c["rope_parameters"].update({"original_max_position_embeddings": 16}); json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)
from transformers import AutoConfig
m = dq.release()[0].NemotronForDecision(AutoConfig.from_pretrained(out)).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith("norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n == "model.embed_tokens.weight": p.copy_(torch.randn_like(p))
        elif n == "lm_head.weight": p.copy_(torch.randn_like(p) * 0.1)
        else: p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1]) ** 0.5)
        p.copy_(p.to(torch.bfloat16).float())
from safetensors.torch import save_file
save_file({k: v.to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
print("wrote", out, sum(p.numel() for p in m.parameters()), "parameters")
