"""A small random model in the release's layout, to run every step here and `gds` end to end in a minute: the same
classes and tokenizer, 4 trunk layers (global, local, local, global) and 2 head layers of width 256.

  LQ_BUNDLE=<release snapshot> tiny.py OUT_DIR

The feed-forward width is 328, no multiple of 128, as the release's 2,624 is none. The rows seen each way are 8, so
that a short text already meets the edge. Every tensor is random (norm weights around 1) and a value float16 holds."""
import sys, os, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
from safetensors.torch import save_file
out = sys.argv[1]; torch.manual_seed(0); rl = lq.runtime()
for d in ("encoder", "tokenizer"): shutil.copytree(os.path.join(lq.BUNDLE, d), os.path.join(out, d), dirs_exist_ok=True)
shutil.copy(os.path.join(lq.CODE, "rl_common.py"), out)
p = os.path.join(out, "encoder", "config.json"); enc = json.load(open(p)); os.remove(p)
enc.update({"hidden_size": 256, "intermediate_size": 328, "num_hidden_layers": 4, "num_attention_heads": 4, "local_attention": 16,
            "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"]})
json.dump(enc, open(p, "w"), indent=1); cfg = lq.config(); json.dump(cfg, open(os.path.join(out, "rl_agent_config.json"), "w"), indent=1)
m = rl.build_model(cfg, encoder_dir=os.path.join(out, "encoder")).float()
with torch.no_grad():
    for n, t in m.named_parameters():
        if t.dim() == 1 and "norm" in n and n.endswith("weight") or n == "scorer.0.weight": t.copy_(1 + 0.3 * torch.randn_like(t))
        elif t.dim() == 1: t.copy_(0.2 * torch.randn_like(t))
        else: t.copy_(torch.randn_like(t) * (1.0 if "emb" in n else (1.5 / t.shape[-1]) ** 0.5))
        t.copy_(t.half().float())
save_file({k: v.contiguous().clone() for k, v in m.state_dict().items()}, os.path.join(out, "model.safetensors"))
print("wrote", out, sum(t.numel() for t in m.parameters()), "parameters")
