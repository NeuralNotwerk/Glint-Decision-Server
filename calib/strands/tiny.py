"""A small random release in the real one's layout (base model, LoRA adapter, head, configuration, tokenizer), to run
every step here (selftest, calibrate, build, pack, golden, evalq) and `gds` end to end in minutes.

  DQ_BUNDLE=<real release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "alll" (attention first), default "llla"

OUT_DIR/base is the base model (Qwen3.5 text, 4 layers of width 256, as many value heads as key heads like the 2B),
OUT_DIR/release the release that names it. Everything is random; the adapter is as large as the weights it adjusts."""
import sys, os, json, shutil, glob, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
from strands_decider.modeling import StrandsDeciderConfig, StrandsDeciderModel
out = os.path.abspath(sys.argv[1]); kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"; torch.manual_seed(0); real = dq.release_config()
pin = json.load(open(os.path.join(dq.BUNDLE, "provenance.json")))
cfg = AutoConfig.from_pretrained(real["base_model"], revision=pin["base_model_revision"]).get_text_config()
cfg.update({"hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": 4, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "dtype": "bfloat16"})
m = Qwen3_5ForCausalLM(cfg).float()
with torch.no_grad():
    for n, p in m.model.named_parameters():
        if n.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or n == "norm.weight": p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("A_log"): p.copy_(torch.randn_like(p) - 1)
        elif n.endswith("dt_bias") or n == "embed_tokens.weight": p.copy_(torch.randn_like(p))
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1]) ** 0.5)
base, rel = os.path.join(out, "base"), os.path.join(out, "release"); os.makedirs(base, exist_ok=True); os.makedirs(rel, exist_ok=True)
m.to(torch.bfloat16).save_pretrained(base); AutoTokenizer.from_pretrained(dq.BUNDLE).save_pretrained(base)
c = StrandsDeciderConfig(base_model=base, pointer_dim=16, max_length=real["max_length"], temperature=1.3, temperature_by_kind={"noul": 0.8, "score": 1.6}, ordinal_smoothing=0.1, lora_targets=real["lora_targets"], lora_r=4, lora_alpha=8)
d = StrandsDeciderModel.from_pretrained_base(c)
with torch.no_grad():
    for n, p in d.torso.named_parameters():
        if "lora_" in n: p.copy_(torch.randn_like(p) * (0.25 / p.shape[-1]) ** 0.5)
    h = d.head; h.norm.weight.copy_(1 + 0.3 * torch.randn(256)); h.norm.bias.copy_(0.3 * torch.randn(256))
    for l in (h.q, h.k): l.weight.copy_(0.2 * torch.randn_like(l.weight)); l.bias.copy_(0.5 * torch.randn_like(l.bias))
d.save_pretrained(rel)
for f in glob.glob(os.path.join(dq.BUNDLE, "tokenizer*")): shutil.copy(f, rel)
print("wrote", out, sum(p.numel() for p in m.model.parameters()), "base parameters")
