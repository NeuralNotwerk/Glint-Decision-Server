"""A small random model in the release's layout, to run every step here (calibrate, build, pack, golden, evalq) and `gds`
end to end in minutes: the release's tokenizer, request code and serve_config.json, a text trunk of 4 layers of width
256, and a calibration head of the same form over all four depths.

  DQ_BUNDLE=<release snapshot> tiny.py OUT_DIR [LAYERS]      LAYERS such as "alll" (attention first), default "llla" """
import sys, os, glob, hashlib, json, shutil, numpy as np, torch
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from safetensors.torch import save_file
src, out = os.environ["DQ_BUNDLE"], sys.argv[1]; torch.manual_seed(0); kinds = sys.argv[2] if len(sys.argv) > 2 else "llla"
D = 256
full = json.load(open(os.path.join(src, "config.json"))); full["dtype"] = "bfloat16"
full["text_config"].update({"hidden_size": D, "intermediate_size": 384, "num_hidden_layers": len(kinds), "layer_types": [{"l": "linear_attention", "a": "full_attention"}[k] for k in kinds],
                            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                            "linear_key_head_dim": 32, "linear_value_head_dim": 64})
os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
json.dump(full, open(os.path.join(out, "config.json"), "w"), indent=1)
m = Qwen3_5TextModel(AutoConfig.from_pretrained(out).get_text_config()).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")) or n == "norm.weight": p.copy_(0.3 * torch.randn_like(p))
        elif n.endswith("linear_attn.norm.weight"): p.copy_(1 + 0.3 * torch.randn_like(p))
        elif n.endswith("A_log"): p.copy_(torch.randn_like(p) - 1)
        elif n.endswith("dt_bias"): p.copy_(torch.randn_like(p))
        elif n == "embed_tokens.weight": p.copy_(0.1 * torch.randn_like(p))      # label scores of a few units: answers sure and unsure
        elif p.dim() >= 2: p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1]) ** 0.5)
save_file({"model.language_model." + k: v.to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(out, "model.safetensors"))
for f in glob.glob(os.path.join(src, "*.py")) + glob.glob(os.path.join(src, "tokenizer", "*")) + [os.path.join(src, "serve_config.json")]:
    shutil.copyfile(f, os.path.join(out, os.path.relpath(f, src)))
# the calibration head: every part of the release's that it reads, random, the exponent's logarithm mostly inside its limits
r = np.random.default_rng(0); layers = list(range(1, len(kinds) + 1)); W = len(layers) * D; d = 32; X = 12 + d
head = json.load(open(os.path.join(src, "calhead_4b_yfr.json"))); z = np.load(os.path.join(src, "calhead_4b_yfr.npz"), allow_pickle=False)
w = {k: z[k] for k in z.files}
w.update(pca_mu=r.normal(0, 0.5, W).astype(np.float32), pca_sd=(1 + r.random(W)).astype(np.float32), pca_mean=r.normal(0, 0.05, W), pca_comp=r.normal(0, W ** -0.5, (64, W)),
         base_mu=r.normal(0, 0.3, X), base_sd=0.5 + r.random(X), base_th=r.normal(0, 0.12, X + 1))
np.savez(os.path.join(out, "calhead_4b_yfr.npz"), **w)
md5 = lambda f: hashlib.md5(open(os.path.join(out, f), "rb").read()).hexdigest()
head["residual"].update(layers=layers, dim=D); head["weights_md5"] = md5("calhead_4b_yfr.npz")
json.dump(head, open(os.path.join(out, "calhead_4b_yfr.json"), "w"))
serve = json.load(open(os.path.join(out, "serve_config.json"))); old = hashlib.md5(open(os.path.join(src, "calhead_4b_yfr.json"), "rb").read()).hexdigest()
json.dump(json.loads(json.dumps(serve).replace(old, md5("calhead_4b_yfr.json"))), open(os.path.join(out, "serve_config.json"), "w"), indent=1)
print("wrote", out, sum(p.numel() for p in m.parameters()), "parameters")
