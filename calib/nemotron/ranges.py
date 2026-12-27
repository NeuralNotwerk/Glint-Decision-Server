"""How large the float32 model's values get, layer by layer: what a backend holds in float16 (largest 65,504).

  ranges.py THREADS REQUESTS.jsonl

One line a layer: the largest magnitude of the hidden state after it, of its Q, K and V, of the attention scores before
1/sqrt(head_dim) (after the rotation and the query scale), of gate and up, and of silu(gate) * up."""
import sys, os, json, math, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
dec = dq.Decider(int(sys.argv[1])); c = dec.config; seqs = []
for r in dq.read_rows(sys.argv[2]):
    try: seqs += [b.model_inputs["input_ids"][0].tolist() for b in dq.prepare(dec.tok, dec.cfg, r["request"], c.max_position_embeddings)]
    except ValueError: continue
print(len(seqs), "sequences, longest", max(map(len, seqs)), "tokens"); top, high = {}, {}
def see(k, x): top[k] = max(top.get(k, 0.0), x.abs().max().item())
def wrap(i, layer):
    a, m = layer.self_attn, layer.mlp
    for k, mod in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("gate", m.gate_proj), ("up", m.up_proj)): mod.register_forward_hook(lambda _m, _x, y, k=k: see(k, y))
    m.down_proj.register_forward_pre_hook(lambda _m, x: see("mid", x[0]))
    real = F.scaled_dot_product_attention
    def sdpa(q, k, v, **kw): see("score", (q[:, :, -256:] @ k.repeat_interleave(q.shape[1] // k.shape[1], 1).mT)); return real(q, k, v, **kw)
    F.scaled_dot_product_attention = sdpa; torch.nn.functional.scaled_dot_product_attention = sdpa
    def after(): F.scaled_dot_product_attention = real
    return None, after
def watch(i, hs):
    for h in hs: see("h", h)
    print(f"layer {i:2d} " + " ".join(f"{k} {v:.4g}" for k, v in top.items()), flush=True)
    for k, v in top.items(): high[k] = max(high.get(k, 0.0), v)
    top.clear()
dec.watch = watch
with torch.inference_mode(): dec.run(seqs, wrap)
print("largest", json.dumps({k: float(f"{v:.4g}") for k, v in high.items()}))
