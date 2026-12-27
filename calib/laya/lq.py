"""The laya encoder checkpoints (convaiinnovations/laya and its siblings) on CPU: the release's own request code and
model (rl_common.py: build_sequence, DecisionModel around transformers' ModernBertModel) in float32, or with
calibrated integer GEMMs simulated exactly. Shared by every script in this folder. The format is ../d1q.py's.

Environment: LQ_BUNDLE = the checkpoint's folder (rl_agent_config.json, encoder/, tokenizer/, model.safetensors);
LQ_CODE = the folder that holds rl_common.py, when it is not LQ_BUNDLE (the bundled sibling checkpoints);
LQ_WORK = where statistics, builds and outputs go; LQ_REPO = the source recorded in a model file.

Every question is a sequence of its own: the model is an encoder, a state's hidden values depend on the question in
front of it. The release pads a request's questions into one batch; here they run one at a time (selftest.py measures
that this changes nothing but float rounding)."""
import json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import d1q, formats  # noqa: E402  the format: rotation, quantizer, GPTQ

WORK = os.environ.get("LQ_WORK", "/work")
BUNDLE = os.path.normpath(os.environ.get("LQ_BUNDLE", "."))
CODE = os.environ.get("LQ_CODE", BUNDLE)
REPO = os.environ.get("LQ_REPO", "convaiinnovations/laya")
REV = os.path.basename(BUNDLE)
PACK = 8192     # rows of one pass: src/family/laya/prompt.rs packs a request's questions the same way


def runtime():
    """The release's request code and model."""
    if CODE not in sys.path: sys.path.append(CODE)
    import rl_common
    return rl_common


def config(): return json.load(open(os.path.join(BUNDLE, "rl_agent_config.json")))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(BUNDLE, "tokenizer"))


# What `gds` refuses for every family (src/contract.rs) and the release would answer or crash on.
def contract(request):
    def need(ok, why):
        if not ok: raise ValueError(why)
    need(isinstance(request, dict), "the request is an object")
    need(not request.get("media") and not request.get("image"), "media")
    qs = request.get("questions"); need(isinstance(qs, dict) and qs, "questions")
    for q in qs.values():
        need(isinstance(q, dict) and q.get("type") in ("noul", "choice", "score"), "type")
        need(isinstance(q.get("instructions"), str) and q["instructions"].strip(), "instructions")
        need(q.get("multiple") in (None, False) and not {"max", "step", "range"} & set(q), "a typed answer's field")
        c = q.get("criteria")
        if q["type"] == "noul": need(c is None or isinstance(c, dict), "criteria")
        elif q["type"] == "score": need(isinstance(c, list) and 2 <= len(c) <= 10 and all(isinstance(x, str) for x in c), "criteria")
        elif isinstance(c, list): need(c and all(isinstance(x, str) for x in c), "criteria")
        else: need(isinstance(c, dict) and c and all(v is None or isinstance(v, str) for v in c.values()), "criteria")


def prepare(tok, cfg, request):
    """rl_agent_api.RLAgent.system_one up to the model: per question (id, internal question, ids, marker positions)."""
    rl = runtime(); contract(request); out = []
    for qid, qd in request["questions"].items():
        crit = qd.get("criteria")
        if qd["type"] == "choice" and isinstance(crit, list): crit = {c: None for c in crit}
        q = {"t": qd["type"], "ins": qd["instructions"] if isinstance(qd["instructions"], str) else json.dumps(qd["instructions"]), "crit": crit}
        try: ids, markers = rl.build_sequence(tok, request.get("state"), q, cfg["max_len"], cfg["head_max_len"])
        except (TypeError, AttributeError) as e: raise ValueError(f"the release crashes: {e}") from e
        if len(markers) != len(rl.render_options(q)): raise ValueError("options do not fit")
        out.append((qid, q, ids, markers))
    return out


def temperature(cfg, q, k):
    rl = runtime(); t = rl.QTYPES[q["t"]]
    return cfg.get("temperature_by_options", {}).get(rl.temp_bucket(t, k), cfg.get("temperature", [1.0, 1.0, 1.0])[t])


def gds_answer(q, p):
    """The answer in the shape `gds` serves (src/readout.rs). A score is the median level there, the mean in the release."""
    if q["t"] == "noul": return {"type": "noul", "noul": p[1]}
    best = max(range(len(p)), key=p.__getitem__)
    if q["t"] == "choice":
        keys = list(q["crit"]); return {"type": "choice", "choice": keys[best], "probabilities": dict(zip(keys, p)), "confidence": p[best]}
    mass, median = 0.0, len(p) - 1
    for i, v in enumerate(p):
        mass += v / (sum(p) or 1.0)
        if mass >= 0.5: median = i; break
    return {"type": "score", "score": float(median), "legend": {str(i): c for i, c in enumerate(q["crit"])},
            "probabilities": {str(i): v for i, v in enumerate(p)}, "confidence": p[best]}


class HeadLayer(nn.Module):
    """torch.nn.TransformerEncoderLayer (norm_first, ReLU) written out, sharing its weights, so that its four matrix
    products are modules that can be replaced. One unpadded sequence, no mask."""
    def __init__(self, layer):
        super().__init__(); a = layer.self_attn; d = a.embed_dim; self.heads = a.num_heads
        def lin(w, b): m = nn.Linear(1, 1); m.in_features, m.out_features, m.weight, m.bias = w.shape[1], w.shape[0], w, b; return m
        self.norm1, self.norm2, self.linear1, self.linear2, self.out_proj = layer.norm1, layer.norm2, layer.linear1, layer.linear2, a.out_proj
        self.in_proj = lin(a.in_proj_weight, a.in_proj_bias)
    def forward(self, x):
        n, d = x.shape[1], x.shape[2]
        q, k, v = [t.view(1, n, self.heads, -1).transpose(1, 2) for t in self.in_proj(self.norm1(x)).chunk(3, -1)]
        x = x + self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, n, d))
        return x + self.linear2(F.relu(self.linear1(self.norm2(x))))


class Laya:
    def __init__(self, threads=None):
        from safetensors.torch import load_file
        rl = runtime()
        if threads: torch.set_num_threads(threads)
        self.cfg = config(); self.tok = tokenizer()
        self.model = rl.build_model(self.cfg, encoder_dir=os.path.join(BUNDLE, "encoder"))
        self.model.load_state_dict(load_file(os.path.join(BUNDLE, "model.safetensors")), strict=True); self.model.float().eval()
        self.head = nn.ModuleList(HeadLayer(l) for l in self.model.head.layers) if self.model.head is not None else nn.ModuleList()

    def logits(self, q, ids, markers):
        """One question alone, through the written-out head."""
        m = self.model; h = m.encoder(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long)).last_hidden_state
        h = h + m.type_emb.weight[runtime().QTYPES[q["t"]]]
        for l in self.head: h = l(h)
        return m.scorer(h[0, markers]).squeeze(-1)

    def release_logits(self, prepared):
        """All questions of a request the release's way: padded into one batch, its own forward()."""
        rl = runtime(); items = [{"ids": i, "markers": k, "qtype": rl.QTYPES[q["t"]], "target": [0.0] * len(k), "label": -1, "episode": 0,
                                  "ep_step": 0, "ep_len": 1, "src": "api"} for _, q, i, k in prepared]
        b = rl.collate_items([items], self.tok.pad_token_id)
        z, _ = self.model(b["input_ids"], b["attention_mask"], b["marker_pos"], b["marker_mask"], b["qtype"])
        return [z[r, :len(p[3])] for r, p in enumerate(prepared)]

    def answer(self, request, release=False):
        prep = prepare(self.tok, self.cfg, request); answers = {}
        zs = self.release_logits(prep) if release else [self.logits(q, i, k) for _, q, i, k in prep]
        for (qid, q, ids, markers), z in zip(prep, zs):
            if not torch.isfinite(z).all(): raise ValueError("non-finite logits")
            answers[qid] = gds_answer(q, (z.double() / temperature(self.cfg, q, len(markers))).softmax(-1).tolist())
        return {"answers": answers, "usage": {"input_tokens": sum(len(p[2]) for p in prep), "output_tokens": 0}}


def answer_all(m, rows, out_path, log=None, release=False):
    """Answers as JSON lines; a refused request goes to <out>.refused. Resumes from what both files hold."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done, t0 = set(), time.time()
    for p in (out_path, out_path + ".refused"):
        if os.path.exists(p): done |= {json.loads(l)["id"] for l in open(p)}
    with open(out_path, "a") as f, open(out_path + ".refused", "a") as fr, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = time.time()
            try:
                out = m.answer(r["request"], release)
                f.write(json.dumps({"id": r["id"], **out, "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
            except ValueError as e: fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); fr.flush()
            if log and i % 20 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


def read_rows(path): return [json.loads(l) for l in open(path)]


# ---------------------------------------------------------------------------------------------------------
# Which matrices become integer GEMMs: the four of every trunk layer (L0 ..) and of every head layer (H0 ..). Float:
# the embedding, every LayerNorm, every bias, the attention products, the type vectors and the scorer.
GROUP_OF = {"attn.Wqkv": "attn_in", "attn.Wo": "attn_out", "mlp.Wi": "ffn_in", "mlp.Wo": "ffn_mid",
            "in_proj": "attn_in", "out_proj": "attn_out", "linear1": "ffn_in", "linear2": "ffn_mid"}
pad128 = lambda n: -(-n // d1q.BLOCK) * d1q.BLOCK


class Group(d1q.Group):
    """A GEMM input: its width in the container is the matrix's, padded with zero columns to a multiple of 128
    (2,624 -> 2,688 for ModernBERT-large). Statistics from every row: a sequence is at most a thousand or so."""
    def __init__(self, name, width): super().__init__(name, pad128(width)); self.width = width
    def pad(self, x): return x if self.width == self.d else F.pad(x, (0, self.d - self.width))
    def collect(self, x):
        r = d1q.rotate(self.pad(x.reshape(-1, self.width).float()), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        self.samples.append(r[torch.randint(0, r.shape[0], (8,))].half())


class QLinear(nn.Module):
    """A linear as an integer GEMM plus its float bias. group.mode: off (the float linear), collect, quant."""
    def __init__(self, lin, group, name): super().__init__(); self.lin, self.group, self.name, self.qweight, self.bias = lin, group, name, None, lin.bias
    def weight(self): return self.group.pad(self.lin.weight.detach().float())
    def rotated(self): return d1q.rotate_weight(self.weight(), self.group.s)
    def forward(self, x):
        g = self.group
        if g.mode == "off": return self.lin(x)
        if g.mode == "collect": g.collect(x); return self.lin(x)
        x = g.pad(x)
        if g.bits: _, step, codes = formats.encode(g, x); xr = codes * step
        else: xr = x if g.plain else d1q.rotate(x, g.s)
        return F.linear(xr, (self.weight() if g.plain else self.rotated()) if self.qweight is None else self.qweight, self.bias)


def wrap(m):
    """Replace the matrices with QLinear. Returns ({name: QLinear}, {group name: Group}); one group per matrix."""
    q, groups = {}, {}
    for pre, layers in (("L", m.model.encoder.layers), ("H", m.head)):
        for i, layer in enumerate(layers):
            for n, mod in list(layer.named_modules()):
                if n not in GROUP_OF: continue
                g = groups[f"{pre}{i}.{GROUP_OF[n]}"] = Group(f"{pre}{i}.{GROUP_OF[n]}", mod.weight.shape[1])
                ql = q[f"{pre}{i}.{n}"] = QLinear(mod, g, f"{pre}{i}.{n}")
                setattr(layer.get_submodule(n.rpartition(".")[0]), n.rpartition(".")[2], ql)
    return q, groups


def cache_path(name, w, a): return os.path.join(WORK, "builds", "cache", f"{name}.w{w}a{a}.pt")


def choose(cfg, gname):
    """(weight bits, activation bits) of a GEMM input under {"default": [w, a], "overrides": [[regex, [w, a]], ...]}."""
    import re
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a


def install(q, groups, cfg, act_float="", weight_float=""):
    """A configuration's calibrated weights into the wrapped model. The two patterns (ablate.py) leave the
    activations or the weights of matching inputs in float, for measurement only."""
    import re
    for ql in q.values():
        g = ql.group; w, a = choose(cfg, g.name); c = torch.load(cache_path(ql.name, w, a))
        if act_float and re.search(act_float, g.name): a = None
        if weight_float and re.search(weight_float, g.name): formats.setup(g, w, a, c["alpha"])
        else: formats.install(ql, w, a, c, keep=True)


def container_linears(name, c):
    """[(container name, solved entry)] of one calibrated matrix. The gated feed-forward matrix Wi [2n, d] becomes
    `mlp.act` (the GELU half) and `mlp.gate`, each with rows of zero codes added up to the padded width of Wo's input:
    an exact zero, which GELU and the gate leave a zero."""
    def grow(c):
        m = c["codes"].shape[0]; n = pad128(m) - m; fill = {"codes": 0, "scale": 1, "block_scale": 1}      # a zero row's block scales: any value
        return {**c, **{k: torch.cat([c[k], c[k].new_full((n, *c[k].shape[1:]), v)]) for k, v in fill.items() if k in c}} if n else c
    if name.endswith("mlp.Wi"):
        n = c["codes"].shape[0] // 2
        return [(name.replace("Wi", half), grow(formats.rows_of(c, slice(o, o + n)))) for half, o in (("act", 0), ("gate", n))]
    return [(name, grow(c) if name.endswith("linear1") else c)]


def best_alpha(samples, bits):
    """The step factor of least squared error on calibration rows (d1q.best_alpha with its grid continued upward for
    heavy-tailed inputs)."""
    x = samples.float(); best = (None, 1e30); centre = {4: 0.335, 8: 0.031}[bits]
    for f in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0, 2.4, 3.0, 3.6, 4.3, 5.2, 6.5, 8.0):
        c, st = d1q.quant_rows(x, centre * f, bits); err = ((c * st - x) ** 2).sum().item()
        if err < best[1]: best = (centre * f, err)
    return best[0], best[1] / (x ** 2).sum().item()
