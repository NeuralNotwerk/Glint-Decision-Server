"""Nemotron-3.5-Decision (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) on CPU: the release's own request code
(decision_utils.py: prepare_decisions, label tokens) and its trunk's own layers (transformers' Ministral3DecoderLayer,
two-way attention), in full precision or with calibrated integer GEMMs simulated exactly. Shared by every script in this
folder. The integer format is ../d1q.py's.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go.

The model has 8.49 billion parameters (34 GB in float32), so no script here holds it whole: `Decider.run` takes every
request through layer 0, then every request through layer 1, and so on, reading one layer's weights at a time from the
release's files. Float32 holds the release's bfloat16 weights exactly. What stays in memory is one layer (1 GB), the
embedding and head rows, and the hidden state of every token in flight (16 KB a token; `BATCH_TOKENS` bounds it).
`ref.py --release` runs the release's own class instead, for the comparison."""
import importlib.util, json, math, os, sys, time
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import d1q, formats  # noqa: E402  the format: rotation, quantizer
_s = importlib.util.spec_from_file_location("decider4b_dq", os.path.join(os.path.dirname(HERE), "decider4b", "dq.py"))
_d = importlib.util.module_from_spec(_s); _s.loader.exec_module(_d)
gptq, best_alpha, gds_answer_of = _d.gptq, _d.best_alpha, _d.gds_answer     # the solver and step search for matrices this wide

WORK = os.environ.get("DQ_WORK", "/work")
BUNDLE = os.environ.get("DQ_BUNDLE", "")
REPO = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
REV = os.path.basename(os.path.normpath(BUNDLE))
LAYOUT = "state_sees_own_question"      # the release's default: one two-way sequence per question
STREAM = bool(os.environ.get("DQ_STREAM"))     # hidden states in a mapped file, the feed-forward product in place: same bits, less memory
DEVICE = os.environ.get("DQ_DEVICE", "")       # cuda: the layer, the solver and the simulation run there, one sequence at a time; hidden states stay in host memory
BATCH_TOKENS = int(os.environ.get("DQ_BATCH_TOKENS", "400000"))


def release():
    """The release's modeling and request modules, imported from its folder as one package."""
    if "nemotron_release" not in sys.modules:
        import types
        p = types.ModuleType("nemotron_release"); p.__path__ = [BUNDLE]; sys.modules["nemotron_release"] = p
    import importlib
    return importlib.import_module("nemotron_release.modeling_nemotron_decision"), importlib.import_module("nemotron_release.decision_utils")


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BUNDLE)


def settings():
    """decision.json with decision_template.jinja, through the release's own loader and checks."""
    return release()[1].DecisionConfig.from_pretrained(BUNDLE)


def prepare(tok, cfg, request, positions=262144):
    """The release's prepare_decisions: one batch per question, or ValueError where the release refuses."""
    try:
        out = release()[1].prepare_decisions(request, tok, cfg, positions)
    except (TypeError, UnicodeEncodeError) as e:
        raise ValueError(f"{type(e).__name__}: {e}") from e
    assert cfg.decision_attention_layout == LAYOUT and all(b.model_inputs["marks"] == [b.model_inputs["input_ids"].shape[1]] for b in out)
    return out


def gds_answer(q, p):
    """The answer object in the shape `gds` serves, from the option probabilities in the release's order."""
    return gds_answer_of({"type": q["type"], "keys": q["options"], "legend": {str(i): d for i, d in enumerate(q["descriptions"])}}, p)


class Weights:
    """The release's tensors by name, read when asked for."""
    def __init__(self):
        from safetensors import safe_open
        idx = os.path.join(BUNDLE, "model.safetensors.index.json")
        if os.path.exists(idx): self.where = json.load(open(idx))["weight_map"]
        else:
            with safe_open(os.path.join(BUNDLE, "model.safetensors"), "pt") as f: self.where = {k: "model.safetensors" for k in f.keys()}
        self.files = {n: safe_open(os.path.join(BUNDLE, n), "pt") for n in sorted(set(self.where.values()))}
    def __call__(self, name, dtype=torch.float32): return self.files[self.where[name]].get_tensor(name).to(dtype)
    def rows(self, name, ids): s = self.files[self.where[name]].get_slice(name); return torch.stack([s[int(i)] for i in ids])


# Which matrices become integer GEMMs. Everything else stays float: the token embedding, the head's label rows, every
# RMSNorm, the rotary embedding and query scale, and the attention products.
GROUP_OF = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "self_attn.o_proj": "attn_out",
            "mlp.gate_proj": "ffn_in", "mlp.up_proj": "ffn_in", "mlp.down_proj": "ffn_mid"}


def expanded():
    """On a card, repeat the key and value heads instead of asking for grouped attention: in float32 that has only the
    kernel that forms all scores at once, 98 GB for 28,673 tokens. The same sums, by a kernel that does not keep them."""
    from transformers.integrations import sdpa_attention
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False


class Decider:
    def __init__(self, threads=None):
        if DEVICE: expanded()
        from transformers.models.ministral3 import modeling_ministral3 as mm
        from transformers import AutoConfig
        if threads: torch.set_num_threads(threads)
        self.mm, self.tok, self.cfg, self.w = mm, tokenizer(), settings(), Weights()
        c = AutoConfig.from_pretrained(BUNDLE); assert c.model_type == "ministral3" and c.sliding_window is None and not c.tie_word_embeddings
        c.is_causal = False; c._attn_implementation = "sdpa"; self.config = c
        self.rotary = mm.Ministral3RotaryEmbedding(c)
        assert self.rotary.attention_scaling == 1.0, "the graph has no factor on cos and sin"
        self.norm = mm.Ministral3RMSNorm(c.hidden_size, eps=c.rms_norm_eps); self.norm.weight.data = self.w("model.norm.weight")
        from transformers.decision import label_token_ids
        self.labels = {k: label_token_ids(self.tok, tuple(v)) for k, v in self.cfg.labels.items()}
        self.label_ids = sorted({i for v in self.labels.values() for i in v})      # the head rows a file keeps, in this order
        self.head = self.w.rows("lm_head.weight", self.label_ids).float()
        self.watch = None      # called with (stage name, tensor) to look at intermediate sizes

    def layer(self, i):
        """The release's layer i, in float32, attention told to look both ways as NemotronForDecision does."""
        with torch.device("meta"): layer = self.mm.Ministral3DecoderLayer(self.config, i)
        layer.load_state_dict({k: self.w(f"model.layers.{i}.{k}") for k in layer.state_dict()}, strict=True, assign=True)
        layer.self_attn.is_causal = False
        if STREAM:
            def forward(x, m=layer.mlp): h = m.act_fn(m.gate_proj(x)); h *= m.up_proj(x); return m.down_proj(h)
            layer.mlp.forward = forward
        return layer.to(DEVICE).eval() if DEVICE else layer.eval()

    def run(self, seqs, wrap=None, first=0, hidden=None):
        """Logits of the kept head rows at the last token of every sequence. `wrap(i, layer)` may replace a layer's
        linears; it returns (before a sequence, after the layer) callbacks. `hidden`: every sequence's state before layer `first`,
        to continue an interrupted run."""
        hs = hidden
        if hs is None: emb = self.w("model.embed_tokens.weight", torch.bfloat16); hs = (emb[torch.tensor(s)].float()[None] for s in seqs)
        if STREAM: hs = self.mapped(hs, seqs)
        elif hidden is None: hs = list(hs)
        emb = None
        for i in range(first, self.config.num_hidden_layers):
            layer = self.layer(i); before, after = wrap(i, layer) if wrap else (None, None)
            for k, h in enumerate(hs):
                pos = torch.arange(h.shape[1])[None]
                if before: before(k)
                turn = self.rotary(h, pos)
                if DEVICE: y = layer(h.to(DEVICE), attention_mask=None, position_ids=pos.to(DEVICE), position_embeddings=tuple(t.to(DEVICE) for t in turn)).cpu()
                else: y = layer(h, attention_mask=None, position_ids=pos, position_embeddings=turn)
                if STREAM: h[:] = y; del y
                else: hs[k] = y
            if after: after()
            if self.watch: self.watch(i, hs)
            del layer
        out = []
        for h in hs:
            logits = self.norm(h[0, -1:]).float() @ self.head.T
            if not torch.isfinite(logits).all(): raise RuntimeError("non-finite logits")
            out.append(logits[0])
        return out

    def mapped(self, hs, seqs):
        """The hidden states as views of one mapped file (removed from the folder at once, gone with the process)."""
        d, n = self.config.hidden_size, sum(map(len, seqs)); os.makedirs(WORK, exist_ok=True); path = os.path.join(WORK, f"hidden.{os.getpid()}.bin")
        open(path, "wb").close(); os.truncate(path, 4 * n * d); flat = torch.from_file(path, shared=True, size=n * d, dtype=torch.float32).view(1, n, d); os.unlink(path)
        out, at = [], 0
        for h in hs: out.append(flat[:, at:at + h.shape[1]]); out[-1][:] = h; at += h.shape[1]
        return out

    def answers(self, requests, wrap=None):
        """[{"answers", "usage"}] or ValueError objects, one per request."""
        out, seqs, at = [], [], []
        for r in requests:
            try: batches = prepare(self.tok, self.cfg, r, self.config.max_position_embeddings)
            except ValueError as e: out.append(e); continue
            out.append({"answers": {}, "usage": {"input_tokens": sum(b.model_inputs["input_ids"].numel() for b in batches), "output_tokens": 0}})
            for b in batches: at.append((out[-1], b)); seqs.append(b.model_inputs["input_ids"][0].tolist())
        row = {t: i for i, t in enumerate(self.label_ids)}
        for (res, b), logits in zip(at, self.run(seqs, wrap)):
            q = b.questions[0]; ids = b.model_inputs["candidate_ids"][0]
            score = logits[[row[t] for t in ids]] / self.cfg.temperature.get(q["type"], 1.0)
            res["answers"][q["name"]] = gds_answer(q, score.softmax(-1).tolist())
        return out


def batches_of(rows, tokens_of):
    """Rows cut into groups whose sequences hold at most BATCH_TOKENS tokens together."""
    group, n = [], 0
    for r in rows:
        t = tokens_of(r)
        if group and n + t > BATCH_TOKENS: yield group; group, n = [], 0
        group.append(r); n += t
    if group: yield group


def tokens_of(dec):
    def f(r):
        try: return sum(b.model_inputs["input_ids"].numel() for b in prepare(dec.tok, dec.cfg, r["request"], dec.config.max_position_embeddings))
        except ValueError: return 0
    return f


def answer_all(dec, rows, out_path, log=None, wrap=None):
    """Answers as JSON lines {"id", "answers", "usage", "seconds"} (seconds: the group's time shared by tokens); a
    request the release refuses goes to <out>.refused. Resumes from what both files already hold."""
    ref_path = out_path + ".refused"; done = set(); os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    for p in (out_path, ref_path):
        if os.path.exists(p): done |= {json.loads(l)["id"] for l in open(p)}
    rows = [r for r in rows if r["id"] not in done]; t0 = time.time(); n = 0; L = dec.config.num_hidden_layers
    if log and not dec.watch: dec.watch = lambda i, hs: print(f"{log} group after {n}/{len(rows)} requests: layer {i + 1}/{L}, {sum(h.shape[1] for h in hs)} tokens, {time.time() - t0:.0f}s", flush=True)
    with open(out_path, "a") as f, open(ref_path, "a") as fr, torch.inference_mode():
        for group in batches_of(rows, tokens_of(dec)):
            t = time.time(); res = dec.answers([r["request"] for r in group], wrap); secs = time.time() - t
            total = sum(x["usage"]["input_tokens"] for x in res if isinstance(x, dict)) or 1
            for r, x in zip(group, res):
                if isinstance(x, ValueError): fr.write(json.dumps({"id": r["id"], "refused": str(x)[:200]}) + "\n")
                else: f.write(json.dumps({"id": r["id"], **x, "seconds": round(secs * x["usage"]["input_tokens"] / total, 3)}) + "\n")
            f.flush(); fr.flush(); n += len(group)
            if log: print(f"{log} {n}/{len(rows)} {total} tokens {time.time() - t0:.0f}s", flush=True)


def read_rows(path): return [json.loads(l) for l in open(path)]


# ---------------------------------------------------------------------------------------------------------
def wrap_layer(i, layer):
    """Replace a layer's weight linears with d1q.QLinear. Returns ({name: QLinear}, {group name: Group})."""
    q, groups = {}, {}
    for n, mod in list(layer.named_modules()):
        if not isinstance(mod, nn.Linear): continue
        assert mod.bias is None and n in GROUP_OF
        gname = f"L{i}.{GROUP_OF[n]}"; g = groups.setdefault(gname, d1q.Group(gname, mod.in_features))
        ql = d1q.QLinear(mod, g, f"L{i}.{n}"); parent, leaf = n.rsplit(".", 1)
        setattr(layer.get_submodule(parent), leaf, ql); q[ql.name] = ql; g.fan += 1
    if DEVICE:
        for g in groups.values(): g.s = g.s.to(DEVICE)
    return q, groups


def fresh(groups):
    """Forget the input kept from the previous sequence."""
    for g in groups.values(): g._seen = None; g._last = None


def cache_path(name, w, a): return os.path.join(WORK, "builds", "cache", f"{name}.w{w}a{a}.pt")

def choose(cfg, gname): return _d.choose(cfg, gname)


def integer(cfg, keep=None):
    """A `wrap` for Decider.run that puts a configuration's calibrated integer weights in (exact simulation: values on
    the integer grid, in the rotated basis). keep(i, q, groups) may take hold of the layer's parts."""
    def wrap(i, layer):
        q, groups = wrap_layer(i, layer)
        for gname, g in groups.items():
            w, a = choose(cfg, gname)
            for ql in [x for x in q.values() if x.group is g]: formats.install(ql, w, a, torch.load(cache_path(ql.name, w, a)), bool(keep))
        if DEVICE:
            for ql in q.values(): ql.qweight = ql.qweight.to(DEVICE)
        if keep: keep(i, q, groups)
        return (lambda k: fresh(groups)), None
    return wrap
