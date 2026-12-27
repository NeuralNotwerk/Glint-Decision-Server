"""d1-3B (LiquidAI/d1-3B, LFM2.5 trunk) on CPU: the release's own code (runner.SystemOne over hybrid.LanguageModel),
in full precision or with calibrated integer GEMMs simulated exactly. Shared by every script in this folder. The
integer format is ../d1q.py's, the solver for wide matrices ../decider4b/dq.py's.

Environment: LQ_BUNDLE = the release's snapshot folder; LQ_WORK = where statistics, builds and outputs go.

The release folder is imported as a package, so its relative imports work; nothing is written into it. One request is
one pass, as the release runs it: a lone question as one chain, several as a tree (the state, then every question
continuing from its end)."""
import importlib, json, math, os, re, sys, time, types
import torch, torch.nn as nn

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "decider4b"))
import d1q  # noqa: E402  the format: rotation, quantizer
from dq import best_alpha, gptq  # noqa: E402,F401  the same solver with its one costly step in float32

WORK = os.environ.get("LQ_WORK", "/work")
BUNDLE = os.path.normpath(os.environ["LQ_BUNDLE"]) if os.environ.get("LQ_BUNDLE") else ""
REPO, REV = "LiquidAI/d1-3B", os.path.basename(BUNDLE)
LICENSE = "LFM Open License v1.0 (the release's; base model LiquidAI/LFM2.5-VL-3B)"


def release(name):
    """A module of the release (prompt, runner, api, modeling_d1 ...)."""
    if "d1_3b" not in sys.modules:
        pkg = types.ModuleType("d1_3b"); pkg.__path__ = [BUNDLE]; sys.modules["d1_3b"] = pkg
    return importlib.import_module("d1_3b." + name)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BUNDLE)


def questions_of(request):
    return {n: release("prompt").as_question(q) for n, q in request["questions"].items()}


class Recorder(nn.Module):
    """Stands in for the model: keeps the token ids the release's runner hands it and answers zeros."""
    def __init__(self, cfg):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1)); self.vocab = cfg["text_config"]["vocab_size"]
        self.config = types.SimpleNamespace(_name_or_path=BUNDLE, model_type=cfg["model_type"]); self.calls = []
    def forward(self, input_ids, logits_to_keep):
        assert logits_to_keep == 1
        self.calls.append((input_ids[0].tolist(), [])); return types.SimpleNamespace(logits=torch.zeros(1, 1, self.vocab))
    def answer(self, trunk, packed, lengths):
        rows, at = [], 0
        for n in lengths.tolist(): rows.append(packed[at:at + n].tolist()); at += n
        self.calls.append((trunk[0].tolist(), rows)); return torch.zeros(len(rows), self.vocab)


def sequence(trunk, rows):
    """One model call as `gds tokens` prints a sequence: ids, state length, each token's question, answer positions."""
    if not rows: return {"ids": trunk, "state": len(trunk), "group": [-1] * len(trunk), "ends": [len(trunk) - 1]}
    ids, group, ends = list(trunk), [-1] * len(trunk), []
    for k, r in enumerate(rows): ids += r; group += [k + 1] * len(r); ends.append(len(ids) - 1)
    return {"ids": ids, "state": len(trunk), "group": group, "ends": ends}


def gds_answer(q, p):
    """The answer object in the shape `gds` serves (src/readout.rs). The release differs in one field: its score is
    the expected level, gds gives the median level for every family; the probabilities are the same."""
    if q.type == "noul": return {"type": "noul", "noul": p[0]}
    best = max(range(len(p)), key=p.__getitem__)
    if q.type == "choice":
        names = list(q.criteria); return {"type": "choice", "choice": names[best], "probabilities": dict(zip(names, p)), "confidence": p[best]}
    mass, median = 0.0, len(p) - 1
    for i, v in enumerate(p):
        mass += v / (sum(p) or 1.0)
        if mass >= 0.5: median = i; break
    return {"type": "score", "score": float(median), "legend": {str(i): t for i, t in enumerate(q.criteria)},
            "probabilities": {str(i): v for i, v in enumerate(p)}, "confidence": p[best]}


class Decider:
    def __init__(self, threads=None):
        if threads: torch.set_num_threads(threads)
        self.model = release("modeling_d1").D1Model.from_pretrained(BUNDLE, dtype=torch.float32, attn_implementation="sdpa").eval()
        self.tok = tokenizer()
        self.runner = release("runner").SystemOne(model=self.model, tokenizer=self.tok, device="cpu")
        self.lm = self.model.model.language_model
        self.groups = {}
        self.trunk = 0       # tokens of the pass that belong to the state (set per request, for the statistics)

    def probabilities(self, request):
        """Per question: option probabilities in the release's order, and the tokens read."""
        for g in self.groups.values(): g._last = None; g._seen = None
        qs = list(questions_of(request).values()); state = request.get("state")
        if self.groups:
            n = lambda t: len(self.tok.encode(t, add_special_tokens=False)); pr = release("prompt")
            self.trunk = n(pr.prefix_text(self.tok, state, self.runner.bos))
            for g in self.groups.values(): g.trunk = self.trunk
        [(probs, read)] = self.runner.run([(state, qs, ())])
        if not all(math.isfinite(v) for p in probs for v in p): raise FloatingPointError("a probability is not finite")
        return probs, read

    def answer(self, request):
        probs, read = self.probabilities(request)
        return {"answers": {n: gds_answer(q, p) for (n, q), p in zip(questions_of(request).items(), probs)},
                "usage": {"input_tokens": read, "output_tokens": 0}}


def answer_all(dec, rows, out_path, log=None):
    """Answers as JSON lines {"id", "answers", "usage", "seconds"}. Resumes from what the file already holds."""
    done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set(); t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "a") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = time.time(); out = dec.answer(r["request"])
            f.write(json.dumps({"id": r["id"], **out, "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
            if log and i % 10 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


def read_rows(path):
    rows = [json.loads(l) for l in open(path)]
    return [r if "request" in r else {"id": str(i), "request": r} for i, r in enumerate(rows)]


# ---------------------------------------------------------------------------------------------------------
# Which matrices become integer GEMMs: every weight matrix of a layer. Float: the token embedding (also the output
# table), every RMSNorm, the three convolution taps per channel, the attention products.
GROUP_OF = {"conv.in_proj": "conv_in", "conv.out_proj": "conv_out", "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in",
            "self_attn.v_proj": "attn_in", "self_attn.out_proj": "attn_out", "feed_forward.w1": "ffn_in", "feed_forward.w3": "ffn_in",
            "feed_forward.w2": "ffn_mid"}


class Group(d1q.Group):
    """A GEMM input. Statistics of a pass: 256 rows of the state at random, and the last 320 rows after it (the
    questions and the tokens the answers are read at)."""
    trunk = 0
    def collect(self, x):
        rows = x.reshape(-1, self.d); n = rows.shape[0]; p = min(self.trunk, n)
        state = torch.randperm(p)[:256]; tail = torch.arange(max(p, n - 320), n)
        r = d1q.rotate(rows[torch.cat([state, tail])].float(), self.s); self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        pick = torch.cat([torch.randint(0, len(state), (4,)) if len(state) else torch.arange(0), len(state) + torch.randint(0, len(tail), (6,)) if len(tail) else torch.arange(0)])
        self.samples.append(r[pick].half())


def wrap(dec, only=None):
    """Replace the trunk's weight linears with d1q.QLinear (those whose GEMM input matches the regex `only`)."""
    q, groups = {}, {}
    for i, layer in enumerate(dec.lm.layers):
        for n, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear): continue
            gname = f"L{i}.{GROUP_OF[n]}"
            if only and not re.search(only, gname): continue
            assert mod.bias is None and mod.in_features % 128 == 0, (n, mod)
            g = groups.setdefault(gname, Group(gname, mod.in_features)); ql = d1q.QLinear(mod, g, f"L{i}.{n}")
            setattr(layer.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], ql); q[ql.name] = ql; g.fan += 1
    dec.groups = groups
    return q, groups


def cache_path(name, w, a): return os.path.join(WORK, "builds", "cache", f"{name}.w{w}a{a}.pt")


def choose(cfg, gname):
    """(weight bits, activation bits) of a GEMM input under {"default": [w, a], "overrides": [[regex, [w, a]], ...]}."""
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a


def install(q, groups, cfg, keep_codes=False):
    """Put a configuration's calibrated integer weights into the wrapped model; the float weights are dropped."""
    for gname, g in groups.items():
        w, a = choose(cfg, gname); g.mode, g.bits, g._last = "quant", a, None
        for ql in [x for x in q.values() if x.group is g]:
            c = torch.load(cache_path(ql.name, w, a)); ql.qweight = c["codes"].float() * c["scale"][:, None]; ql.lin = None; g.alpha = c["alpha"]
            if keep_codes: ql.codes, ql.scale = c["codes"], c["scale"]


def versions():
    import tokenizers, transformers, numpy
    return {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "numpy": numpy.__version__}
