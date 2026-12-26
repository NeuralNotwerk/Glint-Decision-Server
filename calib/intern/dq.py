"""Intern-Decision (internlm/Intern-Decision-4B, -2B, -0.8B) on CPU: the release's own `inference.py` around HF
transformers, in full precision or with calibrated integer GEMMs simulated exactly.

The trunk is the decider4b family's (Qwen3.5), so the naming of the GEMM inputs, the integer simulation, the solver
and the equalisation are that folder's `dq.py`, taken from there; this file adds what differs: loading the release,
a request as one causal chain, and the answers. `run.py` runs that folder's scripts on this adapter.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go;
DQ_THREADS = an upper bound on the threads any script asks for."""
import importlib.util, json, os, sys, time
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))
import d1q  # noqa: E402
_spec = importlib.util.spec_from_file_location("dq_qwen35", os.path.join(os.path.dirname(_here), "decider4b", "dq.py"))
base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(base)
# the parts of the Qwen3.5 trunk both families share
from dq_names import *  # noqa: E402,F401,F403
for _n in SHARED: globals()[_n] = getattr(base, _n)  # noqa: F405

WORK, BUNDLE, EQ = base.WORK, base.BUNDLE, base.EQ
REV = os.path.basename(os.path.normpath(BUNDLE))


class Group(d1q.Group):
    """A GEMM input. Statistics from a pass over a whole request: its last rows (the end of the schema and the answer
    skeleton, which the answers are read from) up to 320, and 256 random rows before them."""
    def collect(self, x):
        rows = x.reshape(-1, self.d); n = rows.shape[0]; tail = max(n - 320, 0)
        early = torch.randperm(tail)[:256]; r = d1q.rotate(rows[torch.cat([early, torch.arange(tail, n)])].float(), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        pick = torch.randint(len(early), r.shape[0], (6,))
        if len(early): pick = torch.cat([torch.randint(0, len(early), (4,)), pick])
        self.samples.append(r[pick].half())
base.Group = Group      # wrap() builds its groups from this


def release():
    """The release's `inference.py`, as shipped."""
    spec = importlib.util.spec_from_file_location("intern_inference", os.path.join(BUNDLE, "inference.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["intern_inference"] = m; spec.loader.exec_module(m)
    return m


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BUNDLE, local_files_only=True)


def gds_refuses(request):
    """What `gds` refuses although the release answers it (docs/intern.md, "Differences from the release")."""
    for k in ("images", "image", "media", "videos"):
        if request.get(k): raise ValueError(f"gds: {k} is not served")
    for q in request["questions"].values():
        if q.get("multiple"): raise ValueError("gds: multiple choice is not served")
        if q["type"] == "score" and isinstance(q["criteria"], dict): raise ValueError("gds: score levels as an object are not served")


class Text:
    """The release's request code with its tokenizer and no model. HFBackend.__init__ is not called: it needs the image
    processor (torchvision), which a text request never reaches."""
    def __init__(self):
        self.mod = release(); m = self.mod
        self.backend = b = m.HFBackend.__new__(m.HFBackend)
        b.tokenizer = tokenizer(); b.marker_id = b.tokenizer.convert_tokens_to_ids(m.DECISION_TOKEN); b.max_length = 8192
        b.device = torch.device("cpu"); b.processor = None
        assert m.DECISION_TOKEN in b.tokenizer.get_added_vocab()
        self.symbols = []
        for s in m.ANSWER_SYMBOLS:
            ids = b.tokenizer.encode(s, add_special_tokens=False); assert len(ids) == 1; self.symbols.append(ids[0])

    def encode(self, request):
        """(compiled, ids, answer positions); raises ValueError where the release does, and where gds does."""
        row = self.mod.validate_request(request); gds_refuses(request)
        compiled, batch, positions = self.backend.encode(row)
        return compiled, batch["input_ids"][0].tolist(), positions.tolist()


def gds_answer(a):
    """One answer of the release in the shape `gds` serves (src/readout.rs). A score is the median level there; the
    release gives the expected value, which the probabilities still hold."""
    p = a["probabilities"]; v = list(p.values())
    if a["type"] == "noul": return {"type": "noul", "noul": p["yes"]}
    if a["type"] == "choice":
        return {"type": "choice", "choice": max(p, key=p.get), "probabilities": p, "confidence": max(v)}
    mass, median = 0.0, len(v) - 1
    for i, x in enumerate(v):
        mass += x / (sum(v) or 1.0)
        if mass >= 0.5: median = i; break
    return {"type": "score", "score": float(median), "legend": a["legend"], "probabilities": p, "confidence": max(v)}


class Decider(Text):
    """The release's DecisionEngine in float32 (which holds its bfloat16 weights exactly)."""
    def __init__(self, threads=None):
        super().__init__()
        from transformers import Qwen3_5ForConditionalGeneration
        cap = int(os.environ.get("DQ_THREADS", 0)) or threads
        if threads: torch.set_num_threads(min(threads, cap))
        m = self.mod
        full = Qwen3_5ForConditionalGeneration.from_pretrained(BUNDLE, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa").eval()
        full.model.visual = None                     # text requests only
        self.full, self.model = full, full.model.language_model
        self.backend.model = full; full.register_forward_pre_hook(lambda *_: self.on_pass and self.on_pass("chain"))
        self.engine = e = m.DecisionEngine.__new__(m.DecisionEngine)
        e.temperature = m.validate_temperature(m.DEFAULT_TEMPERATURE); e.backend_name = "hf"; e.backend = self.backend; e.tokenizer = self.backend.tokenizer
        self.temperature = e.temperature
        c = self.model.config
        base.HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
        assert full.get_output_embeddings().weight is self.model.embed_tokens.weight, "the output matrix is not the embedding"
        if EQ: base.equalize(self.model, torch.load(EQ)["d"])
        self.groups = {}; self.on_pass = None        # set by wrap()

    def answer(self, request):
        self.encode(request)                         # gds's refusals too
        out = self.engine.predict(request)
        return {"answers": {k: gds_answer(a) for k, a in out["answers"].items()}, "usage": {"input_tokens": out["usage"]["input_tokens"], "output_tokens": 0}, "release": out["answers"]}


def arch():
    """The manifest's `arch`: the release's own text config, whether the embedding is the output matrix, and what the
    request code needs."""
    cfg = json.load(open(os.path.join(BUNDLE, "config.json"))); a = dict(cfg["text_config"]); m = release()
    a["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", a.get("tie_word_embeddings", False)))
    a["intern"] = {"temperature": m.DEFAULT_TEMPERATURE, "max_tokens": 8192, "max_questions": 16}
    return a, m.MODEL_NAME
