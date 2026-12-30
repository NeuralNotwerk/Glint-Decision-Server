"""The pplx-decider releases on CPU: the release's own package in float32, or with calibrated integer GEMMs simulated
exactly. Everything about the trunk (GEMM inputs, solver, container names) is ../sensenova/dq.py's, which is the same
Qwen3.5 trunk with the same full attention; here are the release's loading, its sequences and its configuration.

Environment: DQ_BUNDLE = the release snapshot; DQ_WORK = statistics/builds/outputs; DQ_EQ = a file of `run.py eq`: the
channel equalisation of ../decider4b/dq.py (the same trunk), folded into the float model before the solve.
Releases: pplx-decider-flash v1.2 and v1.3, gavel-1-flash (package under source/src), THX-02 (package thx02).
LemonDecider has the same prompt and trunk in its own code (`Lemon` below).
Importing this module registers it as `dq`, so that ../sensenova's scripts run on it (run.py)."""
import importlib, importlib.util, json, os, sys, types
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); CALIB = os.path.dirname(HERE); sys.path.insert(0, CALIB)
_spec = importlib.util.spec_from_file_location("sensenova_dq", os.path.join(CALIB, "sensenova", "dq.py"))
trunk = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(trunk)
globals().update({k: v for k, v in vars(trunk).items() if not k.startswith("__")})
sys.modules["dq"] = sys.modules[__name__]

_spec = importlib.util.spec_from_file_location("dq_qwen35", os.path.join(CALIB, "decider4b", "dq.py"))
_qwen35 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_qwen35)
eq_expand, eq_shared, eq_stats = _qwen35.eq_expand, _qwen35.eq_shared, _qwen35.eq_stats

BUNDLE = os.environ.get("DQ_BUNDLE", "")
# .../models--ORG--NAME/snapshots/REVISION
_parts = os.path.normpath(BUNDLE).split(os.sep)
REV = _parts[-1]
REPO = next((p[len("models--"):].replace("--", "/") for p in _parts if p.startswith("models--")), _parts[-1])
FAMILY, ARCH, NAME = "pplx", "pplx_decider", "pplx-decider-flash-v1.3"        # LICENSE is the trunk adapter's: Apache-2.0 too
# prompt.rs has these as ESCAPES
ESCAPES = {"<|vision_start|>", "<|audio_start|>", "<|vision_end|>", "<|endoftext|>", "<|audio_end|>", "<|audio_pad|>",
           "<|image_pad|>", "<|video_pad|>", "<|im_end|>"}


def read(name):
    p = os.path.join(BUNDLE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def lemon(): return read("config.json")["model_type"] == "lemondecider_decision"


def release():
    """The release's package: its `protocol` and `model` modules."""
    root, name = (os.path.join(BUNDLE, "source", "src"), "pplx_decider") if os.path.isdir(os.path.join(BUNDLE, "source")) else (BUNDLE, "thx02")
    if root not in sys.path: sys.path.insert(0, root)
    return importlib.import_module(name + ".protocol"), importlib.import_module(name + ".model")


def config():
    """The manifest's `arch`, as `arch_of_release` in src/family/pplx/mod.rs makes it from a release folder."""
    c = read("config.json"); j, d = (c["joint_readout"], c) if lemon() else (read("joint_config.json"), read("decision_config.json"))
    text = c.get("backbone_config", c)["text_config"]
    return {"model_type": "pplx_decider", "text_config": text, "decision": {
        "protocol": j["version"], "attention_mode": d["attention_mode"], "pooling": d["pooling"], "temperature": d["temperature"],
        "max_length": c.get("max_input_length", 32768 if j["version"] == 4 else 262144), "strict": lemon(), "codes": d["codes"], "token_ids": d["token_ids"]}}


def lemon_module():
    spec = importlib.util.spec_from_file_location("lemon_model", os.path.join(BUNDLE, "model.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def encoder():
    """request -> the release's sequences, each with .keys, .counts, .input_ids and .markers. No weights are loaded."""
    from transformers import Qwen3VLProcessor
    proc = Qwen3VLProcessor.from_pretrained(BUNDLE, local_files_only=True)
    arch = config()["decision"]; limit = arch["max_length"]
    assert set(proc.tokenizer.all_special_tokens) == ESCAPES, "the tokenizer's special tokens are not the ones prompt.rs defuses"
    if not lemon():
        protocol, _ = release(); e = protocol.Encoder(proc, arch["codes"])
        return lambda request: e.plan(request, limit)
    m = lemon_module()
    dec = m.DecisionModel.__new__(m.DecisionModel); c = read("config.json"); marker = c["joint_readout"]["marker"]
    dec.rt, dec.processor, dec.tokenizer, dec.device = m._runtime(), proc, proc.tokenizer, "cpu"
    dec.config = types.SimpleNamespace(max_options=c["max_options"], codes=c["codes"]); dec.marker, dec.max_length = marker, limit
    dec.marker_id = proc.tokenizer.convert_tokens_to_ids(marker); dec._escape_tokens = sorted({*proc.tokenizer.all_special_tokens, marker}, key=len, reverse=True)
    def plan(request):
        state, questions = request.get("state", ""), request.get("questions")      # `predict`'s checks, before its forward pass
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 256 or any(not k for k in questions): raise ValueError("questions")
        json.dumps(state, allow_nan=False)
        for q in questions.values(): dec.rt.options(q, c["max_options"])
        return [types.SimpleNamespace(keys=tuple(part), counts=tuple(x["option_counts"].tolist()), input_ids=x["input_ids"][0],
                                      markers=x["readout_positions"][:, 1]) for part, x in dec._plan(state, questions, [])]
    return plan


def equalise(backbone):
    """DQ_EQ's scales into the float trunk. Its layers become float32 first, so that no scaled weight is rounded."""
    text = backbone.language_model; c = text.config
    _qwen35.HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
    if not EQ: return
    for p in text.layers.parameters(): p.data = p.data.float()
    _qwen35.equalize(text, torch.load(EQ)["d"])


def stats_path(gname):
    """The statistics of a GEMM input, for ../decider4b/eq.py."""
    base = os.path.join(WORK, "stats"); return os.path.join(base, json.load(open(os.path.join(base, "meta.json"))).get("generation", ""), f"{gname}.pt")


def Decider(threads=None):
    """What ../decider4b/eq.py loads: the same model, its trunk's layers at `.model.layers`."""
    dec = SenseNova(threads); dec.model.layers = dec.model.model.language_model.layers; return dec


class Deciding:
    """The release's `Decider` on CPU in float32, with the attributes ../sensenova's scripts read of theirs."""
    def __init__(self, threads=None):
        self.protocol, model = release()
        if STREAM: self.mapped(model)
        self.dec = model.Decider.from_pretrained(BUNDLE, device="cpu", cpu_threads=threads or 8)
        self.limit = config()["decision"]["max_length"]
        self.dec.backbone.visual = None          # text only: its memory is not needed
        if STREAM: lean(self.dec.backbone)
        equalise(self.dec.backbone)
        self.model = types.SimpleNamespace(model=self.dec.backbone, lm_head=self.dec.readout)
        self.proc = types.SimpleNamespace(encode=lambda r: [(c.keys, types.SimpleNamespace(inputs={"input_ids": c.input_ids})) for c in self.dec.encoder.plan(r, self.limit)])
        self.groups = {}

    @staticmethod
    def mapped(model):
        """The release's own loading, with the trunk left as its bfloat16 file for `lean`."""
        if hasattr(model, "_backbone"): load = model._backbone; model._backbone = lambda path, config, dtype: load(path, config, torch.bfloat16)
        else: cls = model.Qwen3_5Model; model.Qwen3_5Model = types.SimpleNamespace(from_pretrained=lambda *a, **k: cls.from_pretrained(*a, **{**k, "dtype": torch.bfloat16}))    # v1.2, THX-02

    def probabilities(self, request):
        """[(question id, probabilities)], one sequence of the release's at a time (no padding), and the usage."""
        chunks = self.dec.encoder.plan(request, self.limit); out = []
        for c in chunks:
            for g in self.groups.values(): g._last = g._seen = None
            for key, logits in zip(c.keys, self.dec.reference_logits([c])[0], strict=True):
                out.append((key, (torch.tensor(logits) / self.dec.temperature).softmax(-1).tolist()))
        return out, {"input_tokens": sum(c.length for c in chunks), "output_tokens": 0}

    def passes(self, request):
        """For calibrate_layers.py: (tokens, the release's own pass of them), one a sequence."""
        return [(c.length, lambda c=c: self.dec.reference_logits([c])) for c in self.dec.encoder.plan(request, self.limit)]

    def answer(self, request):
        rows, usage = self.probabilities(request)
        return {"answers": {k: self.protocol.answer(request["questions"][k], p) for k, p in rows}, "usage": usage}


class Lemon:
    """LemonDecider's own `DecisionModel` on CPU in float32, one of its sequences at a time, with the same attributes."""
    def __init__(self, threads=None):
        torch.set_num_threads(threads or 8); self.dec = lemon_module().DecisionModel(BUNDLE, device="cpu"); net = self.dec.model
        net.backbone.visual = None; net.readout.float(); lean(net.backbone) if STREAM else net.backbone.float().eval()
        equalise(net.backbone)
        self.model = types.SimpleNamespace(model=net.backbone, lm_head=net.readout); self.groups = {}
        self.proc = types.SimpleNamespace(encode=lambda r: [(tuple(part), types.SimpleNamespace(inputs={"input_ids": x["input_ids"]})) for part, x in self.plan(r)])

    def plan(self, request):
        """[(questions, inputs)] after `predict`'s own checks."""
        state, questions = request.get("state", ""), request.get("questions")
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 256 or any(not k for k in questions): raise ValueError("questions")
        json.dumps(state, allow_nan=False)
        for q in questions.values(): self.dec.rt.options(q, self.dec.config.max_options)
        return self.dec._plan(state, questions, [])

    def probabilities(self, request):
        out, used = [], 0
        for part, x in self.plan(request):
            for g in self.groups.values(): g._last = g._seen = None
            p = (self.dec.model(**x).logits / float(self.dec.config.temperature)).softmax(-1).tolist(); used += int(x["attention_mask"].sum())
            out += [(k, v[:len(self.dec.rt.options(q, self.dec.config.max_options)[0])]) for (k, q), v in zip(part.items(), p, strict=True)]
        return out, {"input_tokens": used, "output_tokens": 0}

    def passes(self, request):
        """For calibrate_layers.py: (tokens, the release's own pass of them), one a sequence."""
        return [(x["input_ids"].numel(), lambda x=x: self.dec.model(**x)) for _, x in self.plan(request)]

    def answer(self, request):
        rows, usage = self.probabilities(request)
        return {"answers": {k: self.dec.rt.answer(request["questions"][k], p) for k, p in rows}, "usage": usage}


SenseNova = Lemon if BUNDLE and lemon() else Deciding       # the name ../sensenova's scripts call
