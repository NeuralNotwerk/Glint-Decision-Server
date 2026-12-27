"""d3 (vllm-sr/d3-mini, -nano, -lite, -edge, grafanalabs/gavel-1-nano) on CPU: the release's own runtime
(`d3_runtime.py`), in float32 or with calibrated integer GEMMs simulated exactly.

Environment: DQ_BUNDLE = the release snapshot; DQ_WORK = statistics/builds/outputs; DQ_LAYERS = "0,3" touches only
those layers (a smoke run of calibrate and build; such statistics cannot be packed); DQ_CONTROLS = "release" keeps the
package's way with control tokens spelled out in caller text, which become the tokens themselves, and says so in the
manifest. Without it they are read as their characters, as the publisher's server and `gds` do (`docs/d3.md`).

The trunk, and with it the GEMM inputs, the statistics, GPTQ and the integer simulation, is the one of
`calib/sensenova/dq.py` (Qwen3.5 with full attention, one whole sequence per question). This file supplies the
model, the requests and the answers; `run.py` runs that folder's scripts on it.

Needs the transformers version the release pins (5.17.0): the version decides how text with combining marks is
split into tokens, whatever the release's `tokenizer.json` says.
"""
import importlib.util, json, os, sys, types
import torch

_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sensenova", "dq.py")
_spec = importlib.util.spec_from_file_location("trunk_dq", _path)
_trunk = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_trunk)
globals().update({k: v for k, v in vars(_trunk).items() if not k.startswith("_")})

BUNDLE = _trunk.BUNDLE
REPO = os.environ.get("DQ_REPO", "vllm-sr/d3-mini")
# what `pack.py` writes into the manifest and calls its file
FAMILY = NAME = "d3"
ARCH, LICENSE = "qwen3_5", "Apache-2.0 (the release's; base model Qwen3.5, Apache-2.0)"
PINNED = "5.17.0"
CONTROLS = os.environ.get("DQ_CONTROLS", "text")
assert CONTROLS in ("text", "release"), "DQ_CONTROLS is text or release"


def runtime():
    import transformers
    assert transformers.__version__ == PINNED, f"the release pins transformers {PINNED}, this is {transformers.__version__}"
    if BUNDLE not in sys.path: sys.path.insert(0, BUNDLE)
    import d3_runtime
    return d3_runtime


def config():
    """What a model file's manifest carries as `arch`: the release's two configuration files."""
    read = lambda n: json.load(open(os.path.join(BUNDLE, n)))
    return {**read("config.json"), "decision": read("decision_config.json"), **({"d3": {"caller_control_tokens": "release"}} if CONTROLS == "release" else {})}


class CallerText:
    """The release's tokenizer, but for a prompt: the template's own tokens are the only control tokens in it. The user
    turn, all of the caller's text in it, is encoded with the same normalizer, split and model and no added token."""
    def __init__(self, tok):
        from tokenizers import Tokenizer
        import d3_format
        full, mark = tok.backend_tokenizer, "CALLER"
        self.tok, self.text = tok, Tokenizer(full.model)
        if full.normalizer is not None: self.text.normalizer = full.normalizer
        self.text.pre_tokenizer = full.pre_tokenizer
        before, self.after = d3_format._chat_text(tok, [{"role": "system", "content": d3_format.SYSTEM_PROMPT}, {"role": "user", "content": mark}]).split(mark)
        self.before = before.removesuffix("user\n")            # "user" and its text are one piece between two tokens
        assert self.before.endswith("<|im_start|>") and self.after.startswith("<|im_end|>"), "not the chat template this knows"
        self.ends = [full.encode(t, add_special_tokens=False).ids for t in (self.before, self.after)]

    def __getattr__(self, name): return getattr(self.tok, name)

    def __call__(self, prompts, add_special_tokens=False):
        assert isinstance(prompts, list) and not add_special_tokens
        assert all(p.startswith(self.before) and p.endswith(self.after) for p in prompts)
        inner = self.text.encode_batch([p[len(self.before):-len(self.after)] for p in prompts], add_special_tokens=False)
        return {"input_ids": [self.ends[0] + e.ids + self.ends[1] for e in inner]}


def prompter():
    """The release's request code without its weights: all that `prepare` reads of a loaded `D3`."""
    from transformers import AutoTokenizer
    rt = runtime(); m = rt.D3.__new__(rt.D3); c = config()["decision"]
    m.prompt, m.max_length, m.permutation_average = c["prompt"], c.get("max_length"), False
    m.tokenizer = AutoTokenizer.from_pretrained(BUNDLE)
    m.codes, m.token_ids = rt.answer_codes(m.tokenizer)
    assert m.codes == c["codes"] and m.token_ids == c["token_ids"], "the tokenizer gives other answer codes than the release records"
    if CONTROLS == "text": m.tokenizer = CallerText(m.tokenizer)
    m.image_unavailable = m.video_unavailable = "text requests only"
    return m


def prepare(model, request):
    """The release's server on a body: [(question name, question, token ids)], or ValueError if it refuses any of it."""
    runtime()
    import d3_server
    try: call = d3_server.Decider(model).arguments(request)
    except d3_server.Refusal as e: raise ValueError(str(e)) from e
    p = model.prepare(call["state"], call["questions"])
    if p.errors: raise ValueError(json.dumps(p.errors, ensure_ascii=False))
    return [(k, p.questions[k], p.sequences[k]) for k in p.keys]


class D3:
    def __init__(self, threads=None):
        if threads: torch.set_num_threads(threads)
        self.rt = runtime()
        self.d3 = self.rt.D3.from_pretrained(BUNDLE, device="cpu", batch_size=1)
        assert self.d3.fast is None, "the GPU path has no place in a reference"
        if CONTROLS == "text": self.d3.tokenizer = CallerText(self.d3.tokenizer)
        self.d3.backbone.visual = None
        lean(self.d3.backbone) if STREAM else self.d3.backbone.float().eval()          # bfloat16 values are exact in float32
        self.model = types.SimpleNamespace(model=self.d3.backbone, lm_head=types.SimpleNamespace(weight=self.d3.readout))
        self.proc = types.SimpleNamespace(encode=lambda r: [(k, types.SimpleNamespace(inputs={"input_ids": torch.tensor([ids])})) for k, _, ids in prepare(self.d3, r)])
        self.groups = {}

    def probabilities(self, request):
        """Every question's option probabilities, each question a pass of its own (the release batches eight and pads)."""
        rows, usage = [], {"input_tokens": 0, "output_tokens": 0}
        for name, question, ids in prepare(self.d3, request):
            for g in self.groups.values(): g._seen = g._last = None
            rows.append((name, question, self.d3.probabilities([ids], [len(question.keys)])[0]))
            usage["input_tokens"] += len(ids)
        return rows, usage

    def passes(self, request):
        """For calibrate_layers.py: (tokens, the release's own pass of them), one a question."""
        return [(len(ids), lambda ids=ids, n=len(q.keys): self.d3.logits([ids], [n])) for _, q, ids in prepare(self.d3, request)]

    def answer(self, request):
        rows, usage = self.probabilities(request)
        return {"answers": {name: self.rt.product_answer(q, p) for name, q, p in rows}, "usage": usage}


SenseNova = D3      # the name the shared scripts load the model by


def wrap(dec):
    q, groups = _trunk.wrap(dec)                     # every group starts "off", which runs the original linear
    if os.environ.get("DQ_LAYERS"):
        keep = {f"L{i}" for i in os.environ["DQ_LAYERS"].split(",")}
        q = {n: v for n, v in q.items() if n.split(".")[0] in keep}; groups = {n: g for n, g in groups.items() if n.split(".")[0] in keep}
    return q, groups
