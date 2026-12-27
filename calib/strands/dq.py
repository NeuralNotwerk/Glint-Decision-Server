"""Strands Decider on a Qwen3.5 trunk (StrandsAgents/strands-decider-2B-hobson-v21 and its siblings) on CPU: the
release's own package (`strands-decider`: prompting, schema, modeling) around its base model under HF transformers, in
full precision or with calibrated integer GEMMs simulated exactly.

The trunk is ../decider4b's at another size, so that folder's dq.py is reused whole (which matrices become integer
GEMMs, statistics, GPTQ, equalisation, the container's layout); this file replaces what the release decides: how a
request becomes tokens, how the model is loaded, how the answer is read.

The release is a LoRA adapter and a head. Decider.__init__ merges the adapter into the base in float32, before anything
else looks at a weight: W + scale * B A, never rounded back to bfloat16. A model file made from it needs neither.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go;
DQ_PACKAGE = a folder holding the `strands_decider` package, when it is not installed; HF_HOME with the base model the
release names, at the revision its provenance.json pins."""
import copy, hashlib, importlib.util, json, os, re, sys
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("decider4b_dq", os.path.join(_here, "..", "decider4b", "dq.py"))
base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(base)
globals().update({k: v for k, v in vars(base).items() if not k.startswith("__")})
if os.environ.get("DQ_PACKAGE"): sys.path.insert(0, os.environ["DQ_PACKAGE"])

_hub = re.search(r"models--([^/]+)--([^/]+)/snapshots/([^/]+)/*$", BUNDLE)
REPO = f"{_hub[1]}/{_hub[2]}" if _hub else os.path.basename(os.path.normpath(BUNDLE))
REV = _hub[3] if _hub else "local"
MAX_TOKENS = 32768         # gds's default --max-tokens: the most tokens of one pass
CONFIGS = ("strands_decider_config.json", "hobson_config.json")


def release_config():
    for n in CONFIGS:
        if os.path.exists(os.path.join(BUNDLE, n)): return json.load(open(os.path.join(BUNDLE, n)))
    raise FileNotFoundError(f"none of {CONFIGS} in {BUNDLE}")


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BUNDLE)


def prepare(tok, request, max_length):
    """The release's engine up to its first forward pass (SystemOneRequest, _render, fit_window, option_token_index).
    Returns (state ids, per question its ids, per question its options' positions within them, per question what the
    answer is read by). Raises ValueError where the release refuses."""
    from strands_decider import prompting as P
    from strands_decider.schema import SystemOneRequest
    req = SystemOneRequest(**request)            # pydantic's ValidationError is a ValueError
    if req.images: raise ValueError("this engine has no vision tower")
    rendered = [P.render_question(q) for q in req.questions.values()]
    state, qs, offsets = P.fit_window(tok.backend_tokenizer, P.render_state(req.state), [r.text for r in rendered], max_length)
    options = [P.option_token_index(o, r.option_spans, 0) for o, r in zip(offsets, rendered)]
    return state, qs, options, [answer_meta(n, r.kind, r.slot_labels, req.questions[n]) for n, r in zip(req.questions, rendered)]


def answer_meta(name, kind, labels, question):
    """What decider4b's gds_answer shapes an answer from."""
    return {"id": name, "type": kind, "keys": list(labels), "legend": dict(zip(labels, question.criteria)) if kind == "score" else None}


def passes(state, questions, max_tokens=MAX_TOKENS):
    """The questions of each pass gds makes: as many as fit behind the state, in order."""
    out, n = [], 0
    for k, q in enumerate(questions):
        if not out or n + len(q) > max_tokens: out.append([]); n = len(state)
        out[-1].append(k); n += len(q)
    return out


def load_release():
    """The release as its own package loads it, in float32 (which holds the bfloat16 base and the adapter exactly)."""
    from strands_decider.cpu_kernels import install
    from strands_decider.modeling import StrandsDeciderModel
    install()                                      # the package's own CPU convolution: same values, faster
    m = StrandsDeciderModel.load(BUNDLE)
    assert m.config.head_type == "pointer", m.config.head_type
    m.torso.float(); return m.eval()


class Decider(base.Decider):
    def __init__(self, threads=None, merge=True):
        if threads: torch.set_num_threads(threads)
        with torch.no_grad():
            m = load_release(); self.config = m.config
            torso = m.torso
            if m.config.use_lora and merge: torso = torso.merge_and_unload()
        self.tok, self.model, self.head = tokenizer(), torso.eval(), m.head
        assert not merge or not any("lora" in n for n, _ in self.model.named_parameters())
        c = self.model.config
        base.HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
        if EQ: equalize(self.model, torch.load(EQ)["d"])
        self.groups, self.on_pass = {}, None

    def temperature(self, kind):
        return max(float(self.config.temperature_by_kind.get(kind, self.config.temperature)), 1e-6)

    def probabilities(self, request, rows=False):
        """Per question: option probabilities in the release's order. rows=True runs one full row per question."""
        state, qs, options, meta = prepare(self.tok, request, self.config.max_length); out = []
        st = None if rows else self._pass("state", state)
        for ids, opts, m in zip(qs, options, meta):
            if rows: h = self._pass("branch", state + ids).last_hidden_state[0][len(state):]
            else: h = self._pass("branch", ids, copy.deepcopy(st.past_key_values)).last_hidden_state[0]
            logits = self.head(h[-1:].float(), h[opts][None].float())[0]
            if not torch.isfinite(logits).all(): raise ValueError("Non-finite logits")
            out.append((logits / self.temperature(m["type"])).softmax(-1).tolist())
        n = sum(map(len, qs)); parts = len(passes(state, qs))
        return out, meta, {"input_tokens": parts * len(state) + n, "output_tokens": 0, "expanded_input_tokens": len(state) * len(qs) + n}


# Statistics: one folder a pass, $DQ_WORK/stats/<generation>/, named by stats/meta.json (calibrate.py).
def stats_meta():
    meta = json.load(open(os.path.join(WORK, "stats", "meta.json")))
    assert meta.get("complete"), "calibration pass not finished"
    return meta

def stats_path(gname): return os.path.join(WORK, "stats", stats_meta()["generation"], f"{gname}.pt")

def calibration_id(meta):
    """Which pass a solved matrix belongs to. A solve is reused, and a container packed, only when this matches the
    statistics on disk; and the equalisation, which changes the weight that was solved."""
    eq = hashlib.sha256(open(EQ, "rb").read()).hexdigest()[:16] if EQ else "none"
    return f"{meta['source']}:{meta['request_sha256'][:16]}:{meta['generation']}:eq-{eq}"
