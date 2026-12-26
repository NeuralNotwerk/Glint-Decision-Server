"""The decider family (Mapika/decider-2b, -4b, -0.8b) on CPU: the release's own request code (the `decider-ai` package:
decider.serve, decider.systemone, decider.prompt) around its trunk under HF transformers (Qwen3_5ForCausalLM), in full
precision or with calibrated integer GEMMs simulated exactly. Shared by every script in this folder.

The trunk is the one the decider4b family runs, so everything about the trunk (which matrices are integer, statistics,
GPTQ, equalisation, the container's split of q_proj) is ../decider4b/dq.py, loaded here and re-exported. Only what the
two models do differently is written in this file: the request, the read-out, the settings.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go;
DQ_REPO = the release's name (Mapika/decider-2b by default). Needs `decider-ai` (1.10.0 was used) and fastapi, which its
server module imports.

One request is a state and R rows: a question is one row, except a score, whose levels are judged one per row
("isolated levels"). The release runs R causal rows, context + row. As in decider4b, the context is run once here and
each row continues from its cache; rows=True runs the release's way."""
import importlib.util, os, sys

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dq4b", os.path.join(os.path.dirname(_here), "decider4b", "dq.py"))
base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(base)
globals().update({k: v for k, v in vars(base).items() if not k.startswith("__")})
import copy, json, torch  # noqa: E402

REPO = os.environ.get("DQ_REPO", "Mapika/decider-2b")


def settings():
    """decider_config.json through the release's own reader. Sets decider.serve's module globals (temperatures,
    isolated levels) and returns the module; refuses the layouts this family does not serve."""
    from decider import serve
    with open(os.path.join(BUNDLE, "decider_config.json")) as f: cfg = json.load(f)
    serve.apply_config(cfg)
    if serve.LAYOUT != "plain" or serve.SCHEMA_FIRST: raise SystemExit("only the plain state-first layout is ported")
    return serve


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BUNDLE)


def prepare(tok, request, serve=None):
    """The release's server up to the forward pass: S1Req, prepare, check_size. Returns (rendered questions, answer
    index, row items, context length, temperatures per row). Raises ValueError for what the release refuses and for the
    few things gds refuses beyond it, whose messages start with "gds:"."""
    from fastapi import HTTPException
    serve = serve or settings()
    r = serve.S1Req.model_validate(request)                       # pydantic's ValidationError is a ValueError
    if r.assets or any(request.get(k) for k in ("image", "media")): raise ValueError("gds: images are not served")
    if not r.independent: raise ValueError("gds: independent=false is not served")
    if not r.questions: raise ValueError("gds: no questions")
    try:
        rqs, index, items, ctx_len = serve.prepare(tok, r.state, r.questions, True, serve.ISOLATED, serve.MAX_STATE_TOKENS)
        serve.check_size([len(it["ids"]) for it in items])
    except HTTPException as e: raise ValueError(e.detail) from e
    except (AttributeError, TypeError) as e: raise ValueError(f"the release fails with HTTP 500: {e}") from e
    T = serve.TT.for_items(serve.TEMP, serve.TEMP_BY_TYPE, items)
    return rqs, index, items, ctx_len, [t[0] for t in T] if isinstance(T, list) else [T] * len(items)


def meta_of(rqs):
    """Per question, what base.gds_answer needs."""
    return [{"id": k, "type": r["type"], "keys": r["names"], "legend": {str(i): t for i, t in enumerate(r["legend"] or [])}} for k, r in rqs.items()]


class Decider:
    def __init__(self, threads=None):
        from transformers import AutoModelForCausalLM
        from decider.prompt import letter_ids
        if threads: torch.set_num_threads(threads)
        self.serve = settings(); self.tok = tokenizer()
        lm = AutoModelForCausalLM.from_pretrained(BUNDLE, dtype=torch.float32).eval()
        c = lm.config
        assert c.tie_word_embeddings and lm.lm_head.weight is lm.model.embed_tokens.weight, "only a tied head is ported"
        self.model = lm.model
        self.labels = letter_ids(self.tok)
        self.head = lm.lm_head.weight.detach()[self.labels].clone()                        # [255, width]
        HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
        if EQ: equalize(self.model, torch.load(EQ)["d"])
        self.groups = {}          # set by wrap()
        self.on_pass = None       # called before every forward pass with "state" or "branch"

    def _pass(self, kind, ids, cache=None):
        if self.on_pass: self.on_pass(kind)
        return self.model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)

    def row_logits(self, request, rows=False):
        """(rendered questions, index, items, context length, per row the logits over its options / T)."""
        rqs, index, items, n, T = prepare(self.tok, request, self.serve); out = []
        st = None if rows else self._pass("state", items[0]["ids"][:n])
        for it, t in zip(items, T):
            if rows: h = self._pass("branch", it["ids"]).last_hidden_state[0]
            else: h = self._pass("branch", it["ids"][n:], copy.deepcopy(st.past_key_values)).last_hidden_state[0]
            assert it["slots"] == [len(it["ids"]) - 1]
            z = (self.head[:it["nopts"][0]] @ h[-1].float()) / t
            if not torch.isfinite(z).all(): raise ValueError("Non-finite logits")
            out.append(z)
        return rqs, index, items, n, out

    def probabilities(self, request, rows=False):
        """Per question: option probabilities in the release's order (a score judged level by level: its levels')."""
        from decider.systemone import combine_isolated
        rqs, index, items, n, z = self.row_logits(request, rows); p = [x.softmax(-1).tolist() for x in z]
        out = [combine_isolated([p[s + j][1] for j in range(k)])[0] if kind == "iso" else p[s] for _, kind, s, k in index]
        total = sum(len(it["ids"]) for it in items)
        return out, meta_of(rqs), {"input_tokens": n + total - n * len(items), "output_tokens": 0, "expanded_input_tokens": total}

    def answer(self, request, rows=False):
        probs, meta, usage = self.probabilities(request, rows)
        return {"answers": {m["id"]: gds_answer(m, p) for m, p in zip(meta, probs)}, "usage": usage}
