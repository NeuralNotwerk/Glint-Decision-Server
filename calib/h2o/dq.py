"""H2O-Lightning-4B (h2oai/h2o-lightning-4b) on CPU: the release's own request code (h2o_lightning_shim.py: Contract,
Shim, the calibration head) around its text trunk under HF transformers, in full precision or with calibrated integer
GEMMs simulated exactly. Shared by every script in this folder.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go.

The release's shim talks to a vLLM fork over HTTP. Here `Engine` stands in for it: it tokenizes with the release's
tokenizer, runs the trunk two-way (the eight full-attention layers see the whole prompt, the gated delta nets run
forward as always), and returns what the fork returns: the option labels' log-probabilities at the last prompt token
and the residual stream of four layers there. Everything else, from the prompt to the served answer, is the shim's.

The trunk is Decider-4B's (Qwen3.5-4B text), so the GEMM inputs, the solver and the equalisation are
../decider4b/dq.py's, imported and not copied."""
import base64, importlib.util, json, math, os, sys, time
import torch

os.environ.setdefault("LIGHTNING_IMAGE_URLS", "off")      # the shim may never fetch anything for a request here
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("decider4b_dq", os.path.join(os.path.dirname(HERE), "decider4b", "dq.py"))
d4 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(d4)
d1q = d4.d1q
# the parts of it that depend on the trunk only
globals().update({n: getattr(d4, n) for n in (
    "GROUP_OF", "HEADS", "wrap", "stats_path", "cache_dir", "cache_path", "choose", "install", "split_q", "container_linears", "gptq", "best_alpha",
    "eq_expand", "eq_shared", "PerHeadGatedNorm", "equalize", "eq_stats", "read_rows")})
WORK, BUNDLE, EQ = d4.WORK, d4.BUNDLE, d4.EQ
REPO, REV = "h2oai/h2o-lightning-4b", os.path.basename(os.path.normpath(BUNDLE))
MAX_MODEL_LEN = 131072          # the release's served context (its profiles' max_len)
MODES = ("aa", "decision_index", "jevbench")
PREFIX = "model.language_model."


def shim_module():
    """The release's h2o_lightning_shim.py, imported from the snapshot, with the calibration head's capture taken from
    the head's own manifest (the same numbers for the release; a tiny fixture has fewer layers)."""
    if "h2o_lightning_shim" not in sys.modules:
        sys.path.append(BUNDLE)
        import h2o_lightning_shim, calhead_head
        r = json.load(open(os.path.join(BUNDLE, "calhead_4b_yfr.json")))["residual"]
        calhead_head.RES_LAYERS, calhead_head.RES_DIM = list(r["layers"]), int(r["dim"])
    return sys.modules["h2o_lightning_shim"]


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(BUNDLE, "tokenizer", "tokenizer.json"))


class Inline:
    """The shim's thread pool, run in order on the calling thread."""
    def submit(self, f, *a, **k):
        from concurrent.futures import Future
        fut = Future()
        try: fut.set_result(f(*a, **k))
        except Exception as e: fut.set_exception(e)
        return fut


class Refused(ValueError): pass


def refused_by_gds(body, pictures=False):
    """What the release takes and gds does not serve (docs/h2o.md, "Not served"), and pictures where a script has none: a
    reason, or None."""
    if not isinstance(body, dict): return None
    kw = body.get("kwargs") if isinstance(body.get("kwargs"), dict) else {}
    if any(str(v).strip().lower() in ("causal", "one-way") for v in (body.get("attention_mode"), kw.get("attention_mode")) if v is not None): return "one-way reading"
    ro = kw["readout"].get("orders") if isinstance(kw.get("readout"), dict) else None
    if ro is not None and (isinstance(ro, bool) or ro != 1): return "readout orders"
    if kw.get("calibrator") not in (None, "residual") or kw.get("calhead") is False: return "calibrator override"
    if "assets" in body and not pictures: return "assets"
    qs = body.get("questions")
    for q in qs.values() if isinstance(qs, dict) else []:
        if isinstance(q, dict) and q.get("type") == "noul" and (q.get("threshold") is not None or q.get("noul_threshold") is not None): return "threshold"
    return None


class Engine:
    """What the shim needs of its vLLM. `read` = f(token ids, label token ids) -> (log-probabilities, residual or None).
    `pictures` = f(token ids, picture URLs, pixel budget) -> the ids with each picture's placeholder at its length."""
    def __init__(self, model, tok, read, pictures=None):
        self.model, self.tok, self._read, self.base, self.prompts, self.pictures = model, tok, read, "", [], pictures
    def tokenize(self, text): return self.tok.encode(text, add_special_tokens=False).ids
    def detokenize(self, ids): return self.tok.decode(ids, skip_special_tokens=False)
    def _run(self, messages, ids, mode, capture, max_pixels=0):
        if mode != "bidirectional": raise RuntimeError("one-way reads are not run here")
        sh = shim_module(); prompt = self.tokenize(sh.chat_text(messages))
        urls = [p["image_url"]["url"] for m in messages for p in m["content"] if p["type"] == "image_url"]
        if urls: prompt = self.pictures(prompt, urls, max_pixels)
        if len(prompt) >= MAX_MODEL_LEN: raise sh.Unprocessable("over the server's context limit")
        self.prompts.append((prompt, list(ids)))
        lp, res = self._read(prompt, list(ids))
        usage = {"prompt_tokens": len(prompt)}
        if res is not None and capture:
            layers = sys.modules["calhead_head"].RES_LAYERS
            usage["residual_features"] = {"layers": layers, "pooling": ["last"], "data": base64.b64encode(res.astype("<f2").tobytes()).decode()}
        return lp, usage
    def read(self, messages, n, max_pixels=0, item_errors=(), attention_mode=None):
        sh = shim_module(); ids = [self.tokenize(c)[0] for c in sh.LETTERS[:n]]
        lp, usage = self._run(messages, ids, attention_mode, True, max_pixels)
        return sh.letter_logprobs(list(zip(sh.LETTERS, lp)), n), usage
    def read_wide(self, messages, groups, max_pixels=0, item_errors=(), attention_mode=None):
        # beyond 26 options the release's engine returns no residual: the calibration head does not apply
        sh = shim_module(); ids = [i for _, g in groups for i in g]
        lp, usage = self._run(messages, ids, attention_mode, False, max_pixels)
        return sh.wide_logprobs(dict(zip(ids, lp)), groups), usage


def gds_answer(a, descs):
    """An answer of the release in the shape gds serves (src/readout.rs)."""
    if a["type"] == "noul": return {"type": "noul", "noul": a["noul"]}
    p = list(a["probabilities"].values()); best = max(range(len(p)), key=p.__getitem__)
    if a["type"] == "choice": return {"type": "choice", "choice": a["choice"], "probabilities": a["probabilities"], "confidence": p[best]}
    mass, median = 0.0, len(p) - 1
    for i, v in enumerate(p):
        mass += v / (sum(p) or 1.0)
        if mass >= 0.5: median = i; break
    return {"type": "score", "score": float(median), "legend": a["legend"], "probabilities": a["probabilities"], "confidence": p[best]}


class Server:
    """The release's shim over an Engine, one contract per mode, as its main() builds them."""
    def __init__(self, read, pictures=None):
        sh = shim_module(); self.pictures = pictures; self.tok = tokenizer()
        cfg = json.load(open(os.path.join(BUNDLE, "serve_config.json"))); images = "image" in cfg
        self.shims = {}
        self.engine = Engine(cfg["model"], self.tok, read, pictures)
        for m in MODES:
            s = sh.Shim(sh.Contract(cfg, sh.mode_env(m, {"SHIM_CALHEAD_TRACE": "1"}, images)), self.engine)
            s.pool, s.ready, s.max_model_len = Inline(), True, MAX_MODEL_LEN
            def check_images():
                if pictures is None: raise sh.Unprocessable("this script reads no pictures")
            s.check_images = check_images
            self.shims[m] = s
        assert self.shims["aa"].c.attention_mode == "bidirectional" and self.shims["aa"].c.calhead is not None, "the shim did not take its two-way reading"

    def decide(self, body):
        """The handler's work for one request (h2o_lightning_shim.make_handler). Raises Refused."""
        sh = shim_module(); why = refused_by_gds(body, self.pictures is not None)
        if why: raise Refused(why)
        self.engine.prompts = []
        try:
            mode, _, _ = sh.request_mode(body if isinstance(body, dict) else {}, "aa")
            if isinstance(body, dict) and body.get("reason") not in (None, False, "off"): raise sh.BadRequest("reason")
            s = self.shims[mode]; out = s.decide(body)
        except (sh.BadRequest, sh.Unprocessable) as e: raise Refused(str(e)) from e
        except (AttributeError, TypeError, KeyError) as e: raise Refused(f"{type(e).__name__}: {e}") from e      # the handler's 422
        assert s.c.noul_floor_stage == "after_calibrator"
        out["effort_used"].pop("residual_features", None)
        (out["effort_used"].get("calhead") or {}).pop("trace", None)       # the residual streams in base64
        sh.commit_floor_last(out, s.c.noul_floor); sh.strip_internal(out)
        return mode, out


class Group(d1q.Group):
    """A GEMM input. Statistics from one full prompt: its last 192 rows (question, options, answer slot) and 128 random
    earlier ones."""
    def collect(self, x):
        rows = x.reshape(-1, self.d); n = rows.shape[0]
        idx = torch.cat([torch.randperm(max(n - 192, 0))[:128], torch.arange(max(n - 192, 0), n)])
        r = d1q.rotate(rows[idx].float(), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        self.samples.append(r[torch.cat([torch.randint(0, r.shape[0], (6,)), torch.arange(r.shape[0] - 2, r.shape[0])])].half())
d4.Group = Group


def load_trunk():
    """The release's text trunk (its multimodal checkpoint's `model.language_model.*`) in float32."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from safetensors import safe_open
    cfg = AutoConfig.from_pretrained(BUNDLE).get_text_config(); cfg._attn_implementation = "sdpa"
    with torch.device("meta"): model = Qwen3_5TextModel(cfg)
    index = os.path.join(BUNDLE, "model.safetensors.index.json")
    files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    sd = {}
    for f in files:
        with safe_open(os.path.join(BUNDLE, f), "pt") as st:
            for k in st.keys():
                if k.startswith(PREFIX): sd[k[len(PREFIX):]] = st.get_tensor(k).float()
    model.load_state_dict(sd, strict=True, assign=True)
    model.rotary_emb = type(model.rotary_emb)(cfg)            # its buffers are computed, not stored
    for layer in model.layers:
        if hasattr(layer, "self_attn"): layer.self_attn.is_causal = False      # two-way: no mask at all
    return model.eval()


class Decider:
    def __init__(self, threads=None):
        # OMP_NUM_THREADS caps what a script asks for
        if threads: torch.set_num_threads(min(threads, int(os.environ.get("OMP_NUM_THREADS") or threads)))
        self.model = load_trunk(); c = self.model.config
        HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
        if EQ: equalize(self.model, torch.load(EQ)["d"])
        self.server = Server(self.read); self.tok = self.server.tok
        self.res_layers = sys.modules["calhead_head"].RES_LAYERS
        self.groups, self.on_pass, self.trace = {}, None, None
        self.norms = None         # set to a list to collect the residual at every depth (residual_probe.py)

    def read(self, ids, labels):
        """One two-way pass: the labels' log-probabilities (softmax over the labels: the shim renormalises over them
        whatever the engine subtracted), and the residual stream at the last token at four depths. The release's "layer
        N" is the stream after N layers (the input of layer N counted from 0): measured, residual_probe.py."""
        if self.on_pass: self.on_pass("row")
        m = self.model; h = m.embed_tokens(torch.tensor([ids])); T = len(ids)
        rope = m.rotary_emb(h, torch.arange(T).view(1, 1, -1).expand(3, 1, -1)); taps = {}; depth = [h[0, -1].clone()] if self.norms is not None else None
        for i, layer in enumerate(m.layers):
            h = layer(h, position_embeddings=rope, attention_mask=None)
            if i + 1 in self.res_layers: taps[i + 1] = h[0, -1].clone()
            if depth is not None: depth.append(h[0, -1].clone())
        if depth is not None: self.norms.append(torch.stack(depth))
        last = m.norm(h[:, -1:])[0, 0]
        logits = (last.double() @ m.embed_tokens.weight[labels].double().T).float()
        if not torch.isfinite(logits).all(): raise ValueError("Non-finite logits")
        if self.trace is not None: self.trace.append({"ids": list(ids), "labels": list(labels), "logits": logits.tolist()})
        return torch.log_softmax(logits.double(), -1).tolist(), torch.cat([taps[i] for i in self.res_layers]).half().numpy()

    def decide(self, request):
        with torch.inference_mode(): return self.server.decide(request)

    def probabilities(self, request, rows=False):
        """For calibrate.py: run a request, count what it processed."""
        _, out = self.decide(request)
        return None, None, {"input_tokens": sum(len(p) for p, _ in self.server.engine.prompts)}

    def answer(self, request, rows=False):
        mode, out = self.decide(request); c = self.server.shims[mode].c
        return {"answers": {k: gds_answer(a, None) for k, a in out["answers"].items()},
                "usage": {"input_tokens": out["usage"]["input_tokens"], "output_tokens": 0},
                "detail": {"mode": mode, "passes": len(self.server.engine.prompts), "calhead": out["effort_used"].get("calhead"), "reread": out["effort_used"].get("reread", 0),
                           "idk": out["effort_used"].get("idk"), "release": out["answers"]}}


def answer_all(dec, rows, out_path, log=None):
    """Answers as JSON lines {"id", "answers", "usage", "detail", "seconds"}; a refused request goes to <out>.refused.
    Resumes from what both files already hold."""
    ref_path = out_path + ".refused"; done = set()
    for p in (out_path, ref_path):
        if os.path.exists(p): done |= {json.loads(l)["id"] for l in open(p)}
    t0 = time.time()
    with open(out_path, "a") as f, open(ref_path, "a") as fr:
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = time.time()
            try: f.write(json.dumps({"id": r["id"], **dec.answer(r["request"]), "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
            except Refused as e: fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); fr.flush()
            if log and i % 10 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
