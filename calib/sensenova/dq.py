"""SenseNova-Decision-4B on CPU: the release's own processor and DecisionModel,
in float32 or with calibrated integer GEMMs simulated exactly.

Environment: DQ_BUNDLE = the release snapshot; DQ_WORK = statistics/builds/outputs.
Each question is an independent complete sequence, with full attention and a
causal gated-delta-net recurrence. The separate 255-row lm_head is float32.
"""
import json, math, os, sys, time, types
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import d1q, formats  # noqa: E402

WORK = os.environ.get("DQ_WORK", "/work")
BUNDLE = os.environ.get("DQ_BUNDLE", "")
REPO = "sensenova/SenseNova-Decision-4B"
# what `pack.py` writes into the manifest and calls its file; another family on this trunk with a separate head sets its
# own (`calib/pplx/dq.py`, `calib/d3/dq.py`)
FAMILY = NAME = "sensenova"
ARCH, LICENSE = "sensenova_decision", "Apache-2.0 (the release's; base model Qwen3.5-4B, Apache-2.0)"
REV = os.path.basename(os.path.normpath(BUNDLE))
EQ = os.environ.get("DQ_EQ", "")
MAX_CTX = 262144


def release():
    if BUNDLE not in sys.path: sys.path.insert(0, BUNDLE)
    from sensenova_decision import processing, model, structured
    return processing, model, structured


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(BUNDLE, "native"), local_files_only=True)


def config():
    return json.load(open(os.path.join(BUNDLE, "sensenova_decision", "config.json")))


def processor(tok=None):
    processing, _, _ = release()
    cfg = config()
    tok = tok or tokenizer()
    return processing.DecisionProcessor(types.SimpleNamespace(tokenizer=tok), cfg["backbone"], cfg["codes"], cfg["settings"], cfg["head"])


def prepare(proc, request):
    """The release's own structured normalization and encoding, one row per question."""
    return list(proc.encode(request))


def gds_answer(kind, keys, criteria, p):
    """The release's raw-profile answer object, in the shape gds serves."""
    n = len(p)
    best = max(range(n), key=p.__getitem__)
    if kind == "noul":
        return {"type": "noul", "noul": p[keys.index("true")]}
    if kind == "choice":
        confidence = 1.0 if n == 1 else max(0.0, (n * p[best] - 1.0) / (n - 1.0))
        return {"type": "choice", "choice": keys[best], "probabilities": dict(zip(keys, p)), "confidence": confidence}
    score = sum(i * v for i, v in enumerate(p))
    center = best
    distance = sum(v * abs(i - center) for i, v in enumerate(p))
    midpoint = (n - 1) / 2.0
    uniform = sum(abs(i - midpoint) for i in range(n)) / n
    confidence = 1.0 if n == 1 else max(0.0, 1.0 - distance / uniform)
    legend = criteria if isinstance(criteria, dict) else dict(zip(keys, criteria))
    return {"type": "score", "score": score, "probabilities": dict(zip(keys, p)), "legend": legend, "confidence": confidence}


class SenseNova:
    def __init__(self, threads=None):
        _, model, _ = release()
        if threads: torch.set_num_threads(threads)
        self.tok = tokenizer()
        self.proc = processor(self.tok)
        cfg = config()
        self.model = model.DecisionModel(cfg["backbone"], cfg["head"]).float().eval()
        from safetensors.torch import load_file
        raw = load_file(os.path.join(BUNDLE, "model.safetensors"), device="cpu")
        # assign=True would preserve the checkpoint's BF16 backbone tensors
        # while the integer simulation returns FP32 activations. Load into the
        # FP32 model instead: BF16 values are represented exactly in FP32.
        self.model.load_state_dict({k.removeprefix("model."): v for k, v in raw.items()}, strict=True, assign=False)
        # The release keeps the final norm and classification head in float32,
        # while the backbone is bfloat16. Match that layout for the reference.
        self.model.model.language_model.norm.float()
        self.model.lm_head.float()
        self.model.eval()
        self.groups = {}
        self.on_pass = None

    def probabilities(self, request):
        out = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        # Encode every question before the first forward. A later refusal must
        # not leave partial Hessian/sample updates from earlier questions.
        encoded = list(self.proc.encode(request))
        for qid, q in encoded:
            ids = q.inputs["input_ids"]
            usage["input_tokens"] += ids.numel()
            for g in self.groups.values():
                g._seen = None
                g._last = None
            # Match DecisionModel.forward's text-only path: clear any cached
            # multimodal RoPE state and reject non-finite classification logits.
            self.model.model.rope_deltas = None
            hidden = self.model.model(**q.inputs, use_cache=False, return_dict=True).last_hidden_state[0]
            logits = self.model.lm_head(hidden[-1].float())[:len(q.keys)]
            if not all(math.isfinite(v) for v in logits.tolist()):
                raise ValueError("Non-finite classification logits")
            p = logits.softmax(-1).tolist()
            out.append((qid, q.kind, q.keys, request["questions"][qid].get("criteria"), p))
        return out, usage

    def passes(self, request):
        """[(tokens, what runs that sequence through the trunk as `probabilities` does)], for calibrate_layers.py."""
        def run(inputs): self.model.model.rope_deltas = None; self.model.model(**inputs, use_cache=False, return_dict=True)
        return [(q.inputs["input_ids"].numel(), lambda inputs=q.inputs: run(inputs)) for _, q in self.proc.encode(request)]

    def answer(self, request):
        rows, usage = self.probabilities(request)
        answers = {qid: gds_answer(kind, keys, criteria, p) for qid, kind, keys, criteria, p in rows}
        return {"answers": answers, "usage": usage}


def answer_all(dec, rows, out_path, log=None):
    ref_path = out_path + ".refused"
    done = set()
    for p in (out_path, ref_path):
        if os.path.exists(p): done |= {json.loads(l)["id"] for l in open(p)}
    t0 = time.time()
    with open(out_path, "a") as f, open(ref_path, "a") as fr, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = time.time()
            try:
                out = dec.answer(r["request"])
                f.write(json.dumps({"id": r["id"], "answers": out["answers"], "usage": out["usage"], "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
            except (ValueError, TypeError) as e:
                fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); fr.flush()
            if log and i % 10 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


def read_rows(path): return [json.loads(l) for l in open(path)]


GROUP_OF = {"linear_attn.in_proj_qkv": "gdn_in", "linear_attn.in_proj_z": "gdn_in", "linear_attn.out_proj": "gdn_out",
            "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "self_attn.o_proj": "attn_out",
            "mlp.gate_proj": "ffn_in", "mlp.up_proj": "ffn_in", "mlp.down_proj": "ffn_mid"}


class Group(d1q.Group):
    def __init__(self, name, d):
        super().__init__(name, d)
        self._last_codes = None
        self._last_step = None

    def collect(self, x):
        rows = x.reshape(-1, self.d)
        n = rows.shape[0]
        idx = torch.randperm(n)[:256] if n > 256 else torch.arange(n)
        r = d1q.rotate(rows[idx].float(), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        if r.shape[0] == 0: return
        self.samples.append(r[torch.randint(0, r.shape[0], (6,))].half())

    def __call__(self, x):
        # Keep the integer codes as well as the dequantized input. The shared
        # d1q adapter only needs the latter; SenseNova's exact evaluation needs
        # both without changing the other families' adapter.
        if self._last is not None and self._last[0] is x:
            xr = self._last[1]
            self._left -= 1
            if self._left <= 0: self._last = None
            return xr
        self._last_codes = self._last_step = None
        if self.mode == "quant" and self.bits:
            _, step, codes = formats.encode(self, x); self._last_codes, self._last_step = codes, step; xr = codes * step
        else: xr = x if self.plain else d1q.rotate(x, self.s)
        self._left = self.fan - 1
        self._last = (x, xr) if self._left > 0 else None
        return xr


class QLinear(d1q.QLinear):
    def __init__(self, lin, group, name):
        super().__init__(lin, group, name)
        self.codes = None
        self.scale = None

    def forward(self, x):
        g = self.group
        if self.codes is not None and self.qweight is None and g.mode == "quant" and g.bits:
            g(x)
            assert g._last_codes is not None and g._last_step is not None
            acc = g._last_codes.double() @ self.codes.double().T
            return (acc * g._last_step.double() * self.scale.double()).float()
        return super().forward(x)


def wrap(dec):
    q, groups = {}, {}
    for i, layer in enumerate(dec.model.model.language_model.layers):
        for n, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear) or n not in GROUP_OF: continue
            assert mod.bias is None
            gname = f"L{i}.{GROUP_OF[n]}"
            g = groups.setdefault(gname, Group(gname, mod.in_features))
            ql = QLinear(mod, g, f"L{i}.{n}")
            setattr(layer.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], ql)
            q[ql.name] = ql
            g.fan += 1
    dec.groups = groups
    return q, groups


STREAM = bool(os.environ.get("DQ_STREAM"))
# DQ_DEVICE=cuda sends the solve there (../formats.py); with DQ_STREAM=1 the trunk's layers and the integer simulation too. The rest of
# the release (embedding, final norm, read-out) stays on the CPU. Random draws come from the CPU generator either way.
DEVICE = os.environ.get("DQ_DEVICE", "") if STREAM else ""


def place(layers, groups):
    """Every layer's forward on DEVICE, for `stream`: its arguments are moved there, the last layer's output back."""
    from torch.utils._pytree import tree_map
    moved = {}
    def to(t):
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu": return t
        if id(t) not in moved: moved[id(t)] = (t, t.to(DEVICE))          # the original is kept, so its id stays its own
        return moved[id(t)][1]
    def on(real, last):
        def forward(*a, **k):
            y = real(*tree_map(to, a), **tree_map(to, k))
            if not last: return y
            moved.clear(); return tree_map(lambda t: t.cpu() if isinstance(t, torch.Tensor) else t, y)
        return forward
    for l in layers: l.forward = on(l.forward, l is layers[-1])
    for g in groups.values(): g.s = g.s.to(DEVICE)


def lean(backbone):
    """The start of `stream` for a release that loads its bfloat16 file as it is (mapped, so no memory of its own): the
    layers and the embedding stay so, the rest is float32, and so is what the embedding gives."""
    text = backbone.language_model; keep = {id(p) for m in (text.layers, text.embed_tokens) for p in m.parameters()}
    for p in backbone.parameters():
        if id(p) not in keep: p.data = p.data.float()
    text.embed_tokens.register_forward_hook(lambda m, i, out: out.float())
    return backbone.eval()


def stream(dec, hooks=True):
    """With DQ_STREAM=1 the trunk's layers live in a mapped bfloat16 file, and each is widened to float32 only while it
    runs: the same values, checked here where the release loaded float32, and the same results, for a layer's memory in
    place of the trunk's and up to a second more a sequence. After `wrap` and `install`. Without `hooks` the caller widens
    and drops a layer itself, with the two functions returned."""
    if not STREAM: return
    layers = dec.model.model.language_model.layers; held = {}; empty = torch.empty(0)
    params = [p for l in layers for p in l.parameters()]; wide = [p for p in params if p.dtype != torch.bfloat16]
    if wide:
        os.makedirs(WORK, exist_ok=True); path = os.path.join(WORK, f"stream.{os.getpid()}.bin"); size = sum(p.numel() for p in wide)
        open(path, "wb").close(); os.truncate(path, 2 * size); flat = torch.from_file(path, shared=True, size=size, dtype=torch.bfloat16); os.unlink(path); at = 0
    for p in params:
        part = p.data
        if part.dtype != torch.bfloat16:
            part = flat[at:at + p.numel()].view(p.shape); at += p.numel(); part.copy_(p.data)
            if not torch.equal(part.float(), p.data): part = p.data.clone()      # a tensor the release keeps in float32
        held[p] = part.to(DEVICE) if DEVICE and hooks else part; p.data = empty
    if DEVICE and hooks:
        place(layers, dec.groups)
        for l in layers:
            for m in l.modules():
                if isinstance(m, QLinear):
                    for n in ("codes", "scale", "qweight"):
                        if getattr(m, n) is not None: setattr(m, n, getattr(m, n).to(DEVICE))
    def widen(layer, *_):
        for p in layer.parameters(): p.data = held[p].to(DEVICE or "cpu").float()
    def drop(layer, *_):
        for p in layer.parameters(): p.data = empty
    if not hooks: return widen, drop
    for l in layers: l.register_forward_pre_hook(widen, prepend=True); l.register_forward_hook(drop, always_call=True)


def cache_path(name, w, a): return os.path.join(WORK, "builds", "cache-eq" if EQ else "cache", f"{name}.w{w}a{a}.pt")


def choose(cfg, gname):
    import re
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a


def install(q, groups, cfg, keep_codes=False, exact=False):
    for gname, g in groups.items():
        w, a = choose(cfg, gname); alpha = None; first = True
        for ql in [x for x in q.values() if x.group is g]:
            c = torch.load(cache_path(ql.name, w, a))
            if first: alpha, first = c["alpha"], False
            assert c["alpha"] == alpha, f"inconsistent activation step in {gname}"
            formats.install(ql, w, a, c, keep_codes or exact)
            if exact and not formats.is_float(w): ql.codes, ql.scale, ql.qweight = c["codes"], c["scale"], None


def split_q(rows, heads=16, head_dim=256):
    idx = torch.arange(rows).view(heads, 2 * head_dim)
    return idx[:, :head_dim].reshape(-1), idx[:, head_dim:].reshape(-1)


def container_linears(name, out_rows, cfg_arch):
    if name.endswith("self_attn.q_proj"):
        qi, gi = split_q(out_rows, cfg_arch["num_attention_heads"], cfg_arch["head_dim"])
        return [(name, qi), (name.replace("q_proj", "q_gate"), gi)]
    return [(name, None)]


def gptq(W, H, bits, damp, blocksize=128, sample=256):
    W0 = W.double(); H = H.double().clone(); n = W.shape[1]
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W0 = W0.clone(); W0[:, dead] = 0
    H += torch.eye(n, dtype=torch.float64, device=W.device) * damp * torch.diag(H).mean()
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    hd = torch.diag(H); mx = W0.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full((W0.shape[0], 1), float("inf"), dtype=torch.float64, device=W.device); scale = mx / hi
    for f in ([1.0] if bits >= 8 else [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4]):
        sc = mx * f / hi
        e = (((torch.clamp(torch.round(W0 / sc), lo, hi) * sc - W0) ** 2) * hd).sum(1, keepdim=True)
        better = e < best_err; best_err = torch.where(better, e, best_err); scale = torch.where(better, sc, scale)
    from formats import _move                    # an Arc card has no Cholesky in PyTorch: on the CPU, and the copies in slices
    Hinv = _move(torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(_move(H, "cpu"))), upper=True), H.device)
    Hinv32 = Hinv.float(); Wc = W0.float(); codes = torch.empty(W0.shape, dtype=torch.int8, device=W.device); sc1 = scale[:, 0]
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n); Wb = Wc[:, i1:i2].double(); Eb = torch.zeros_like(Wb); Hb = Hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            w = Wb[:, j]; d = Hb[j, j]
            c = torch.clamp(torch.round(w / sc1), lo, hi); codes[:, i1 + j] = c.to(torch.int8)
            err = (w - c * sc1) / d
            Wb[:, j:] -= err[:, None] * Hb[j, j:][None, :]; Eb[:, j] = err
        if i2 < n: Wc[:, i2:] -= Eb.float() @ Hinv32[i1:i2, i2:]
    rows = torch.randperm(W0.shape[0], generator=torch.Generator().manual_seed(0))[:sample].to(W0.device); Ws = W0[rows]; base = ((Ws @ H) * Ws).sum().item()
    def rel(A):
        D = A - Ws; return ((D @ H) * D).sum().item() / max(base, 1e-30)
    rtn = torch.clamp(torch.round(Ws / scale[rows]), lo, hi) * scale[rows]
    return codes, sc1.float(), rel(rtn), rel(codes[rows].double() * scale[rows])


def best_alpha(samples, bits):
    x = samples.float(); best = (None, 1e30)
    centre = {4: 0.335, 8: 0.031}.get(bits, 2.0 ** (2 - bits) * 1.3)
    for f in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0, 2.4, 3.0, 3.6, 4.3, 5.2, 6.5, 8.0]:
        a = centre * f; c, st = d1q.quant_rows(x, a, bits)
        err = ((c * st - x) ** 2).sum().item()
        if err < best[1]: best = (a, err)
    return best[0], best[1] / (x ** 2).sum().item()


def calibration_id(meta):
    """Which calibration pass a statistic or a solved matrix belongs to: the
    request file's hash and the pass's final generation. A solve is reused, and
    a container packed, only when this matches the statistics on disk."""
    return f"{meta.get('request_sha256', 'unknown')[:16]}:{meta.get('generation', 'flat')}"
