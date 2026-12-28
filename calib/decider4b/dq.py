"""Decider-4B (roudone/Decider-4B) on CPU: the release's own request code (jev_runtime: to_record, encode, rows_of,
PointerHead) around its backbone under HF transformers (Qwen3_5TextModel), in full precision or with calibrated
integer GEMMs simulated exactly. Shared by every script in this folder. The integer format is ../d1q.py's.

Environment: DQ_BUNDLE = the release's snapshot folder; DQ_WORK = where statistics, builds and outputs go.
A kev adapter release (a DQ_BUNDLE with a `head.pt`) needs two more: see kev_release.py, which loads and merges it.

One request is a state and Q questions. The release runs Q causal rows, state + branch k. The trunk is causal, so
the state's hidden values are the same in every row: here the state is run once and each branch continues from its
cache (attention keys and values, gated-delta-net state and convolution tail). Same model code, same numbers up to
float rounding (selftest.py measures the difference), 1/Q of the work on the state."""
import copy, json, math, os, sys, time
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import d1q, formats  # noqa: E402  the format: rotation, quantizer, GPTQ

WORK = os.environ.get("DQ_WORK", "/work")
BUNDLE = os.environ.get("DQ_BUNDLE", "")
KEV = os.path.isfile(os.path.join(BUNDLE, "head.pt"))
_repo = [p[8:].replace("--", "/") for p in os.path.normpath(BUNDLE).split(os.sep) if p.startswith("models--")]
REPO = os.environ.get("DQ_REPO") or (_repo[-1] if _repo else "local")
REV = os.path.basename(os.path.normpath(BUNDLE))
EQ = os.environ.get("DQ_EQ", "")   # a file written by eq.py: per GEMM input, a channel scale folded into the float model
MAX_STATE, MAX_ROW, MAX_EXPANDED, MAX_QUESTIONS = 8192, 12288, 32768, 16   # vllm-fast-text/server.py


def runtime():
    """The release's request code (no vLLM import)."""
    if KEV: import kev_release; return kev_release.runtime()
    p = os.path.join(BUNDLE, "vllm-fast-text")
    if p not in sys.path: sys.path.insert(0, p)
    from jev_runtime import model as jm, schema as js
    return jm, js


def tokenizer():
    if KEV: import kev_release; return kev_release.tokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(BUNDLE, "tokenizer"))


def prepare(tok, request):
    """vllm-fast-text/server.py VLLMFast.prepare, check for check (it cannot be imported without vLLM).
    Returns (packed encoding, state ids, branch rows, per-question metadata). Raises ValueError as the release does."""
    if KEV: import kev_release; return kev_release.prepare(tok, request)
    jm, js = runtime()
    if not isinstance(request, dict): raise ValueError("Request must be a JSON object")
    unknown = set(request) - {"model", "state", "questions", "image"}
    if unknown: raise ValueError("Unknown request fields: " + ", ".join(sorted(unknown)))
    questions = request.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_QUESTIONS: raise ValueError("Expected 1..16 questions")
    for q in questions.values():
        if not isinstance(q, dict) or set(q) - {"type", "instructions", "criteria"}: raise ValueError("Unknown or invalid question fields")
        if q.get("type") == "noul" and isinstance(q.get("criteria"), dict) and set(q["criteria"]) - {"false", "true"}:
            raise ValueError("Noul criteria keys must be false and/or true")
    if request.get("image") is not None: raise ValueError("Image requests are not supported")
    json.dumps(request, allow_nan=False)
    try:
        record, meta = js.to_record(js.SystemOneRequest(**{k: v for k, v in request.items() if k != "model"}))
    except Exception as e:  # pydantic's ValidationError is a ValueError; keep one type for callers
        raise ValueError(str(e)) from e
    packed = jm.encode(tok, record, strict=True, option_isolation=False, max_state=MAX_STATE, max_branch=MAX_ROW)
    state, state_pos, branches = jm.rows_of(packed)
    for b in branches:
        if state_pos + b["pos"] != list(range(len(state) + len(b["ids"]))) or len(state) + len(b["ids"]) > MAX_ROW:
            raise ValueError("Unsupported positions or question too long")
    if sum(len(state) + len(b["ids"]) for b in branches) > MAX_EXPANDED: raise ValueError("Expanded input exceeds 32768 tokens")
    return packed, state, branches, meta


def gds_answer(meta, p):
    """The answer object in the shape `gds` serves (src/readout.rs), from option probabilities in the release's order."""
    if meta["type"] == "noul": return {"type": "noul", "noul": p[1]}
    best = max(range(len(p)), key=p.__getitem__)
    if meta["type"] == "choice":
        return {"type": "choice", "choice": meta["keys"][best], "probabilities": dict(zip(meta["keys"], p)), "confidence": p[best]}
    mass, median = 0.0, len(p) - 1
    for i, v in enumerate(p):
        mass += v / (sum(p) or 1.0)
        if mass >= 0.5: median = i; break
    return {"type": "score", "score": float(median), "legend": meta["legend"], "probabilities": {str(i): v for i, v in enumerate(p)}, "confidence": p[best]}


class Decider:
    def __init__(self, threads=None):
        from transformers import AutoModel
        from safetensors.torch import load_file
        jm, _ = runtime()
        if threads: torch.set_num_threads(threads)
        self.tok = tokenizer()
        if KEV:
            import kev_release
            self.model, self.head, self.temperature = kev_release.load(); self.settings = kev_release.decider()
        else:
            self.model = AutoModel.from_pretrained(os.path.join(BUNDLE, "backbone"), dtype=torch.float32).eval()
            w = load_file(os.path.join(BUNDLE, "pointer_head.safetensors"))
            self.head = jm.PointerHead(w["q.weight"].shape[1], w["q.weight"].shape[0]).float().eval()
            self.head.load_state_dict(w, strict=True)
            man = json.load(open(os.path.join(BUNDLE, "model_manifest.json")))
            assert not man["option_isolation"] and man["hybrid"]
            self.temperature = float(man.get("temperature", 1.0))
            self.settings = {"head_dim": man["head_dim"], "temperature": self.temperature, "option_isolation": man["option_isolation"], "max_state_tokens": MAX_STATE,
                             "max_row_tokens": MAX_ROW, "max_expanded_tokens": MAX_EXPANDED, "max_questions": MAX_QUESTIONS}     # `arch.decider` of a model file
        c = self.model.config
        HEADS.update(kv=c.num_key_value_heads, per_kv=c.num_attention_heads // c.num_key_value_heads, value=c.linear_num_value_heads, vdim=c.linear_value_head_dim)
        if EQ: equalize(self.model, torch.load(EQ)["d"])
        self.groups = {}          # set by wrap()
        self.on_pass = None       # called before every forward pass with "state" or "branch"

    def _pass(self, kind, ids, cache=None):
        if self.on_pass: self.on_pass(kind)
        return self.model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)

    def probabilities(self, request, rows=False):
        """Per question: option probabilities in the release's order. rows=True runs the release's way (one full row
        per question) instead of continuing from the state's cache."""
        _, state, branches, meta = prepare(self.tok, request)
        out = []
        st = None if rows else self._pass("state", state)
        for b in branches:
            if rows:
                h = self._pass("branch", state + b["ids"]).last_hidden_state[0][len(state):]
            else:
                h = self._pass("branch", b["ids"], copy.deepcopy(st.past_key_values)).last_hidden_state[0]
            if not torch.isfinite(h).all(): raise ValueError("Non-finite hidden states")
            logits = self.head(h[b["decide"]].float(), h[b["opts"]].float())
            out.append((logits / self.temperature).softmax(-1).tolist())
        packed = len(state) + sum(len(b["ids"]) for b in branches)
        return out, meta, {"input_tokens": packed, "output_tokens": 0, "expanded_input_tokens": len(state) * len(branches) + packed - len(state)}

    def answer(self, request, rows=False):
        probs, meta, usage = self.probabilities(request, rows)
        return {"answers": {m["id"]: gds_answer(m, p) for m, p in zip(meta, probs)}, "usage": usage}


def answer_all(dec, rows, out_path, log=None):
    """Answers as JSON lines {"id", "answers", "usage", "seconds"}; a request the release refuses goes to
    <out>.refused instead. Resumes from what both files already hold."""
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
            except ValueError as e:
                fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); fr.flush()
            if log and i % 10 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


def read_rows(path): return [json.loads(l) for l in open(path)]


# ---------------------------------------------------------------------------------------------------------
# Which matrices become integer GEMMs. Everything else stays float: the token embedding, every RMSNorm, the
# gated-delta-net's short convolution, its decay and write gates (in_proj_a, in_proj_b: 32 x 2560 each, and they
# set an exponent), its state recurrence and gated output norm, the attention products, and the pointer head.
GROUP_OF = {"linear_attn.in_proj_qkv": "gdn_in", "linear_attn.in_proj_z": "gdn_in", "linear_attn.out_proj": "gdn_out",
            "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "self_attn.o_proj": "attn_out",
            "mlp.gate_proj": "ffn_in", "mlp.up_proj": "ffn_in", "mlp.down_proj": "ffn_mid"}


class Group(d1q.Group):
    """A GEMM input. Statistics: from a state pass, 256 rows at random; from a branch pass (the question, its
    options and the decide token, which is what the head reads), every row up to 320."""
    kind = "branch"
    def collect(self, x):
        rows = x.reshape(-1, self.d); n = rows.shape[0]
        idx = torch.randperm(n)[:256] if self.kind == "state" else torch.arange(max(n - 320, 0), n)
        r = d1q.rotate(rows[idx].float(), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        k = 4 if self.kind == "state" else 6
        self.samples.append(r[torch.randint(0, r.shape[0], (k,))].half())


def wrap(dec):
    """Replace the trunk's weight linears with d1q.QLinear. Returns ({name: QLinear}, {group name: Group})."""
    q, groups = {}, {}
    for i, layer in enumerate(dec.model.layers):
        for n, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear) or n not in GROUP_OF: continue
            assert mod.bias is None
            gname = f"L{i}.{GROUP_OF[n]}"
            g = groups.setdefault(gname, Group(gname, mod.in_features))
            ql = d1q.QLinear(mod, g, f"L{i}.{n}")
            setattr(layer.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], ql); q[ql.name] = ql
            g.fan += 1
    def on_pass(kind):
        for g in groups.values(): g._seen = None; g._last = None; g.kind = kind
    dec.on_pass = on_pass; dec.groups = groups
    return q, groups


def cache_dir():
    """builds/cache for the plain model; builds/cache-<equalisation file's stem> for an equalised one (eq.pt -> cache-eq)."""
    return os.path.join(WORK, "builds", "cache-" + os.path.basename(EQ).rsplit(".", 1)[0] if EQ else "cache")

def stats_path(gname):
    """The calibration statistics of a GEMM input (../strands keeps them in a folder per pass)."""
    return os.path.join(WORK, "stats", f"{gname}.pt")

def cache_path(name, w, a): return os.path.join(cache_dir(), f"{name}.w{w}a{a}.pt")


def choose(cfg, gname):
    """[weights, activations] of a GEMM input (bits, or a float format's name with "e4m3") under a configuration {"default": [w, a], "overrides": [[regex, [w, a]], ...]}."""
    import re
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a


def install(q, groups, cfg, keep_codes=False):
    """Put a configuration's calibrated weights into the wrapped model (../formats.py: exactly the values the codes
    stand for). The float weights are dropped to save memory."""
    for gname, g in groups.items():
        w, a = choose(cfg, gname)
        for ql in [x for x in q.values() if x.group is g]: formats.install(ql, w, a, torch.load(cache_path(ql.name, w, a)), keep_codes)


# The attention query projection (8192 x 2560) yields, per head, 256 query values then 256 gate values. In the
# container it is two linears, rows regrouped: `q_proj` = every head's query rows, `q_gate` = every head's gate rows.
def split_q(rows, heads=16, head_dim=256):
    """Row indices of (query, gate) within q_proj's output."""
    idx = torch.arange(rows).view(heads, 2 * head_dim)
    return idx[:, :head_dim].reshape(-1), idx[:, head_dim:].reshape(-1)


def container_linears(name, out_rows, cfg_arch):
    """[(container name, row index tensor or None)] for one calibrated linear."""
    if name.endswith("self_attn.q_proj"):
        qi, gi = split_q(out_rows, cfg_arch["num_attention_heads"], cfg_arch["head_dim"])
        return [(name, qi), (name.replace("q_proj", "q_gate"), gi)]
    return [(name, None)]


def gptq(W, H, bits, damp, blocksize=128, sample=256):
    """d1q.gptq for this model's sizes: the same solver (same scale search, same column order, same error feedback
    through the Cholesky factor of the inverse Hessian), with the one costly step, the update of the columns not yet
    quantized (rows x cols^2 operations: 2 x 10^14 for a 2560 x 9216 matrix), done in float32 instead of float64,
    and the two error figures measured on `sample` rows instead of all. Returns the same tuple. A float64 H is worked
    on in place (only its diagonal changes) and handed back as it was: a copy is 1.6 GB at width 14,336."""
    W0 = W.double(); H = H.double(); n = W.shape[1]; diagonal = torch.diag(H).clone()
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W0 = W0.clone(); W0[:, dead] = 0
    H.diagonal().add_(damp * torch.diag(H).mean())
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
    rtn = torch.clamp(torch.round(Ws / scale[rows]), lo, hi) * scale[rows]     # for the error figure only; never stored
    out = codes, sc1.float(), rel(rtn), rel(codes[rows].double() * scale[rows]); H.diagonal().copy_(diagonal)
    return out


def best_alpha(samples, bits):
    """d1q.best_alpha with the search continued upward: the step factor minimising the mean squared error of
    quant_rows on calibration rows. d1q's grid stops at 3 x the Gaussian optimum; one input of this model (the first
    layer's feed-forward middle, heavy-tailed) sits at that edge, so the grid goes on to 8 x. Same result for an
    input whose optimum is inside d1q's grid."""
    x = samples.float(); best = (None, 1e30)
    centre = {4: 0.335, 8: 0.031}.get(bits, 2.0 ** (2 - bits) * 1.3)
    for f in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0, 2.4, 3.0, 3.6, 4.3, 5.2, 6.5, 8.0]:
        a = centre * f; c, st = d1q.quant_rows(x, a, bits)
        err = ((c * st - x) ** 2).sum().item()
        if err < best[1]: best = (a, err)
    return best[0], best[1] / (x ** 2).sum().item()


# Channel equalisation. The quantizer's step is one number per token row (alpha * rms of the whole row), so a GEMM
# input whose channels differ widely in size spends its 8 bits on the large ones. Scaling channel j of the input by
# d[j] and column j of every matrix that reads it by 1 / d[j] leaves the float model unchanged and lets the
# quantizer see an evener row. d is folded where the release already has a free per-channel factor in front of the
# GEMM input, so the file format and the backends are untouched:
#   gdn_in / attn_in / ffn_in   the RMSNorm weight before them (stored as 1 + w), any d
#   ffn_mid                     the rows of up_proj (silu(gate) * up is linear in up), any d
#   attn_out                    the rows of v_proj: one d per key/value head channel, shared by the heads it serves
#   gdn_out                     the gated norm's weight: one d per value channel, shared by all heads
HEADS = {}    # head counts of the loaded model (Decider.__init__): kv, per_kv, value

def eq_expand(kind, d):
    """A group's free scale vector -> one factor per input channel."""
    if kind == "attn_out": kv, rep = HEADS["kv"], HEADS["per_kv"]; return d.reshape(kv, 1, -1).expand(kv, rep, d.numel() // kv).reshape(-1)   # [kv head][heads it serves][head_dim]
    if kind == "gdn_out" and d.numel() == HEADS["vdim"]: return d.repeat(HEADS["value"])           # [value head][Dv], one factor per value channel
    return d                                                                                        # (gdn_out with a per-head gated norm: any d)


def eq_shared(kind, v, per_head=False):
    """A per-channel quantity summed over the channels that must share one factor. per_head: the gated norm's
    weight is [value heads, Dv] instead of [Dv], so a gated delta net's output has one factor per channel."""
    if kind == "gdn_out" and per_head: return v
    if kind == "attn_out": return v.reshape(HEADS["kv"], HEADS["per_kv"], -1).sum(1).reshape(-1)
    if kind == "gdn_out": return v.reshape(HEADS["value"], -1).sum(0)
    return v


class PerHeadGatedNorm(nn.Module):
    """The release's gated RMS norm with a weight per value head: weight[h][j] in place of weight[j]. The release
    calls it on rows [tokens * heads, Dv], heads innermost."""
    def __init__(self, norm, d):
        super().__init__()
        self.weight = nn.Parameter(norm.weight.detach()[None, :] * d); self.eps = norm.variance_epsilon
    def forward(self, hidden_states, gate):
        h = hidden_states.float(); h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        hv, dv = self.weight.shape
        h = (self.weight * h.reshape(-1, hv, dv)).reshape(-1, dv)
        return (h * torch.nn.functional.silu(gate.float())).to(hidden_states.dtype)


def equalize(model, eq):
    """Fold eq = {group name: free scale vector} into the release's float model, in place. Exact up to float rounding."""
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            def norm_times(norm, d): norm.weight.copy_((1.0 + norm.weight) * d - 1.0)
            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn; d = eq[f"L{i}.gdn_in"]; norm_times(layer.input_layernorm, d)
                for m in (la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b): m.weight.div_(d)
                d = eq[f"L{i}.gdn_out"]; la.out_proj.weight.div_(eq_expand("gdn_out", d))
                if d.numel() == la.norm.weight.numel(): la.norm.weight.mul_(d)
                else: la.norm = PerHeadGatedNorm(la.norm, d.reshape(HEADS["value"], -1))
            else:
                sa = layer.self_attn; d = eq[f"L{i}.attn_in"]; norm_times(layer.input_layernorm, d)
                for m in (sa.q_proj, sa.k_proj, sa.v_proj): m.weight.div_(d)
                d = eq[f"L{i}.attn_out"]; sa.v_proj.weight.mul_(d[:, None]); sa.o_proj.weight.div_(eq_expand("attn_out", d))
            d = eq[f"L{i}.ffn_in"]; norm_times(layer.post_attention_layernorm, d)
            layer.mlp.gate_proj.weight.div_(d); layer.mlp.up_proj.weight.div_(d)
            d = eq[f"L{i}.ffn_mid"]; layer.mlp.up_proj.weight.mul_(d[:, None]); layer.mlp.down_proj.weight.div_(d)


def eq_stats(st, gname, eq):
    """Calibration statistics of a GEMM input (rotated basis) after equalisation: x' -> T x', T = H128 diag(d) H128
    per block (the sign flips commute with d). Exact: no second calibration pass is needed."""
    d = eq_expand(gname.split(".")[1], eq[gname]).double(); n = d.numel(); H128 = d1q.H128.double()
    T = torch.stack([(H128 * d[b:b + 128]) @ H128 for b in range(0, n, 128)])            # T is symmetric and block-diagonal: multiplied block by block
    right = lambda x: torch.einsum("rbi,bij->rbj", x.double().reshape(len(x), -1, 128), T).reshape(len(x), n)
    return {"H": right(right(st["H"]).T.contiguous()).T.contiguous(), "n": st["n"], "samples": right(st["samples"]).float()}
