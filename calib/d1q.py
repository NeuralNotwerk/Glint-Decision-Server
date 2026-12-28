"""d1-2B on CPU under HF transformers (the release's own code), full precision or with calibrated integer
GEMMs simulated exactly (integer codes x integer codes, float glue). Shared by every script here.

Environment (the defaults are d1-2B's): D1_REPO and D1_REV = another d1 release on the same trunk
(LiquidAI/d1-Omni-2B), or D1_REPO = a release folder (tiny.py's); D1_WORK = where the request sets, statistics,
builds and outputs are, default /work; D1_THREADS. Outside a container these scripts need no other setup."""
import json, os, sys, time, math
import torch, torch.nn as nn, torch.nn.functional as F

REPO = os.environ.get("D1_REPO", "LiquidAI/d1-2B")
REV = os.environ.get("D1_REV", "8d1a2371d74692795ed438fef5c425f2978c80f0" if REPO == "LiquidAI/d1-2B" else "")
WORK = os.environ.get("D1_WORK", "/work")
THREADS = int(os.environ.get("D1_THREADS", "8"))   # for the scripts that take no thread count (pack.py, golden.py)
NAME = os.path.basename(os.path.normpath(REPO)).lower()   # the model's name in file names: d1-2b, d1-omni-2b
if not REV and not os.path.isdir(REPO): sys.exit(f"D1_REV: name the revision of {REPO} (a build records what it was made from)")

def load(threads=None):
    from transformers import AutoModel
    if threads: torch.set_num_threads(threads)
    m = AutoModel.from_pretrained(REPO, revision=REV or None, trust_remote_code=True, dtype=torch.float32).eval()
    return m

def lm_layers(m):
    """The language model's decoder layers. The vision tower is not touched (no production request has media), nor are
    an omni checkpoint's audio encoder and speech decoder, which have LFM layers of their own."""
    n = getattr(m.config, "text_config", m.config).num_hidden_layers
    for name, mod in m.named_modules():
        if name.endswith("language_model.layers") and isinstance(mod, nn.ModuleList) and len(mod) == n:
            return name, mod
    raise RuntimeError("language layers not found")

def gemms(m):
    """name -> nn.Linear for every weight GEMM of the language model, in execution order."""
    base, layers = lm_layers(m); out = {}
    for i, layer in enumerate(layers):
        for n, mod in layer.named_modules():
            if isinstance(mod, nn.Linear): out[f"L{i}.{n}"] = mod
    return out

def answer_all(m, rows, out_path, log=None, resume=True):
    done = set()
    if resume and os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path)}
    t0 = time.time()
    with open(out_path, "a") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = time.time()
            out = m.system_one(r["request"]["state"], r["request"]["questions"])
            f.write(json.dumps({"id": r["id"], "answers": out["answers"], "usage": out.get("usage"),
                                "seconds": round(time.time() - t, 3)}, default=float) + "\n"); f.flush()
            if log and i % 20 == 0: print(f"{log} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)

def read_rows(path): return [json.loads(l) for l in open(path)]

# ---------------------------------------------------------------------------------------------------------
# Integer GEMM format ("d1q"): what a 4-bit dot-product-accumulate kernel can execute directly.
#   input row x (one token, width d = 2048 or 7680)
#     -> x' = H128 (s * x) per block of 128 (sign flips s, orthonormal Hadamard; fused into the weights)
#     -> a = clamp(round(x' / step), -2^(b-1), 2^(b-1)-1),  step = alpha * rms(x)      [alpha: calibrated, per GEMM input]
#   weight row w' = (w * s) H128^T per block -> q = signed b-bit codes, one scale per OUTPUT row, no zero point
#   y[o] = (step * scale[o]) * sum_k a[k] * q[o, k]         <- the integer dot product, int32 accumulate
# Scales never vary along the reduction dimension, so the sum is a plain s4 x s4 (or s8 x s4, s8 x s8) GEMM.
BLOCK = 128

def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)
H128 = hadamard(BLOCK)

def signs(name, d):
    g = torch.Generator().manual_seed(abs(hash_name(name)) % (2**31))
    return (torch.randint(0, 2, (d,), generator=g) * 2 - 1).float()

def hash_name(name):
    import hashlib
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)

def rotate(x, s):
    """x [..., d] -> H128 (s * x) per block."""
    d = x.shape[-1]
    return ((x * s).reshape(*x.shape[:-1], d // BLOCK, BLOCK) @ H128.to(x.device)).reshape(x.shape)   # H symmetric

def rotate_weight(w, s):
    """W [out, in] -> W' with W' x' == W x."""
    return rotate(w, s)   # rows of W transform like x: (w*s) H, and H H^T = I, s*s = 1

def quant_rows(x, alpha, bits):
    """Per-row integer codes and steps: step = alpha * rms(row)."""
    step = alpha * x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(x / step), lo, hi), step

class Group:
    """One GEMM input (several linears may read it): rotation signs, activation bits and alpha, statistics."""
    def __init__(self, name, d):
        self.name, self.d = name, d
        self.s = signs(name, d)
        self.bits, self.alpha = None, None      # None = float activations (rotated GEMM in float)
        self.mode = "off"                       # off | collect | quant
        self.plain = False                      # quant mode in the model's own basis: float codes (formats.py)
        self.H = None; self.n = 0; self.samples = []; self.buf = []; self.nbuf = 0
        self._last = None; self.fan = 0; self._left = 0; self._seen = None
    def collect(self, x):
        rows = x.reshape(-1, self.d)
        n = rows.shape[0]     # the last 192 rows (the questions and their answer slots) and 128 random earlier ones
        idx = torch.cat([torch.randperm(max(n - 192, 0))[:128], torch.arange(max(n - 192, 0), n)])
        r = rotate(rows[idx].float(), self.s)
        self.buf.append(r); self.nbuf += r.shape[0]
        if self.nbuf >= 2048: self.flush()
        pick = torch.cat([torch.randint(0, r.shape[0], (8,)), torch.arange(r.shape[0] - 4, r.shape[0])])
        self.samples.append(r[pick].half().cpu())
    def flush(self):
        dev = self.s.device; cpu = dev.type == "cpu"            # on a device: products in float32, their sum in float64
        if self.H is None: self.H = torch.zeros(self.d, self.d, device=dev, dtype=torch.float32 if cpu else torch.float64)
        if self.buf:
            r = torch.cat(self.buf); self.H = self.H.addmm_(r.T.contiguous(), r) if cpu else self.H.add_(r.T @ r); self.n += r.shape[0]; self.buf, self.nbuf = [], 0
    def __call__(self, x):
        """The rotated (and, in quant mode, quantized) input. Linears sharing an input reuse it; the copy is dropped
        after the last of them (holding it for the whole request cost ~33 GiB on a 12k-token request)."""
        if self._last is not None and self._last[0] is x:
            xr = self._last[1]; self._left -= 1
            if self._left <= 0: self._last = None
            return xr
        if self.mode == "quant" and self.bits:
            from formats import encode
            _, step, codes = encode(self, x); xr = codes * step
        else: xr = x if self.plain else rotate(x, self.s)
        self._left = self.fan - 1
        self._last = (x, xr) if self._left > 0 else None
        return xr

class QLinear(nn.Module):
    """A language-model linear as a GEMM of codes. `qweight` holds the values they stand for (integers: codes * row scale
    in the rotated basis; floats: formats.weight, in the model's own); with group.mode == 'off' the original float linear runs, and with 'rotated' the float weight on
    the rotated input, which must reproduce it."""
    def __init__(self, lin, group, name):
        super().__init__()
        self.lin, self.group, self.name = lin, group, name
        self.qweight = None
    def forward(self, x):
        g = self.group
        if g.mode == "off" or (g.mode == "quant" and self.qweight is None and not g.bits): return self.lin(x)
        if g.mode == "collect":
            if g._seen != id(x): g.collect(x); g._seen = id(x)
            return self.lin(x)
        xr = g(x)
        if self.qweight is None: return F.linear(xr, self.lin.weight if g.plain else rotate_weight(self.lin.weight, g.s))
        return F.linear(xr, self.qweight)

GROUP_OF = {"conv.in_proj": "conv_in", "conv.out_proj": "conv_out", "feed_forward.w1": "ffn_in", "feed_forward.w3": "ffn_in",
            "feed_forward.w2": "ffn_mid", "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in",
            "self_attn.v_proj": "attn_in", "self_attn.o_proj": "attn_out"}   # gate_proj (16 x 2048) stays float

def wrap(m):
    """Replace the language model's linears with QLinear. Returns ({name: QLinear}, {group name: Group})."""
    base, layers = lm_layers(m); q, groups = {}, {}
    for i, layer in enumerate(layers):
        for n, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear) or n not in GROUP_OF: continue
            gname = f"L{i}.{GROUP_OF[n]}"
            g = groups.setdefault(gname, Group(gname, mod.in_features))
            parent = layer.get_submodule(n.rsplit(".", 1)[0]); ql = QLinear(mod, g, f"L{i}.{n}")
            setattr(parent, n.rsplit(".", 1)[1], ql); q[ql.name] = ql
            g.fan += 1
    return q, groups

def best_alpha(samples, bits):
    """alpha minimising the mean squared error of quant_rows on calibration rows (rotated basis)."""
    x = samples.float(); best = (None, 1e30)
    centre = {4: 0.335, 8: 0.031}.get(bits, 2.0 ** (2 - bits) * 1.3)
    for f in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0, 2.4, 3.0]:
        a = centre * f; c, st = quant_rows(x, a, bits)
        err = ((c * st - x) ** 2).sum().item()
        if err < best[1]: best = (a, err)
    return best[0], best[1] / (x ** 2).sum().item()

def gptq(W, H, bits, damp, blocksize=128):
    """GPTQ (OPTQ) on a rotated weight W [out, in] against the calibration Hessian H [in, in] of its input.
    Signed `bits`-bit codes, one scale per output row chosen by a Hessian-diagonal-weighted clip search.
    Returns (codes int8 [out, in], scale [out], relative output error before/after correction)."""
    W = W.double().clone(); H = H.double().clone(); n = W.shape[1]
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += torch.eye(n, dtype=torch.float64, device=W.device) * damp * torch.diag(H).mean()
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    hd = torch.diag(H); mx = W.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full((W.shape[0], 1), float("inf"), dtype=torch.float64, device=W.device); scale = mx / hi
    for f in ([1.0] if bits >= 8 else [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4]):
        sc = mx * f / hi
        e = (((torch.clamp(torch.round(W / sc), lo, hi) * sc - W) ** 2) * hd).sum(1, keepdim=True)
        better = e < best_err; best_err = torch.where(better, e, best_err); scale = torch.where(better, sc, scale)
    W0 = W.clone()
    rtn = torch.clamp(torch.round(W0 / scale), lo, hi) * scale     # for the error figure only; never stored
    from formats import _move                    # an Arc card has no Cholesky in PyTorch: on the CPU, and the copies in slices
    Hinv = _move(torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(_move(H, "cpu"))), upper=True), H.device)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n); Wb = W[:, i1:i2].clone(); Eb = torch.zeros_like(Wb); Hb = Hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            w = Wb[:, j]; d = Hb[j, j]
            q = torch.clamp(torch.round(w / scale[:, 0]), lo, hi) * scale[:, 0]
            Q[:, i1 + j] = q; err = (w - q) / d
            Wb[:, j:] -= err[:, None] * Hb[j, j:][None, :]; Eb[:, j] = err
        W[:, i2:] -= Eb @ Hinv[i1:i2, i2:]
    def rel(A):
        D = A - W0; return ((D @ H) * D).sum().item() / max(((W0 @ H) * W0).sum().item(), 1e-30)
    codes = torch.round(Q / scale).to(torch.int8)
    return codes, scale[:, 0].float(), rel(rtn), rel(Q)
