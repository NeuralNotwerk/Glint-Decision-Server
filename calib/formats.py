"""Number formats of a build, and the steps every family's build / evalq / pack / golden scripts share for them.

A configuration names, per GEMM input, [weights, activations]. Integers: [8, 8], [4, 8], [4, 4]. Floats: a format of
KINDS with E4M3 activations, ["fp8", "e4m3"], ["mxfp4", "e4m3"], or NVIDIA's NVFP4 on both sides, ["nvfp4", "nvfp4"].
A format is an element grid and a scale layout:

    W[o, k] = scale[o] * S[o, k // block] * v(code[o, k])         S: E8M0 (a power of two) or E4M3; absent = 1

in the model's own basis (integers live in the rotated one). An input row is E4M3 too, with one step per row:

    step = max(max|x|, 1e-12) / 448;  a = nearest E4M3 of x / step, ties to the even byte;  y = step * sum_k v(a[k]) W[o, k]

NVFP4 activations have 4-bit E2M1 codes and an E4M3 scale per 16 inputs, chosen from the row at run time:

    step = max(max|x|, 1e-12) / 2688;  S = E4M3 nearest to max|x in the block| / step / 6, at least 2^-9;  a = nearest E2M1 of x / (step S)

NVFP4 weights have one scale for the whole tensor besides their block scales, as NVIDIA defines the format
(Model Optimizer, qtensor/nvfp4_tensor.py: tensor scale = max / (6 * 448)); every other kind has one per row.

The row's largest value is sent to the grid's largest: a float grid has the same relative error in every octave, so a step
has nothing else to choose. The weights are GPTQ-solved, codes and scales: the row scale and every block's scale by the
Hessian-weighted error, a block's when the loop reaches it, from the weights as error feedback has left them.
Nothing is rounded: a "nearest value" step happens only inside that loop."""
import os, collections, torch, d1q

Kind = collections.namedtuple("Kind", "element bits block block_scale span")
# span: how far apart, in octaves, the block scales of one row may sit. Within 14 a row of E2M1 blocks widens exactly to
# E4M3 bytes with one scale, which is what an FP8 matrix unit runs; 22 is as much for E4M3 blocks widened to fp16.
KINDS = {"fp8": Kind("e4m3", 8, 0, None, 0), "fp8e5m2": Kind("e5m2", 8, 0, None, 0), "fp4": Kind("e2m1", 4, 0, None, 0),
         "mxfp8": Kind("e4m3", 8, 32, "e8m0", 22), "mxfp4": Kind("e2m1", 4, 32, "e8m0", 14), "nvfp4": Kind("e2m1", 4, 16, "e4m3", 0)}
ACTS = {"e4m3": 8, "nvfp4": 4}       # float activation codes and their bits


def _grid(ebits, mbits, top):
    """The non-negative values of a float grid in code order; `top`: how many codes are numbers."""
    bias = 2 ** (ebits - 1) - 1
    return torch.tensor([(m / 2 ** mbits * 2.0 ** (1 - bias)) if e == 0 else (1 + m / 2 ** mbits) * 2.0 ** (e - bias)
                         for e in range(2 ** ebits) for m in range(2 ** mbits)][:top], dtype=torch.float64)
GRID = {"e4m3": _grid(4, 3, 127), "e5m2": _grid(5, 2, 124), "e2m1": _grid(2, 1, 8)}      # up to 448, 57344, 6
SIGN = {"e4m3": 128, "e5m2": 128, "e2m1": 8}
MID = {k: (g[1:] + g[:-1]) / 2 for k, g in GRID.items()}
_VALUE = {}
for _k, _g in GRID.items():
    _t = torch.full((2 * SIGN[_k],), float("nan"), dtype=torch.float64); _t[:len(_g)] = _g; _t[SIGN[_k]:SIGN[_k] + len(_g)] = -_g; _VALUE[_k] = _t


_TABLES = {}
def _tables(element, x):
    """The grid and the upper bound of what goes to each of its values, on x's device and in its type. A midpoint belongs to
    the even code, so below an odd one the bound is the number just under the midpoint."""
    key = (element, x.dtype, x.device)
    if key not in _TABLES:
        m = MID[element].to(x.dtype); odd = torch.arange(len(m)) % 2 == 1
        _TABLES[key] = GRID[element].to(x), torch.where(odd, torch.nextafter(m, torch.full_like(m, -1)), m).to(x.device)
    return _TABLES[key]

def nearest(x, element):
    """(value, code) of the grid value nearest to x, ties to the even code, clamped to the grid; zero is code 0."""
    g, m = _tables(element, x); i = torch.bucketize(x.abs().contiguous(), m)
    neg = (x < 0) & (i > 0); return torch.where(neg, -g[i], g[i]), (i + neg * SIGN[element]).to(torch.uint8)

def decode(codes, element): return _VALUE[element].to(codes.device)[codes.long()]

def arg(s):
    """A build script's WBITS / ABITS argument: a number of bits, or a name (fp8, mxfp4 ...; e4m3, nvfp4)."""
    if s.isdigit(): return int(s)
    assert s in KINDS or s in ACTS, f"{s}: a number of bits, one of {', '.join(KINDS)}, or for activations {', '.join(ACTS)}"
    return s

def is_float(w): return isinstance(w, str)


# --- statistics and solve -------------------------------------------------------------------------------------------
def unrotate(H, s):
    """Statistics are kept for x' = H128 (s * x); the Hessian of x itself is R H' R^T with R = diag(s) H128."""
    d, n = H.shape[0], d1q.BLOCK; B = d1q.H128.double()
    M = (H.reshape(d, d // n, n) @ B).reshape(d, d); M = (M.T.reshape(d, d // n, n) @ B).reshape(d, d).T
    return M * s.double()[:, None] * s.double()[None, :]

def prepare(st, s, a, best_alpha):
    """(Hessian + the input's own quantization noise, alpha or None, the noise relative to the signal) of a GEMM input
    from its kept statistics. Integer codes have one step a row, so their noise is the same on every channel; a float
    code's is in proportion to the channel's own power, and with block scales also to what shares its block: measured."""
    H = st["H"].double()
    if is_float(a):
        x = d1q.rotate(st["samples"].float(), torch.ones(len(s))) * s
        _, step, v = quant_rows(x, a); e, p = ((v * step - x) ** 2).double().sum(0), (x.double() ** 2).sum(0); rel = (e.sum() / p.sum()).item()
        H = unrotate(H, s); H.diagonal().mul_(1 + (rel if a == "e4m3" else e / p.clamp_min(1e-300))); return H, None, rel
    alpha, rel = best_alpha(st["samples"], a)
    H.diagonal().add_(rel * torch.diag(H).mean()); return H, alpha, rel           # in place: a copy is 1.6 GB at width 14,336

DEVICE = os.environ.get("DQ_DEVICE") or "cpu"     # "xpu", "cuda": the solve, of every family, runs there, in the same float64; the card must have it
_on_card = (None, None)                                 # the last Hessian there: the matrices of one input share it

def solve(W, s, Hn, w, gptq):
    """The calibrated matrix as build.py caches it. W: the release's weight, in its own basis; gptq: the family's
    integer solver."""
    global _on_card
    if not is_float(w): W = d1q.rotate_weight(W, s)
    if DEVICE != "cpu":
        if _on_card[0] is not Hn: _on_card = (None, None); _on_card = (Hn, _move(Hn, DEVICE))
        W, Hn = W.to(DEVICE), _on_card[1]
    r = gptq_float(W, Hn, w) if is_float(w) else gptq(W, Hn, w, 0.01)
    c = {"codes": r[0].cpu(), "scale": r[1].cpu(), "err_start": r[-2], "err_gptq": r[-1]}
    return {**c, "kind": w, **({} if r[2] is None else {"block_scale": r[2].cpu()})} if is_float(w) else c

def _blocks(W, h, row, k, lo, hi):
    """The best scale of a block for every row. W [..., block], h [block], or [blocks, block] for W [rows, blocks, block]: the
    loss weight of a column; row, lo, hi, of W's shape without its last dimension or [rows, 1]: the row scale and the
    exponents allowed (E8M0). Returns (S values, error)."""
    top = W.abs().amax(-1) / (row * GRID[k.element][-1].item()); best = S = None
    if k.block_scale == "e8m0":
        e = torch.ceil(torch.log2(top.clamp_min(1e-300)) - 1e-9); cands = [torch.exp2(torch.minimum(torch.maximum(e - i, lo), hi)) for i in range(3 if k.bits == 4 else 2)]
    else:
        g = _tables(k.block_scale, top)[0]; i = nearest(top, k.block_scale)[1].long()       # every scale from about 0.4 to 1.6 times the one that fits the largest weight
        cands = [g[(i + j).clamp(1, len(g) - 1)] for j in (0, *range(-11, 0), *range(1, 7))]
    for c in cands:
        q = (c * row)[..., None]; e = ((nearest(W / q, k.element)[0] * q - W) ** 2 * h).sum(-1)
        if best is None: best, S = e, c
        else: S = torch.where(e < best, c, S); best = torch.minimum(e, best)
    return S, best

def _move(A, device, rows=1024):
    """A.to(device) in slices: one copy of 1.6 GB (width 14,336) was refused by an Arc card with 20 GB free."""
    if A.device == torch.device(device): return A
    B = torch.empty(A.shape, dtype=A.dtype, device=device)
    for i in range(0, len(A), rows): B[i:i + rows] = A[i:i + rows].to(device)
    return B

def gptq_float(W, H, kind, damp=0.01, step=128, sample=256):
    """GPTQ of W [out, in] against the Hessian H [in, in] of its input onto a format of KINDS. Returns (codes uint8
    [out, in], scale float32 [out], block scale bytes [out, blocks] or None, relative output error of the nearest values
    under the starting scales (a figure only, never kept), the same after the solve)."""
    if W.device.type == "xpu": torch.xpu.empty_cache()       # the last matrix's buffers: a wide input's Hessian needs a large piece
    k = KINDS[kind]; W = W.double().clone(); H = H.double().clone(); m, n = W.shape; mxv = GRID[k.element][-1].item()
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H.diagonal().add_(damp * torch.diag(H).mean())
    # On the CPU: PyTorch has no Cholesky for Arc cards and would copy to the CPU and back for each of the three steps.
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(_move(H, "cpu"))), upper=True); U = _move(U, H.device); U32 = U.float()
    loss = 1 / torch.diag(U) ** 2                       # what an error in a column costs once the later columns have made up for it
    void = W.abs().amax(1) < 1e-12; W[void] = 0             # rows a release left at practically nothing (1e-37 seen): zeros in every format
    mx = W.abs().amax(1).clamp_min(1e-12); B = k.block; nb = -(-n // B) if B else 0; none = torch.zeros(m, dtype=torch.float64, device=W.device)
    P = torch.nn.functional.pad(W, (0, nb * B - n)) if B else W; Lp = torch.nn.functional.pad(loss, (0, P.shape[1] - n)); best = scale = K = None
    if not B:                                           # a wide grid: where the row's top sits in its octave. A narrow one: how much to clip
        tries = [mx / mxv * f for f in ([1.0 - 0.05 * i for i in range(13)] if k.bits == 4 else [2.0 ** (i / 16) for i in range(16)])]
    elif k.block_scale == "e8m0": tries = [mx / mxv * 2.0 ** (-i / 8) for i in range(8)]
    else: tries = [mx / mxv / 160 * 2.0 ** (-i / 4) for i in range(4)]                    # over an octave, and room above for error feedback
    whole = kind == "nvfp4"; many = max(1, 2 ** 24 // (m * B)) if B else 0                                             # blocks at a time
    if whole: tries = [t.amax().expand(m) for t in tries]                                                            # one scale for the tensor
    for sc in tries:
        sc = sc.float().double()
        if not B: e = ((nearest(W / sc[:, None], k.element)[0] * sc[:, None] - W) ** 2 * loss).sum(1); top = none
        else:
            e = none.clone(); top = none - 1e9
            for b in range(0, nb, many):
                S, eb = _blocks(P[:, b * B:(b + many) * B].unflatten(1, (-1, B)), Lp[b * B:(b + many) * B].unflatten(0, (-1, B)), sc[:, None], k, none[:, None] - 60, none[:, None] + 60)
                e += eb.sum(1); top = torch.maximum(top, torch.log2(S).amax(1))
        if whole: e = e.sum().expand(m)
        if best is None: best, scale, K = e, sc, top
        else: hit = e < best; best = torch.minimum(e, best); scale = torch.where(hit, sc, scale); K = torch.where(hit, top, K)
    K = None if K is None else torch.where(void, none, K)     # and an ordinary scale: the search has no top block to find in them
    if k.block_scale == "e8m0": scale = scale * torch.exp2(K); assert torch.equal(scale.float().double(), scale)       # the row's largest block scale is 1
    rows = torch.randperm(m, generator=torch.Generator().manual_seed(0))[:sample].to(W.device); W0 = W[rows]; base = max(((W0 @ H) * W0).sum().item(), 1e-300)
    def rel(A): D = A - W0; return ((D @ H) * D).sum().item() / base
    lo, hi = none + 1 - k.span, none + 1; S = torch.ones(m, max(nb, 1), dtype=torch.float64, device=W.device); codes = torch.zeros(m, n, dtype=torch.uint8, device=W.device)
    if B: S0 = _blocks(P[rows].unflatten(1, (-1, B)), Lp.unflatten(0, (-1, B)), scale[rows][:, None], k, lo[rows][:, None], hi[rows][:, None])[0].repeat_interleave(B, 1)[:, :n]
    else: S0 = 1.0
    q0 = S0 * scale[rows][:, None]; start = rel(nearest(W0 / q0, k.element)[0] * q0); Wc = W.float()
    for i1 in range(0, n, step):
        i2 = min(i1 + step, n); Wb = Wc[:, i1:i2].double(); Eb = torch.zeros_like(Wb); Ub = U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            if B and j % B == 0: S[:, (i1 + j) // B] = _blocks(Wb[:, j:j + B], loss[i1 + j:min(i1 + j + B, i2)], scale, k, lo, hi)[0]
            q = scale * S[:, (i1 + j) // B] if B else scale; v, codes[:, i1 + j] = nearest(Wb[:, j] / q, k.element)
            err = (Wb[:, j] - v * q) / Ub[j, j]; Wb[:, j:] -= err[:, None] * Ub[j, j:][None, :]; Eb[:, j] = err
        if i2 < n: Wc[:, i2:] -= Eb.float() @ U32[i1:i2, i2:]
    SB = None if not B else (torch.log2(S) + 127).to(torch.uint8) if k.block_scale == "e8m0" else nearest(S, k.block_scale)[1]
    c = {"codes": codes[rows], "scale": scale[rows].float(), "kind": kind, **({} if SB is None else {"block_scale": SB[rows]})}
    return codes, scale.float(), SB, start, rel(weight(c, torch.float64))


# --- simulation -----------------------------------------------------------------------------------------------------
def weight(c, dtype=torch.float32):
    """The matrix a solved entry stands for: integers in the rotated basis, floats in the model's own."""
    if "kind" not in c: return c["codes"].to(dtype) * c["scale"].to(dtype)[:, None]
    k = KINDS[c["kind"]]; W = decode(c["codes"], k.element) * c["scale"].double()[:, None]
    if k.block:
        S = c["block_scale"]; S = torch.exp2(S.double() - 127) if k.block_scale == "e8m0" else decode(S, k.block_scale)
        W = W * S.repeat_interleave(k.block, 1)[:, :W.shape[1]]
    assert torch.isfinite(W).all(); return W.to(dtype)

def quant_rows(x, a):
    """(codes, step, codes as numbers) of every input row; an NVFP4 row's codes are followed by its block scales."""
    top = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    if a == "e4m3": step = top / 448.0; v, c = nearest(x / step, a); return c, step, v
    step = top / 2688.0; n = x.shape[-1]; m = torch.nn.functional.pad(x.abs(), (0, -n % 16)).unflatten(-1, (-1, 16)).amax(-1)
    S, sc = nearest(m / step / 6.0, "e4m3"); S, sc = S.clamp_min(2.0 ** -9), sc.clamp_min(1); S = S.repeat_interleave(16, -1)[..., :n]
    v, c = nearest(x / (step * S), "e2m1"); return torch.cat([c, sc], -1), step, v * S

NOISE = float(os.environ.get("GLINT_NOISE", 0))     # the noise-floor control (skills/glint-add-model/references/testing.md)
def encode(g, x):
    """(codes, step, codes as numbers) of a GEMM input in group g. GLINT_NOISE=1e-6 first moves every value by that
    relative amount at random: how far the answers move is what rounding alone does to them."""
    if NOISE: x = x * (1 + NOISE * torch.randn_like(x))
    if is_float(g.bits): return quant_rows(x, g.bits)
    codes, step = d1q.quant_rows(d1q.rotate(x, g.s), g.alpha, g.bits); return codes, step, codes

def setup(g, w, a, alpha):
    """A group about to run weights of format w on activations a (0 or None: float activations)."""
    assert a in ((*ACTS, 0, None) if is_float(w) else (8, 4, 0, None)), f"{g.name}: weights {w} with activations {a}"
    g.mode, g.bits, g.alpha, g.plain, g._last = "quant", a or None, alpha, is_float(w), None

def install(ql, w, a, c, keep=False):
    """Put a solved matrix into its wrapped linear, whose float weight is dropped; keep=True holds the codes for golden()."""
    setup(ql.group, w, a, c["alpha"]); ql.qweight = weight(c); ql.lin = None
    if keep: ql.solved = c

def golden(g, x, c):
    """One GEMM of a golden pass, exactly: (its output [1, rows, out], what the file keeps of it). Integers keep the int32
    sums `acc`, which a kernel repeats bit for bit; floats keep the output `y`, which it meets within a tolerance."""
    codes, step, a = encode(g, x); T = {"x": x[0].half(), "codes": codes[0].to(torch.uint8 if is_float(g.bits) else torch.int8), "step": step[0, :, 0].float()}
    if is_float(g.bits): y = (a.double() @ weight(c, torch.float64).T * step.double()).float(); return y, {**T, "y": y[0]}
    acc = a.double() @ c["codes"].double().T; assert acc.abs().max() < 2 ** 31
    return (acc * step.double() * c["scale"].double()).float(), {**T, "acc": acc[0].to(torch.int32)}


# --- container ------------------------------------------------------------------------------------------------------
def rows_of(c, rows):
    """A solved entry cut to some of its output rows (None: all)."""
    return c if rows is None else {**c, **{k: c[k][rows] for k in ("codes", "scale", "block_scale") if k in c}}

def pack4(codes):
    """Two codes a byte, element 2i in the low nibble (integers in two's complement); an odd row ends in a zero code."""
    c = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    if c.shape[1] % 2: c = torch.cat([c, torch.zeros(c.shape[0], 1, dtype=torch.uint8)], 1)
    return c[:, 0::2] | (c[:, 1::2] << 4)

def unpack4(p, n, signed=True):
    c = torch.stack([p & 0xF, p >> 4], 2).reshape(p.shape[0], -1)[:, :n]
    return torch.where(c > 7, c.to(torch.int8) - 16, c.to(torch.int8)) if signed else c

def store(T, man, cname, g, w, a, c):
    """One matrix `cname` of the container and its GEMM input g into the tensors T and the manifest; c: a solved entry."""
    f = is_float(w); assert f == is_float(a) and c.get("kind") == (w if f else None); bits = KINDS[w].bits if f else w
    T[f"{cname}.codes"] = pack4(c["codes"]) if bits == 4 else c["codes"].contiguous(); T[f"{cname}.scale"] = c["scale"].contiguous()
    lin = {"weight_bits": bits, "shape": list(c["codes"].shape), "input": g.name, "rel_output_err": c["err_gptq"], "hessian_rows": c["hessian_rows"]}
    if f:
        k = KINDS[w]; lin["weight_kind"] = {"element": k.element, **({"block": k.block, "block_scale": k.block_scale} if k.block else {})}
        if k.block: T[f"{cname}.block_scale"] = c["block_scale"].contiguous()
        entry = {"act_bits": ACTS[a], "act_kind": a, "act_rel_mse": c["act_relerr"], "width": g.d}
    else:
        T.setdefault(f"{g.name}.signs", g.s.to(torch.int8)); entry = {"act_bits": a, "alpha": c["alpha"], "act_rel_mse": c["act_relerr"], "width": g.d}
    assert man["groups"].setdefault(g.name, entry) == entry, f"{g.name}: its matrices were solved for different steps"
    man["linears"][cname] = lin

def verify(tensor, cname, w, c):
    """The written file's codes (`tensor`: name -> tensor) are the calibrated ones."""
    bits = KINDS[w].bits if is_float(w) else w; got = tensor(f"{cname}.codes")
    assert torch.equal(unpack4(got, c["codes"].shape[1], not is_float(w)) if bits == 4 else got, c["codes"]), cname
    if "block_scale" in c: assert torch.equal(tensor(f"{cname}.block_scale"), c["block_scale"]), cname

def widths(man):
    """Which matrices are at which width: per pair of formats its share of the multiply work and its GEMM inputs, by kind."""
    import re
    names = {(v.element, v.block): k for k, v in KINDS.items()}; out = {}; total = sum(l["shape"][0] * l["shape"][1] for l in man["linears"].values())
    for l in man["linears"].values():
        g = man["groups"][l["input"]]; k = l.get("weight_kind"); layer, _, kind = l["input"].rpartition(".")
        pair = f"{names[k['element'], k.get('block', 0)]} x {'fp8' if g['act_kind'] == 'e4m3' else g['act_kind']}" if k else f"int{l['weight_bits']} x int{g['act_bits']}"
        e = out.setdefault(pair, {"work": 0, "inputs": {}}); e["work"] += l["shape"][0] * l["shape"][1] / total; e["inputs"].setdefault(kind, set()).add(layer)
    def runs(layers):
        """L8, L9, L10, L12 -> L8-L10 L12"""
        s = sorted((re.match(r"(\D*)(\d*)$", x).groups() for x in layers), key=lambda t: (t[0], int(t[1] or 0))); r = []
        for a, i in s:
            if r and i and r[-1][0] == a and int(i) == int(r[-1][2]) + 1: r[-1][2] = i
            else: r.append([a, i, i])
        return " ".join(f"{a}{i}" if i == j else f"{a}{i}-{a}{j}" for a, i, j in r)
    return {p: {"work": round(e["work"], 4), "inputs": {k: runs(v) for k, v in e["inputs"].items()}} for p, e in out.items()}

def describe(man):
    """The manifest entries that say how to read the codes."""
    f = {"weight_kind" in l for l in man["linears"].values()}
    ints = {"rotation": "x' = H128 (signs * x) per block of 128, H orthonormal Sylvester-Hadamard",
            "activation": "codes = clamp(round_half_even(x' / (alpha * rms(x))), -2^(b-1), 2^(b-1)-1), per token row", "weights": "signed codes, one scale per output row, no zero point"}
    floats = {"float_activation": "E4M3 of x / step, nearest, ties to even; step = max(max|x|, 1e-12) / 448 per token row; no rotation",
              "nvfp4_activation": "E2M1 of x / (step * S), nearest, ties to even; step = max(max|x|, 1e-12) / 2688 per token row; S = E4M3 nearest to max|x| / step / 6 per 16 inputs, at least 2^-9",
              "float_weights": "W[o][k] = scale[o] * block_scale[o][k / block] * value(code); one scale per output row, block scales where weight_kind has them"}
    if not any(g.get("act_kind") == "nvfp4" for g in man["groups"].values()): floats.pop("nvfp4_activation")
    return {"format": "d1q-2" if True in f else "d1q-1", "widths": widths(man), **(ints if False in f else {}), **(floats if True in f else {})}
