"""8-bit float weights (OCP E4M3: sign, 4 exponent bits biased by 7, 3 mantissa bits; no infinities, 0x7F / 0xFF
are NaN and never written). A weight row is stored as E4M3 bytes and ONE float scale per output row:

    y[o] = scale[o] * sum_k x[k] * e4m3(code[o, k])        x: the float input row, in the model's own basis

No rotation and no activation codes: the product is float (fp16 operands on a card, float32 sums). Every byte
comes out of the GPTQ loop below, which takes its nearest-value step on the E4M3 grid; no rounded tensor is kept."""
import torch, d1q

def table():
    """value of every byte, float64 [256]; NaN at 0x7F and 0xFF."""
    b = torch.arange(256); s = 1 - 2 * (b >> 7).double(); e = (b >> 3) & 15; m = (b & 7).double()
    v = torch.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e.double() - 7)) * s
    v[0x7F] = v[0xFF] = float("nan")
    return v
TABLE = table()
_pos = TABLE[:0x7F]                                     # 0 .. 448 ascending, bytes 0x00 .. 0x7E
MAXV = float(_pos[-1])                                  # 448
_mid = (_pos[1:] + _pos[:-1]) / 2

def nearest(x):
    """Nearest E4M3 value of x / its byte, ties to the smaller magnitude; x is clamped to +-448."""
    i = torch.bucketize(x.abs(), _mid, right=False)     # index into _pos
    return torch.where(x < 0, -_pos[i], _pos[i]), torch.where((x < 0) & (i > 0), i + 0x80, i).to(torch.uint8)

def decode(codes): return TABLE[codes.long()]

def unrotate_hessian(H, s):
    """Statistics are kept for x' = H128 (s * x); the Hessian of x itself is R H' R^T with R = diag(s) H128."""
    d = H.shape[0]; B = d1q.H128.double()
    M = (H.reshape(d, d // d1q.BLOCK, d1q.BLOCK) @ B).reshape(d, d)                    # H' B
    M = (M.T.reshape(d, d // d1q.BLOCK, d1q.BLOCK) @ B).reshape(d, d).T                # B H' B
    return M * s.double()[:, None] * s.double()[None, :]

def gptq(W, H, damp, blocksize=128):
    """GPTQ of W [out, in] against the Hessian H [in, in] of its input onto scale[o] * E4M3.
    The scale puts the row's largest magnitude between 224 and 448 (16 candidates, Hessian-diagonal-weighted
    error; nothing is clipped). Returns (bytes uint8 [out, in], scale [out], relative output error of the plain
    nearest-value grid (a figure only, never stored), the same after GPTQ)."""
    W = W.double().clone(); H = H.double().clone(); n = W.shape[1]
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += torch.eye(n, dtype=torch.float64) * damp * torch.diag(H).mean()
    hd = torch.diag(H); mx = W.abs().amax(1, keepdim=True).clamp_min(1e-30)
    best = torch.full((W.shape[0], 1), float("inf"), dtype=torch.float64); scale = mx / MAXV
    for i in range(16):
        sc = mx / MAXV * 2.0 ** (i / 16)
        e = (((nearest(W / sc)[0] * sc - W) ** 2) * hd).sum(1, keepdim=True)
        better = e < best; best = torch.where(better, e, best); scale = torch.where(better, sc, scale)
    scale = scale.float().double()                      # the stored scale is float32: solve against that value
    W0 = W.clone(); start = nearest(W0 / scale)[0] * scale
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros(W.shape, dtype=torch.uint8); Q = torch.zeros_like(W); s1 = scale[:, 0]
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n); Wb = W[:, i1:i2].clone(); Eb = torch.zeros_like(Wb); Hb = Hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            w = Wb[:, j]; d = Hb[j, j]
            v, c = nearest(w / s1); q = v * s1
            Q[:, i1 + j] = q; codes[:, i1 + j] = c; err = (w - q) / d
            Wb[:, j:] -= err[:, None] * Hb[j, j:][None, :]; Eb[:, j] = err
        W[:, i2:] -= Eb @ Hinv[i1:i2, i2:]
    def rel(A):
        D = A - W0; return ((D @ H) * D).sum().item() / max(((W0 @ H) * W0).sum().item(), 1e-30)
    assert torch.equal(decode(codes) * scale, Q) and not ((codes & 0x7F) == 0x7F).any()
    return codes, scale[:, 0].float(), rel(start), rel(Q)
