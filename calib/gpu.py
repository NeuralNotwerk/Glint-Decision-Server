"""Run one of the calibration scripts on GPUs, unchanged, with the CPU run's own random picks.

  gpu.py <family folder>/<script>.py ARGS...        needs a CUDA or ROCm PyTorch; GPU_SOLVE=cuda:1 GPU_STATS=cuda:1 (default: the last card);
                                                   GPU_FAMILY=<folder> when the script is ../decider4b's and the adapter another family's

What it changes around the script: the model is loaded on the CPU as always and then moved to the first card; new
tensors go there; every random draw (which rows a pass keeps) still comes from the CPU generator, in the same order,
so a GPU pass collects the same rows as a CPU pass; Hessians are summed in float64 (each batch's product in float32);
the wide inputs' Hessians and the GPTQ solve live on the last card; files are written as CPU tensors in the same
format. The solve is the family's own `gptq`, in float64 where it is on the CPU."""
import os, runpy, sys, torch
script = os.path.abspath(sys.argv[1]); sys.argv = sys.argv[1:]; here = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ["GPU_FAMILY"]) if os.environ.get("GPU_FAMILY") else os.path.dirname(script); sys.path.insert(0, here)
for p in filter(None, os.environ.get("GPU_FALLBACK_PATH", "").split(":")): sys.path.append(p)
assert torch.cuda.is_available(); MAIN = torch.device("cuda:0"); LAST = f"cuda:{torch.cuda.device_count() - 1}"
SOLVE, STATS = torch.device(os.environ.get("GPU_SOLVE", LAST)), torch.device(os.environ.get("GPU_STATS", LAST)); ready = False
WIDE = int(os.environ.get("GPU_STATS_WIDER_THAN", 4096))      # Hessians of inputs wider than this go to the last card; 0 = all of them, for a 4B model
for name in ("randperm", "randint"):
    def draw(*a, _f=getattr(torch, name), **k):
        k.pop("device", None); return _f(*a, device="cpu", **k).to(torch.get_default_device())
    setattr(torch, name, draw)
_load, _save = torch.load, torch.save
def load(f, map_location=None, **k): return _load(f, map_location=map_location or (MAIN if ready else "cpu"), **k)
def host(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x, dict): return {k: (host(v).float() if k == "H" and torch.is_tensor(v) else host(v)) for k, v in x.items()}
    return type(x)(map(host, x)) if type(x) in (list, tuple) else x
def save(x, f, **k): return _save(host(x), f, **k)
torch.load, torch.save = load, save
_conv1d = torch.nn.functional.conv1d
def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """The trunk's depthwise causal convolution as shifted multiply-adds: a convolution library compiles a kernel for every new length."""
    x = input; one = lambda v: v if isinstance(v, int) else v[0]
    if not (x.is_cuda and groups == weight.shape[0] == x.shape[1] and weight.shape[1] == 1 and one(stride) == one(dilation) == 1 and isinstance(padding, (int, tuple))):
        return _conv1d(input, weight, bias, stride, padding, dilation, groups)
    x = torch.nn.functional.pad(x, (one(padding),) * 2); k = weight.shape[-1]; n = x.shape[-1] - k + 1
    y = sum(x[..., j:j + n] * weight[None, :, 0, j, None] for j in range(k)); return y if bias is None else y + bias[None, :, None]
torch.nn.functional.conv1d = conv1d
_solve = torch.linalg.solve_triangular
def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    """The delta rule's many small unit lower triangular systems by block inversion: ROCm's batched solver takes 60 times as long, at the same error."""
    n = A.shape[-1]
    if not (A.is_cuda and A.ndim > 2 and unitriangular and left and not upper and out is None and n & (n - 1) == 0): return _solve(A, B, upper=upper, left=left, unitriangular=unitriangular, out=out)
    if A.shape[:-2].numel() * n > 1 << 16 and A.shape[-3] > 1:      # a part of the chunks at a time, to stay under the batch limit below
        m = max(1, (1 << 16) // (A.shape[:-3].numel() * n)); return torch.cat([solve_triangular(a, b, upper=False, unitriangular=True) for a, b in zip(A.split(m, -3), B.split(m, -3))], -3)
    X = torch.eye(n, dtype=A.dtype, device=A.device).expand(A.shape).clone(); s = 1
    blocks = lambda M: M.reshape(*M.shape[:-2], n // (2 * s), 2 * s, n // (2 * s), 2 * s).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)     # the 2s x 2s blocks on the diagonal
    while s < n: R = blocks(X); R[..., s:, :s] = -(R[..., s:, s:] @ blocks(A)[..., s:, :s] @ R[..., :s, :s]); s *= 2
    return X @ B
torch.linalg.solve_triangular = solve_triangular
_matmul = torch.Tensor.__matmul__
def matmul(a, b):
    """PyTorch 2.14.1+rocm7.2 gives wrong products, without an error, when a batched product has more than 65,536 matrices."""
    assert not a.is_cuda or a.ndim < 3 or b.ndim < 3 or max(a.shape[:-2].numel(), b.shape[:-2].numel()) <= 1 << 16, f"batched product of {tuple(a.shape)} and {tuple(b.shape)}"
    return _matmul(a, b)
torch.Tensor.__matmul__ = matmul
_sdpa = torch.nn.functional.scaled_dot_product_attention
def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **k):
    """The same attention, some rows of queries at a time: the scores of a 25,000-token prompt are 40 GB in one piece."""
    if not query.is_cuda or dropout_p: return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **k)
    if k.pop("enable_gqa", False) and query.shape[-3] != key.shape[-3]: key, value = (t.repeat_interleave(query.shape[-3] // key.shape[-3], -3) for t in (key, value))
    assert not k, k
    L, S = query.shape[-2], key.shape[-2]; rows = max(1, (1 << 28) // (query.shape[:-2].numel() * S)); kt = key.transpose(-2, -1) * (scale or query.shape[-1] ** -0.5); out = []
    for i in range(0, L, rows):
        a = query[..., i:i + rows, :] @ kt
        if is_causal: a.masked_fill_(torch.arange(S, device=a.device)[None, :] > torch.arange(i, min(i + rows, L), device=a.device)[:, None], float("-inf"))
        elif attn_mask is not None:
            m = attn_mask[..., i:i + rows, :] if attn_mask.shape[-2] == L else attn_mask
            a = a.masked_fill_(~m, float("-inf")) if m.dtype == torch.bool else a + m
        out.append(a.softmax(-1) @ value)
    return torch.cat(out, -2)
torch.nn.functional.scaled_dot_product_attention = sdpa
_numpy = torch.Tensor.numpy
torch.Tensor.numpy = lambda t, **k: _numpy(t.detach().cpu(), **k)
import dq, d1q  # noqa: E402  the family's own adapter

class OnGPU(dq.Decider):
    def __init__(self, *a, **k):
        global ready
        super().__init__(*a, **k)
        for n, v in list(vars(self).items()):
            if isinstance(v, torch.nn.Module) or torch.is_tensor(v): setattr(self, n, v.to(MAIN))
        b = getattr(self, "backend", None)
        if b is not None and hasattr(b, "device"): b.device = MAIN
        d1q.H128 = d1q.H128.to(MAIN); torch.set_default_device(MAIN); ready = True
        print("on", ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())), "torch", torch.__version__, flush=True)
dq.Decider = OnGPU
_signs = d1q.signs
d1q.signs = lambda name, d: _signs_cpu(name, d)
def _signs_cpu(name, d):
    with torch.device("cpu"): s = _signs(name, d)
    return s.to(MAIN)

def flush(self):
    dev = STATS if self.d > WIDE else MAIN
    self.H = torch.zeros(self.d, self.d, device=dev, dtype=torch.float64) if self.H is None else self.H.to(dev, torch.float64)
    if self.buf: r = torch.cat(self.buf).to(dev); self.H += r.T @ r; self.n += r.shape[0]; self.buf, self.nbuf = [], 0
d1q.Group.flush = flush
_gptq = dq.gptq
def gptq(W, H, *a, **k):
    with torch.device(SOLVE): return _gptq(W.to(SOLVE), H.to(SOLVE), *a, **k)
dq.gptq = gptq
if os.environ.get("GPU_PROFILE"):          # the answers of the first N requests of a file, timed and profiled; nothing is written
    import json, time
    d = dq.Decider(4); R = [json.loads(l)["request"] for l in open(sys.argv[1])][:int(os.environ["GPU_PROFILE"])]
    with torch.inference_mode():
        for r in R: t = time.time(); u = d.probabilities(r)[2]; print(u["input_tokens"], "tokens", round(time.time() - t, 2), "s", flush=True)
        with torch.profiler.profile() as pr: d.probabilities(R[-1])
    print(pr.key_averages().table(sort_by="self_cpu_time_total", row_limit=14, max_name_column_width=40)); sys.exit()
runpy.run_path(script, run_name="__main__")
print("peak GPU memory", [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())], "GB")
