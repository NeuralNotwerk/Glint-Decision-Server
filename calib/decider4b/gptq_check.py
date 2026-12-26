"""Two checks of the solver used for this model (dq.gptq).

  gptq_check.py synthetic              dq.gptq against d1q.gptq (float64 throughout) on a random correlated problem
  gptq_check.py wiener LAYER LINEAR    on the calibration statistics, e.g. `wiener 0 linear_attn.in_proj_z`: what moving
                                       the target to W H (H + N)^-1 before GPTQ (d1's recipe) is worth at 8-bit
                                       activations, as the expected output error with the input's quantization noise:
                                       E |W x - Q (x + n)|^2 = tr((W - Q) H (W - Q)^T) + N |Q|^2, relative to tr(W H W^T)"""
import sys, os, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
torch.manual_seed(0)
if sys.argv[1] == "synthetic":
    rows, n = 384, 768
    X = torch.randn(4000, n) @ (torch.randn(n, n) * (torch.rand(n) ** 3)[None, :]) + 0.05 * torch.randn(4000, n); H = (X.T @ X).double()
    W = torch.randn(rows, n) * torch.rand(rows, 1)
    for bits in (8, 4):
        t = time.time(); c0, s0, a0, b0 = d1q.gptq(W, H, bits, 0.01); t0 = time.time() - t
        t = time.time(); c1, s1, a1, b1 = dq.gptq(W, H, bits, 0.01, sample=rows); t1 = time.time() - t
        diff = (c0 != c1).float().mean().item()
        print(f"w{bits}: codes differing {diff:.2e} (largest by {(c0.int() - c1.int()).abs().max().item()}), scales equal {torch.equal(s0, s1)}, "
              f"error rounded {a0:.4e} / {a1:.4e}, solved {b0:.4e} / {b1:.4e}, seconds {t0:.1f} / {t1:.1f}")
        assert diff < 2e-3 and torch.equal(s0, s1) and abs(b0 - b1) < 1e-3 * b0 and b1 < a1
    print("PASS")
else:
    from safetensors import safe_open
    layer, lin = int(sys.argv[2]), sys.argv[3]; gname = f"L{layer}.{dq.GROUP_OF[lin]}"; key = f"layers.{layer}.{lin}.weight"
    index = json.load(open(os.path.join(dq.BUNDLE, "backbone", "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(dq.BUNDLE, "backbone", index[key]), "pt") as f: W = f.get_tensor(key).float()
    st = torch.load(os.path.join(dq.WORK, "stats", f"{gname}.pt")); H = st["H"].double(); g = d1q.Group(gname, W.shape[1])
    alpha, relerr = d1q.best_alpha(st["samples"], 8); N = relerr * torch.diag(H).mean().item()
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * N
    Wr = d1q.rotate_weight(W, g.s).double(); base = ((Wr @ H) * Wr).sum().item()
    def expected(codes, scale):
        Q = codes.double() * scale.double()[:, None]; D = Wr - Q
        return (((D @ H) * D).sum().item() + N * (Q ** 2).sum().item()) / base
    c, s, _, _ = dq.gptq(Wr, Hn, 8, 0.01); plain = expected(c, s)
    c, s, _, _ = dq.gptq(Wr @ torch.linalg.solve(Hn, H).T, Hn, 8, 0.01); wiener = expected(c, s)
    print(f"{gname} {lin} {tuple(W.shape)}: activation noise {relerr:.3e} of the input; the float weight with that noise {N * (Wr ** 2).sum().item() / base:.3e}; "
          f"GPTQ {plain:.4e}; target moved first, then GPTQ {wiener:.4e}")
