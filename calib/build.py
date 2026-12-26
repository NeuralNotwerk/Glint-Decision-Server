"""Calibrated integer weights for one (weight bits, activation bits) pair, every language-model GEMM.

  build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input: the activation step factor alpha (MSE search on calibration rows) and its measured relative
noise. Per linear: Wiener target for that input noise, W_t = W H (H + N)^-1, then GPTQ against H + N.
Nothing is rounded: every code comes out of the GPTQ loop. Results cached in /work/builds/cache/."""
import sys, os, re, json, time, torch; sys.path.insert(0, "/work/scripts"); import d1q
threads, wbits, abits = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
m = d1q.load(threads); q, groups = d1q.wrap(m)
os.makedirs("/work/builds/cache", exist_ok=True); t0 = time.time(); log = {}
by_group = {}
for name, ql in q.items(): by_group.setdefault(ql.group.name, []).append(ql)
for gname, qls in by_group.items():
    todo = [ql for ql in qls if (not pat or pat.search(ql.name)) and not os.path.exists(f"/work/builds/cache/{ql.name}.w{wbits}a{abits}.pt")]
    if not todo: continue
    st = torch.load(f"/work/stats/{gname}.pt"); H = st["H"].double()
    alpha, relerr = d1q.best_alpha(st["samples"], abits)
    N = relerr * torch.diag(H).mean()
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * N
    shrink = torch.linalg.solve(Hn, H).T           # H (H+N)^-1  (both symmetric)
    for ql in todo:
        W = d1q.rotate_weight(ql.lin.weight.detach(), ql.group.s).double() @ shrink
        codes, scale, e0, e1 = d1q.gptq(W, Hn, wbits, 0.01)
        torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_start": e0, "err_gptq": e1,
                    "hessian_rows": st["n"]}, f"/work/builds/cache/{ql.name}.w{wbits}a{abits}.pt")
        log[ql.name] = [e0, e1]
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", len(log), f"{time.time() - t0:.0f}s")
