"""Calibrated integer weights for one (weight bits, activation bits) pair, every trunk GEMM.

  build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input: the activation step factor alpha (MSE search on calibration rows) and its measured relative
noise. Per linear: Wiener target for that input noise, W_t = W H (H + N)^-1, then GPTQ against H + N.
Nothing is rounded: every code comes out of the GPTQ loop. Results cached in $DQ_WORK/builds/cache/."""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
threads, wbits, abits = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
os.makedirs(os.path.join(dq.WORK, "builds", "cache"), exist_ok=True); t0 = time.time(); n = 0
meta = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert meta["requests_done"] >= 480, "calibration pass not finished"
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not os.path.exists(dq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    st = torch.load(os.path.join(dq.WORK, "stats", f"{gname}.pt")); H = st["H"].double()
    alpha, relerr = d1q.best_alpha(st["samples"], abits)
    N = relerr * torch.diag(H).mean()
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * N
    shrink = torch.linalg.solve(Hn, H).T           # H (H+N)^-1  (both symmetric)
    for ql in todo:
        W = d1q.rotate_weight(ql.lin.weight.detach(), g.s).double() @ shrink
        codes, scale, e0, e1 = d1q.gptq(W, Hn, wbits, 0.01)
        tmp = dq.cache_path(ql.name, wbits, abits) + ".tmp"
        torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_start": e0, "err_gptq": e1, "hessian_rows": st["n"]}, tmp)
        os.replace(tmp, dq.cache_path(ql.name, wbits, abits)); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
