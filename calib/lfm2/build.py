"""Calibrated integer weights for one (weight bits, activation bits) pair.   build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input: the activation step factor alpha (mean squared error search on calibration rows) and its measured
relative noise N. Per linear: GPTQ against H + N. Nothing is rounded: every code comes out of the GPTQ loop.
Results in $LQ_WORK/builds/cache/; what is there already is kept."""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
threads, wbits, abits = (int(a) for a in sys.argv[1:4]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
dec = lq.Decider(threads); q, groups = lq.wrap(dec); os.makedirs(os.path.join(lq.WORK, "builds", "cache"), exist_ok=True); t0 = time.time(); n = 0
have = json.load(open(os.path.join(lq.WORK, "stats", "meta.json")))["groups"]
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not os.path.exists(lq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    assert gname in have, f"{gname}: no calibration statistics"
    st = torch.load(os.path.join(lq.WORK, "stats", f"{gname}.pt")); H = st["H"].double(); alpha, relerr = lq.best_alpha(st["samples"], abits)
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * relerr * torch.diag(H).mean()      # the input's own quantization noise
    for ql in todo:
        codes, scale, e0, e1 = lq.gptq(d1q.rotate_weight(ql.lin.weight.detach(), g.s), Hn, wbits, 0.01)
        dst = lq.cache_path(ql.name, wbits, abits)
        torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_start": e0, "err_gptq": e1, "hessian_rows": st["n"]}, dst + ".tmp")
        os.replace(dst + ".tmp", dst); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} rows {st['n']} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
