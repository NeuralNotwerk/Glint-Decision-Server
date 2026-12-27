"""Calibrated integer weights for one (weight bits, activation bits) pair, every trunk GEMM.

  build.py THREADS WBITS ABITS [NAME_REGEX]

../decider4b/build.py's recipe on the merged model: the activation step factor by error search on calibration rows,
then GPTQ against H + the input's own quantization noise. Every code comes out of the GPTQ loop, none is rounded.
Results in $DQ_WORK/builds/cache/ (cache-<name>/ with DQ_EQ=<name>.pt), each marked with the calibration pass it was
solved from; one of another pass is solved again."""
import sys, os, re, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
threads, wbits, abits = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
meta = dq.stats_meta(); cal = dq.calibration_id(meta); assert meta["source"] == f"{dq.REPO}@{dq.REV}", "statistics of another release"
dec = dq.Decider(threads); q, groups = dq.wrap(dec); os.makedirs(dq.cache_dir(), exist_ok=True); t0 = time.time(); n = 0
eq = torch.load(dq.EQ)["d"] if dq.EQ else None
def solved(path): return os.path.exists(path) and torch.load(path).get("calibration") == cal
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not solved(dq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    st = torch.load(dq.stats_path(gname))
    if eq: st = dq.eq_stats(st, gname, eq)       # the statistics of the equalised input, exactly
    H = st["H"].double(); alpha, relerr = dq.best_alpha(st["samples"], abits)
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * relerr * torch.diag(H).mean()
    for ql in todo:
        codes, scale, e0, e1 = dq.gptq(d1q.rotate_weight(ql.lin.weight.detach(), g.s), Hn, wbits, 0.01)
        path = dq.cache_path(ql.name, wbits, abits)
        torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_start": e0, "err_gptq": e1, "hessian_rows": st["n"], "calibration": cal}, path + ".tmp")
        os.replace(path + ".tmp", path); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
