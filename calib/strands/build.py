"""Calibrated weights for one [weights, activations] pair (bits, or ../formats.py's fp8, mxfp4 ... with e4m3), every trunk GEMM.

  build.py THREADS WBITS ABITS [NAME_REGEX]

../decider4b/build.py's recipe on the merged model: the activation step factor by error search on calibration rows,
then GPTQ against H + the input's own quantization noise. Every code comes out of the GPTQ loop, none is rounded.
Results in $DQ_WORK/builds/cache/ (cache-<name>/ with DQ_EQ=<name>.pt), each marked with the calibration pass it was
solved from; one of another pass is solved again."""
import sys, os, re, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, formats
threads, wbits, abits = int(sys.argv[1]), formats.arg(sys.argv[2]), formats.arg(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
meta = dq.stats_meta(); cal = dq.calibration_id(meta); assert meta["source"] == f"{dq.REPO}@{dq.REV}", "statistics of another release"
dec = dq.Decider(threads); q, groups = dq.wrap(dec); os.makedirs(dq.cache_dir(), exist_ok=True); t0 = time.time(); n = 0
eq = torch.load(dq.EQ)["d"] if dq.EQ else None
def solved(path): return os.path.exists(path) and torch.load(path).get("calibration") == cal
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not solved(dq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    st = torch.load(dq.stats_path(gname))
    if eq: st = dq.eq_stats(st, gname, eq)       # the statistics of the equalised input, exactly
    Hn, alpha, relerr = formats.prepare(st, g.s, abits, dq.best_alpha)
    for ql in todo:
        c = formats.solve(ql.lin.weight.detach(), g.s, Hn, wbits, dq.gptq); e0, e1 = c["err_start"], c["err_gptq"]
        path = dq.cache_path(ql.name, wbits, abits)
        torch.save({**c, "alpha": alpha, "act_relerr": relerr, "hessian_rows": st["n"], "calibration": cal}, path + ".tmp")
        os.replace(path + ".tmp", path); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha or 0:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
