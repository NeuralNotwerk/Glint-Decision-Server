"""Calibrated weights for one [weights, activations] pair, every trunk GEMM: numbers of bits, or a float format with e4m3
activations (../formats.py: fp8, mxfp8, mxfp4, nvfp4 ...).

  build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input: the activation step factor alpha (MSE search on calibration rows) and its measured relative
noise N. Per linear: GPTQ against H + N (dq.gptq).
Nothing is rounded: every code comes out of the GPTQ loop. Results cached in $DQ_WORK/builds/cache/
(cache-<name>/ with DQ_EQ=<name>.pt set: the model equalised by eq.py, see dq.equalize)."""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, formats
threads, wbits, abits = int(sys.argv[1]), formats.arg(sys.argv[2]), formats.arg(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
dec = dq.Decider(threads); q, groups = dq.wrap(dec)
os.makedirs(dq.cache_dir(), exist_ok=True); t0 = time.time(); n = 0
meta = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert meta.get("complete", meta["requests_done"] >= 480), "calibration pass not finished"
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not os.path.exists(dq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    st = torch.load(dq.stats_path(gname))
    if dq.EQ: st = dq.eq_stats(st, gname, torch.load(dq.EQ)["d"])       # the statistics of the equalised input, exactly
    # The input's own quantization noise, as d1q models it: independent, variance N per coordinate (a float
    # code's: in proportion to the coordinate's power). GPTQ runs against H + N. (d1's recipe also moves the target to W H (H + N)^-1 first; at 8-bit activations N is about
    # 1e-4 of the mean diagonal and that correction is a full rows x cols^2 product per matrix, so it is applied
    # only when WIENER=1. gptq_check.py measures what it is worth on this model.)
    Hn, alpha, relerr = formats.prepare(st, g.s, abits, dq.best_alpha)
    shrink = torch.linalg.solve(Hn, st["H"].double()).T.float() if os.environ.get("WIENER") == "1" and not formats.is_float(wbits) else None           # H (H+N)^-1  (both symmetric)
    for ql in todo:
        c = formats.solve(ql.lin.weight.detach(), g.s, Hn, wbits, lambda W, *a: dq.gptq(W if shrink is None else W @ shrink.to(W.device), *a)); e0, e1 = c["err_start"], c["err_gptq"]
        tmp = dq.cache_path(ql.name, wbits, abits) + ".tmp"
        torch.save({**c, "alpha": alpha, "act_relerr": relerr, "hessian_rows": st["n"], "wiener": shrink is not None}, tmp)
        os.replace(tmp, dq.cache_path(ql.name, wbits, abits)); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha or 0:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
