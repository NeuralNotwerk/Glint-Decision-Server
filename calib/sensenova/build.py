"""Solve every trunk GEMM with GPTQ against measured activation statistics.

  build.py THREADS WBITS ABITS [NAME_REGEX]        bits, or a float format of ../formats.py (fp8, mxfp4 ...) with e4m3
DQ_DEVICE=cuda (dq.py) solves integers there, in float64 as on the CPU.
No weight is rounded: every code comes out of the GPTQ loop.
"""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, formats
threads, wbits, abits = int(sys.argv[1]), formats.arg(sys.argv[2]), formats.arg(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
assert not dq.DEVICE or not formats.is_float(wbits), "the float formats' solver has not been run on a device"
dec = dq.SenseNova(threads); q, groups = dq.wrap(dec)
os.makedirs(os.path.dirname(dq.cache_path("x", 8, 8)), exist_ok=True); t0 = time.time(); n = 0
stats_dir = os.path.join(dq.WORK, "stats")
meta = json.load(open(os.path.join(stats_dir, "meta.json"))); assert meta.get("complete"), "calibration pass not finished"
base = os.path.join(stats_dir, meta["generation"]) if meta.get("generation") else stats_dir
cal = dq.calibration_id(meta)
def solved(path):
    """A cached solve counts only if it came from this calibration pass."""
    return os.path.exists(path) and torch.load(path).get("calibration") == cal
for gname, g in groups.items():
    todo = [ql for ql in q.values() if ql.group is g and (not pat or pat.search(ql.name)) and not solved(dq.cache_path(ql.name, wbits, abits))]
    if not todo: continue
    st = torch.load(os.path.join(base, f"{gname}.pt"))
    Hn, alpha, relerr = formats.prepare(st, g.s, abits, dq.best_alpha)
    if dq.DEVICE: Hn = Hn.to(dq.DEVICE)
    for ql in todo:
        c = formats.solve(ql.lin.weight.detach().float().to(Hn.device), g.s.to(Hn.device), Hn, wbits, dq.gptq); e0, e1 = c["err_start"], c["err_gptq"]
        tmp = dq.cache_path(ql.name, wbits, abits) + ".tmp"
        c = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in c.items()}
        torch.save({**c, "alpha": alpha, "act_relerr": relerr, "hessian_rows": st["n"], "calibration": cal}, tmp)
        os.replace(tmp, dq.cache_path(ql.name, wbits, abits)); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha or 0:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
