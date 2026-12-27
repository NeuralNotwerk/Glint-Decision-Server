"""Solve every trunk GEMM with GPTQ against measured activation statistics.

  build.py THREADS WBITS ABITS [NAME_REGEX]
No weight is rounded: every code comes out of the GPTQ loop.
"""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
threads, wbits, abits = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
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
    H = st["H"].double()
    alpha, relerr = dq.best_alpha(st["samples"], abits)
    Hn = H + torch.eye(H.shape[0], dtype=torch.float64) * relerr * torch.diag(H).mean()
    for ql in todo:
        W = d1q.rotate_weight(ql.lin.weight.detach().float(), g.s)
        codes, scale, e0, e1 = dq.gptq(W, Hn, wbits, 0.01)
        tmp = dq.cache_path(ql.name, wbits, abits) + ".tmp"
        torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_start": e0, "err_gptq": e1, "hessian_rows": st["n"], "calibration": cal}, tmp)
        os.replace(tmp, dq.cache_path(ql.name, wbits, abits)); n += 1
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
