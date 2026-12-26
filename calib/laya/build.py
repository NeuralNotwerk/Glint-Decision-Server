"""Calibrated integer weights for one (weight bits, activation bits) pair.   build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input the activation step factor (MSE search on calibration rows) and its relative noise N; per matrix GPTQ
against H + N. Every code comes out of the GPTQ loop, none is rounded. Results in $LQ_WORK/builds/cache/."""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, d1q
wbits, abits = int(sys.argv[2]), int(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
m = lq.Laya(int(sys.argv[1])); q, groups = lq.wrap(m); meta = json.load(open(os.path.join(lq.WORK, "stats", "meta.json")))
assert meta["complete"] and meta["source"] == f"{lq.REPO}@{lq.REV}", "the calibration pass is unfinished or another model's"
stats = torch.load(os.path.join(lq.WORK, "stats", "stats.pt")); os.makedirs(os.path.join(lq.WORK, "builds", "cache"), exist_ok=True); t0 = time.time()
for name, ql in q.items():
    path = lq.cache_path(name, wbits, abits)
    if pat and not pat.search(name): continue
    if os.path.exists(path) and torch.load(path)["pass"] == meta["pass"]: continue
    st = stats[ql.group.name]; H = st["H"].double(); alpha, relerr = lq.best_alpha(st["samples"], abits)
    codes, scale, e0, e1 = d1q.gptq(ql.rotated(), H + torch.eye(len(H), dtype=torch.float64) * relerr * torch.diag(H).mean(), wbits, 0.01)
    torch.save({"codes": codes, "scale": scale, "alpha": alpha, "act_relerr": relerr, "err_gptq": e1, "hessian_rows": st["n"], "pass": meta["pass"]}, path + ".tmp"); os.replace(path + ".tmp", path)
    print(f"w{wbits}a{abits} {name} alpha {alpha:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", f"{time.time() - t0:.0f}s")
