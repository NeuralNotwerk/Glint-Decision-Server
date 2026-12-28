"""Calibrated weights for one [weights, activations] pair, every language-model GEMM: bits, or a float format with e4m3
activations (formats.py: fp8, mxfp8, mxfp4, nvfp4 ...).

  build.py THREADS WBITS ABITS [NAME_REGEX]

Per GEMM input: the activation step factor alpha (MSE search on calibration rows) and its measured relative
noise. Per linear: GPTQ against H + N, for integers of the Wiener target for that input noise, W_t = W H (H + N)^-1
(a float code's noise is in proportion to its value, about 2.5%, and takes no target of its own).
Nothing is rounded: every code comes out of the GPTQ loop. Results cached in /work/builds/cache/."""
import sys, os, re, json, time, torch; import d1q, formats
threads, wbits, abits = int(sys.argv[1]), formats.arg(sys.argv[2]), formats.arg(sys.argv[3]); pat = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
m = d1q.load(threads); q, groups = d1q.wrap(m)
os.makedirs(f"{d1q.WORK}/builds/cache", exist_ok=True); t0 = time.time(); log = {}
by_group = {}
for name, ql in q.items(): by_group.setdefault(ql.group.name, []).append(ql)
for gname, qls in by_group.items():
    todo = [ql for ql in qls if (not pat or pat.search(ql.name)) and not os.path.exists(f"{d1q.WORK}/builds/cache/{ql.name}.w{wbits}a{abits}.pt")]
    if not todo: continue
    st = torch.load(f"{d1q.WORK}/stats/{gname}.pt"); Hn, alpha, relerr = formats.prepare(st, qls[0].group.s, abits, d1q.best_alpha)
    shrink = None if formats.is_float(wbits) else torch.linalg.solve(Hn, st["H"].double()).T           # H (H+N)^-1  (both symmetric)
    for ql in todo:
        c = formats.solve(ql.lin.weight.detach(), ql.group.s, Hn, wbits, lambda W, H, *a: d1q.gptq(W.double() @ shrink.to(W.device), H, *a)); e0, e1 = c["err_start"], c["err_gptq"]
        torch.save({**c, "alpha": alpha, "act_relerr": relerr, "hessian_rows": st["n"]}, f"{d1q.WORK}/builds/cache/{ql.name}.w{wbits}a{abits}.pt")
        log[ql.name] = [e0, e1]
        print(f"w{wbits}a{abits} {ql.name} alpha {alpha or 0:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", len(log), f"{time.time() - t0:.0f}s")
