"""Calibrated weights for one [weights, activations] pair (bits, or ../formats.py's fp8, mxfp4 ... with e4m3), every trunk GEMM.

  build.py THREADS WBITS ABITS [NAME_REGEX] [--drop]        --drop: remove a GEMM input's statistics once it is solved

Per GEMM input: the activation step factor alpha (MSE search on calibration rows) and its measured relative noise N.
Per linear: GPTQ against H + N (decider4b's solver, for matrices this wide). Nothing is rounded: every code comes out
of the GPTQ loop. Results cached in $DQ_WORK/builds/cache/; a linear already there is not solved again."""
import sys, os, re, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q, formats
drop = "--drop" in sys.argv; a = [x for x in sys.argv[1:] if x != "--drop"]
threads, wbits, abits = int(a[0]), formats.arg(a[1]), formats.arg(a[2]); pat = re.compile(a[3]) if len(a) > 3 else None
torch.set_num_threads(threads); w = dq.Weights(); t0 = time.time(); n = 0
os.makedirs(os.path.join(dq.WORK, "builds", "cache"), exist_ok=True)
meta = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert meta["complete"], "calibration pass not finished"
for gname, gm in meta["groups"].items():
    layer, inp = gname[1:].split(".", 1); s = d1q.signs(gname, gm["d"])
    todo = [m for m, g in dq.GROUP_OF.items() if g == inp and (not pat or pat.search(f"L{layer}.{m}")) and not os.path.exists(dq.cache_path(f"L{layer}.{m}", wbits, abits))]
    path = os.path.join(dq.WORK, "stats", f"{gname}.pt")
    if todo:
        st = torch.load(path, mmap=True)
        # the input's own quantization noise, independent, variance N per coordinate, as ../decider4b/build.py has it
        Hn, alpha, relerr = formats.prepare(st, s, abits, dq.best_alpha)
        if dq.DEVICE: assert not formats.is_float(wbits); Hn, s = Hn.to(dq.DEVICE), s.to(dq.DEVICE)
        for m in todo:
            name = f"L{layer}.{m}"; c = formats.solve(w(f"model.layers.{layer}.{m}.weight").to(Hn.device), s, Hn, wbits, dq.gptq); e0, e1 = c["err_start"], c["err_gptq"]; out = dq.cache_path(name, wbits, abits)
            c = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in c.items()}
            torch.save({**c, "alpha": alpha, "act_relerr": relerr, "hessian_rows": st["n"]}, out + ".tmp"); os.replace(out + ".tmp", out); n += 1
            print(f"w{wbits}a{abits} {name} alpha {alpha or 0:.4f} act_relerr {relerr:.5f} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
    if drop and not pat and os.path.exists(path): os.remove(path)
print("done", n, f"{time.time() - t0:.0f}s")
