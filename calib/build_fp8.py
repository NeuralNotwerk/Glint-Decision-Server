"""Calibrated E4M3 weights for every language-model GEMM (float activations).

  build_fp8.py THREADS [NAME_REGEX]

Per linear: GPTQ of the release's weight against the calibration Hessian of its input (the statistics
calibrate.py wrote, turned back from the rotated basis), onto scale[row] * E4M3. Nothing is rounded: every
byte comes out of the GPTQ loop. Results cached in /work/builds/cache/<linear>.e4m3.pt."""
import sys, os, re, time, torch; sys.path.insert(0, "/work/scripts"); import d1q, fp8
threads = int(sys.argv[1]); pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
m = d1q.load(threads); q, groups = d1q.wrap(m); t0 = time.time(); n = 0
by_group = {}
for name, ql in q.items(): by_group.setdefault(ql.group.name, []).append(ql)
for gname, qls in by_group.items():
    todo = [ql for ql in qls if (not pat or pat.search(ql.name)) and not os.path.exists(f"/work/builds/cache/{ql.name}.e4m3.pt")]
    if not todo: continue
    st = torch.load(f"/work/stats/{gname}.pt"); H = fp8.unrotate_hessian(st["H"].double(), qls[0].group.s)
    for ql in todo:
        codes, scale, e0, e1 = fp8.gptq(ql.lin.weight.detach(), H, 0.01)
        torch.save({"codes": codes, "scale": scale, "err_start": e0, "err_gptq": e1, "hessian_rows": st["n"]}, f"/work/builds/cache/{ql.name}.e4m3.tmp")
        os.replace(f"/work/builds/cache/{ql.name}.e4m3.tmp", f"/work/builds/cache/{ql.name}.e4m3.pt"); n += 1
        print(f"e4m3 {ql.name} out_err start {e0:.3e} gptq {e1:.3e} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
