"""Choose the channel equalisation of every GEMM input (dq.equalize) from the calibration statistics.

  eq.py THREADS ABITS [OUT]      ->  $DQ_WORK/builds/eq.pt   {"d": {group: scale vector}, "report": {...}}

Per input, candidates d_j = (w_j / e_j)^(p/2), p in 0 (no change), 0.25, 0.5, 0.75, 1: e_j the channel's mean
square on calibration rows, w_j the squared norm of the weight columns that read it (each reading linear weighted
to unit output power). Each candidate is scored by quantizing equalised calibration rows with the best step factor
and measuring the error that reaches the linears' outputs; the best score wins. d is clamped to 1/32 .. 32 around
its geometric mean, which is set to 1. Needs DQ_EQ unset (it reads the release's own weights).

  EQ_BASE=<eq.pt> EQ_PER_HEAD=1 eq.py THREADS ABITS OUT
      keeps EQ_BASE's factors and chooses again only the gated delta nets' outputs, with one factor per channel
      (a gated norm weight per value head, [Hv, Dv]: ABI capability GLINT_OP_GDN_HEAD_NORM)."""
import sys, os, math, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, d1q
assert not dq.EQ; threads, abits = int(sys.argv[1]), int(sys.argv[2]); out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(dq.WORK, "builds", "eq.pt")
dec = dq.Decider(threads); q, groups = dq.wrap(dec); eq, report = {}, {}
per_head = os.environ.get("EQ_PER_HEAD") == "1"; base = torch.load(os.environ["EQ_BASE"]) if os.environ.get("EQ_BASE") else None
shared = lambda v, kind: dq.eq_shared(kind, v, per_head)
order = sorted(groups, key=lambda g: g.endswith("_in"))      # outputs and middles first: their factors scale rows of matrices the inputs read
centre = {4: 0.335, 8: 0.031}[abits]
with torch.no_grad():
    for gname in order:
        g = groups[gname]; kind = gname.split(".")[1]; one = torch.ones(g.d)
        if base is not None and kind != "gdn_out": eq[gname] = base["d"][gname]; report[gname] = base["report"][gname]; continue
        st = torch.load(os.path.join(dq.WORK, "stats", f"{gname}.pt")); x = d1q.rotate(st["samples"].float()[::4], one) * g.s      # rows in the model's own basis
        Ws = [ql.lin.weight.detach().float() for ql in q.values() if ql.group is g]
        if kind == "gdn_in":       # the float gate matrix reads the same input
            la = dec.model.layers[int(gname.split(".")[0][1:])].linear_attn; Ws.append(torch.cat([la.in_proj_a.weight, la.in_proj_b.weight]).float())
        Ws = [W / (x @ W.T).pow(2).mean().sqrt() for W in Ws]
        e = shared((x ** 2).mean(0), kind).clamp_min(1e-20); w = shared(sum((W ** 2).sum(0) for W in Ws), kind).clamp_min(1e-20); best = None; base0 = None
        for p in (0.0, 0.25, 0.5, 0.75, 1.0):
            d = (w / e).pow(p / 2); d = d / d.log().mean().exp(); d = d.clamp(1 / 32, 32); df = dq.eq_expand(kind, d); xs = d1q.rotate(x * df * g.s, one)
            for f in (0.8, 1.0, 1.2, 1.5, 1.7, 2.0, 2.4, 3.0, 3.6, 4.3):
                c, step = d1q.quant_rows(xs, centre * f, abits); err = d1q.rotate(c * step - xs, one) * g.s / df
                n = sum((err @ W.T).pow(2).mean().item() for W in Ws) / len(Ws)
                if p == 0.0 and (base0 is None or n < base0): base0 = n
                if best is None or n < best[0]: best = (n, p, d)
        n, p, d = best; eq[gname] = d; report[gname] = {"p": p, "snr_db_before": -10 * math.log10(base0), "snr_db_after": -10 * math.log10(n), "d_min": d.min().item(), "d_max": d.max().item()}
        layer = dec.model.layers[int(gname.split(".")[0][1:])]
        if kind == "ffn_mid": layer.mlp.up_proj.lin.weight.mul_(d[:, None])
        if kind == "attn_out": layer.self_attn.v_proj.lin.weight.mul_(d[:, None])
        print(f"{gname:13s} p {p:.2f}  {report[gname]['snr_db_before']:5.1f} -> {report[gname]['snr_db_after']:5.1f} dB   d {d.min().item():.3f} .. {d.max().item():.3f}", flush=True)
torch.save({"d": eq, "report": report, "abits": abits}, out_path + ".tmp"); os.replace(out_path + ".tmp", out_path)
kinds = sorted({g.split(".")[1] for g in report})
for k in kinds:
    v = [r for g, r in report.items() if g.split(".")[1] == k]
    print(f"{k:9s} mean {sum(r['snr_db_before'] for r in v) / len(v):5.1f} -> {sum(r['snr_db_after'] for r in v) / len(v):5.1f} dB   worst {min(r['snr_db_before'] for r in v):5.1f} -> {min(r['snr_db_after'] for r in v):5.1f}")
print("done")
