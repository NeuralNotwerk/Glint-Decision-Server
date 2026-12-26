"""Where an integer configuration's error comes from: the same calibrated file with part of it left in float.

  ablate.py THREADS REQUESTS.jsonl CONFIGS.json NAME TAG ACT_FLOAT [WEIGHT_FLOAT]
      ->  $DQ_WORK/out/<requests stem>.<NAME>.<TAG>.jsonl
ACT_FLOAT, WEIGHT_FLOAT: regular expressions on GEMM input names (L7.ffn_mid ...); "-" = none. A matching input
keeps float activations (its integer weights still apply), or keeps the release's float weights (its activations
are still quantized). A measurement only: nothing here writes a model file."""
import sys, os, json, re, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src, name, tag, act = int(sys.argv[1]), sys.argv[2], sys.argv[4], sys.argv[5], sys.argv[6]
wf = sys.argv[7] if len(sys.argv) > 7 else "-"; cfg = json.load(open(sys.argv[3]))[name]
hit = lambda pat, g: pat != "-" and re.search(pat, g) is not None
dec = dq.Decider(threads); q, groups = dq.wrap(dec); n_act = n_w = 0
for gname, g in groups.items():
    w, a = dq.choose(cfg, gname); g.mode, g._last = "quant", None
    g.bits = None if hit(act, gname) else a; n_act += g.bits is None
    for ql in [x for x in q.values() if x.group is g]:
        c = torch.load(dq.cache_path(ql.name, w, a)); g.alpha = c["alpha"]
        if hit(wf, gname): n_w += 1; continue          # QLinear without qweight: the float weight, rotated
        ql.qweight = c["codes"].float() * c["scale"][:, None]; ql.lin = None
print(f"{tag}: {n_act} of {len(groups)} inputs with float activations, {n_w} of {len(q)} linears with float weights", flush=True)
stem = os.path.basename(src).rsplit(".", 1)[0]
dq.answer_all(dec, dq.read_rows(src), os.path.join(dq.WORK, "out", f"{stem}.{name}.{tag}.jsonl"), log=tag)
print("done", tag)
