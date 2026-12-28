"""Which matrices of a model can go to 4 bits: the damage of each, then the curve of answers against the share of 4-bit work.

  widths.py FAMILY SETTINGS.json int4|mxfp4|nvfp4 REQUESTS.jsonl [SHORT [alone]]        SETTINGS: every_format.py's

Measurement only, no model file. Every matrix must be solved in both widths already (build.py), so nothing here is rounded.
1. Each GEMM input alone at 4 bits, everything else in float32, on the SHORT (12) shortest requests. Its damage is the mean
   squared move of the answers' log-odds. Float32 around it, because two 8-bit runs already differ by their own noise.
2. From everything at 8 bits, inputs go to 4 bits in order of damage per multiply, attention last, and each point answers
   all of REQUESTS: the curve a plain `int4`, `mxfp4` or `nvfp4` build is chosen from.
REQUESTS must be from the calibration side: a set chosen on the evaluation set would flatter the build judged on it.
Result, kept after every measurement so that a stopped run goes on: WORK/widths.<FORMAT>.json."""
import json, math, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); family, fmt = sys.argv[1], sys.argv[3]; cfg = json.load(open(sys.argv[2]))
if "WIDTHS_CHILD" not in os.environ:
    n = str(cfg.get("threads", 8))
    env = {**os.environ, **{f"{k}_NUM_THREADS": n for k in ("OMP", "MKL")}, "DQ_THREADS": n, "D1_THREADS": n, "GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "passive",
           "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore", **cfg["env"], "WIDTHS_CHILD": "1"}
    os.execve(cfg["python"], [cfg["python"], os.path.abspath(__file__), *sys.argv[1:]], env)
import torch
sys.path[:0] = [os.path.join(HERE, family), HERE] if family != "d1" else [HERE]
import formats
WIDE, NARROW = {"int4": ((8, 8), (4, 4)), "mxfp4": (("fp8", "e4m3"), ("mxfp4", "e4m3")), "nvfp4": (("fp8", "e4m3"), ("nvfp4", "nvfp4"))}[fmt]
work, threads = cfg["work"], int(cfg.get("threads", 8)); short = int(sys.argv[5]) if len(sys.argv) > 5 else 12
if family == "d1":
    import d1q as M
    model = M.load(threads); cache = lambda name, w, a: f"{M.WORK}/builds/cache/{name}.w{w}a{a}.pt"
elif family in ("laya", "lfm2"):
    import lq as M
    model = (M.Laya if family == "laya" else M.Decider)(threads); cache = M.cache_path
else:
    import dq as M
    model = (M.SenseNova if family == "sensenova" else M.Decider)(threads); cache = M.cache_path
q, groups = M.wrap(model); by = {}
for ql in q.values(): by.setdefault(ql.group.name, []).append(ql); ql.kept = [ql.lin]        # in a list: not a submodule twice
work_of = {g: sum(ql.kept[0].weight.numel() for ql in ls) for g, ls in by.items()}; total = sum(work_of.values())

def put(g, pair):
    """One GEMM input in a pair of formats, or (None) back in float32."""
    for ql in by[g]:
        if pair is None:
            ql.qweight, ql.lin = None, ql.kept[0]; gr = ql.group; gr.mode, gr.bits, gr.plain, gr._last = "off", None, False, None
        else: formats.install(ql, *pair, torch.load(cache(ql.name, *pair)))

def answers(rows):
    """{(request, question, option): probability} and {(request, question): decision}"""
    out = os.path.join(work, "out", f"widths.{fmt}.{os.getpid()}.jsonl")
    for p in (out, out + ".refused"):
        if os.path.exists(p): os.remove(p)
    M.answer_all(model, rows, out); P, D = {}, {}
    for l in open(out):
        r = json.loads(l)
        for k, a in r["answers"].items():
            if a["type"] == "noul": P[r["id"], k, ""] = a["noul"]; D[r["id"], k] = a["noul"] >= 0.5
            elif "probabilities" in a:
                for o, p in a["probabilities"].items(): P[r["id"], k, o] = p
                D[r["id"], k] = max(a["probabilities"], key=a["probabilities"].get)
    return P, D

def odds(p): p = min(max(p, 1e-6), 1 - 1e-6); return math.log(p / (1 - p))
def against(ref, got):
    (P, D), (p, d) = ref, got; assert P.keys() == p.keys(); far = {}
    for k in P: far[k[:2]] = max(far.get(k[:2], 0), abs(P[k] - p[k]))
    v = sorted(far.values())
    return {"answers": len(v), "mean": round(sum(v) / len(v), 4), "p99": round(v[min(len(v) - 1, int(0.99 * len(v)))], 3), "max": round(v[-1], 3),
            "changed": sum(D[k] != d[k] for k in D), "damage": sum((odds(P[k]) - odds(p[k])) ** 2 for k in P) / len(P)}

rows = M.read_rows(sys.argv[4]); few = sorted(rows, key=lambda r: len(json.dumps(r["request"])))[:short]
path = os.path.join(work, f"widths.{fmt}.json"); kept = json.load(open(path)) if os.path.exists(path) else {"alone": {}, "curve": []}
def save(): json.dump(kept, open(path + ".tmp", "w"), indent=1); os.replace(path + ".tmp", path)
t = time.time(); todo = [g for g in by if g not in kept["alone"]]
if todo: ref = answers(few)
for g in todo:
    put(g, NARROW); kept["alone"][g] = against(ref, answers(few)); put(g, None); save()
    print(f"{time.time() - t:.0f}s {g} {100 * work_of[g] / total:.2f}% of the work, damage {kept['alone'][g]['damage']:.5f}", flush=True)
if len(sys.argv) > 6 and sys.argv[6] == "alone": sys.exit()          # the curve is then made with mix.py and judged on a card
attention = lambda g: bool(re.search("attn|gdn", g))
order = sorted(by, key=lambda g: (attention(g), kept["alone"][g]["damage"] / work_of[g])); rest = sum(work_of[g] for g in by if not attention(g))
points = [("8-bit", [])]
for share in (.25, .4, .55, .7, .85, 1):
    some, sofar = [], 0
    for g in order:
        if attention(g) or sofar + work_of[g] > share * rest + 1: continue
        some.append(g); sofar += work_of[g]
    points.append((f"{share:.2f} of the matrices outside attention", some))
points.append(("all", list(by)))
have = {p["name"] for p in kept["curve"]}
if any(n not in have for n, _ in points):
    ref = answers(rows)
    for g in by: put(g, WIDE)
    now = set()
    for name, some in points:
        if name in have: continue
        for g in by:
            if (g in some) != (g in now): put(g, NARROW if g in some else WIDE)
        now = set(some); r = against(ref, answers(rows))
        kept["curve"].append({"name": name, "work": round(sum(work_of[g] for g in some) / total, 4), **r, "inputs": some}); save()
        print(f"{time.time() - t:.0f}s {name}: {100 * kept['curve'][-1]['work']:.0f}% of the work at 4 bits, mean {r['mean']} p99 {r['p99']} max {r['max']}, {r['changed']} of {r['answers']} changed", flush=True)
