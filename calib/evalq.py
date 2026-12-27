"""Answers of one or more integer configurations on a request set (CPU, exact simulation of the integer GEMMs).

  evalq.py THREADS REQUESTS.jsonl CONFIGS.json   # {"name": {"default": [wbits, abits], "overrides": [["regex on group name", [w, a]], ...]}}
or float formats with "e4m3" (formats.py). A group at [0, 0] runs in float; [w, 0] has float activations. Output: /work/out/<requests stem>.<name>.jsonl"""
import sys, os, re, json, torch; import d1q, formats
threads, src = int(sys.argv[1]), sys.argv[2]; configs = json.load(open(sys.argv[3])); stem = os.path.basename(src).rsplit(".", 1)[0]
only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(configs)
m = d1q.load(threads); q, groups = d1q.wrap(m); rows = d1q.read_rows(src)
by_group = {}
for name, ql in q.items(): by_group.setdefault(ql.group.name, []).append(ql)
def choose(cfg, gname):
    w, a = cfg["default"]
    for pat, wa in cfg.get("overrides", []):
        if re.search(pat, gname): w, a = wa
    return w, a
for name in only:
    cfg = configs[name]; out = f"{d1q.WORK}/out/{stem}.{name}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= len(rows): print("have", out); continue
    for gname, g in groups.items():
        w, a = choose(cfg, gname); g._last = None
        if not w and not a:
            assert all(ql.lin is not None for ql in by_group[gname]); g.mode = "off"; continue
        for ql in by_group[gname]:
            if w:
                formats.install(ql, w, a, torch.load(f"{d1q.WORK}/builds/cache/{ql.name}.w{w}a{a or ('e4m3' if formats.is_float(w) else 8)}.pt"))
                # that dropped the float weight (RAM): a later float config in the same process is refused below
            else:
                assert ql.lin is not None, "float weights were dropped: run float configs in their own process"
                ql.qweight = None; formats.setup(g, "fp8" if formats.is_float(a) else 8, a, None if formats.is_float(a) else d1q.best_alpha(torch.load(f"{d1q.WORK}/stats/{gname}.pt")["samples"], a)[0])
    d1q.answer_all(m, rows, out, log=name)
    print("done", name, flush=True)
