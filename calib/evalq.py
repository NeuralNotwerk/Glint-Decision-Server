"""Answers of one or more integer configurations on a request set (CPU, exact simulation of the integer GEMMs).

  evalq.py THREADS REQUESTS.jsonl CONFIGS.json   # {"name": {"default": [wbits, abits], "overrides": [["regex on group name", [w, a]], ...]}}
A group at [0, 0] runs in float. Output: /work/out/<requests stem>.<name>.jsonl"""
import sys, os, re, json, torch; sys.path.insert(0, "/work/scripts"); import d1q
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
    cfg = configs[name]; out = f"/work/out/{stem}.{name}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= len(rows): print("have", out); continue
    for gname, g in groups.items():
        w, a = choose(cfg, gname); g._last = None
        if not w and not a:
            assert all(ql.lin is not None for ql in by_group[gname]); g.mode = "off"; continue
        g.mode = "quant"; g.bits = a or None
        for ql in by_group[gname]:
            if w:
                c = torch.load(f"/work/builds/cache/{ql.name}.w{w}a{a or 8}.pt")
                ql.qweight = c["codes"].float() * c["scale"][:, None]
                ql.lin = None      # drop the float weight (RAM); a later float config in the same process is refused below
                if a: g.alpha = c["alpha"]
            else:
                assert ql.lin is not None, "float weights were dropped: run float configs in their own process"
                ql.qweight = None
                if a: g.alpha = d1q.best_alpha(torch.load(f"/work/stats/{gname}.pt")["samples"], a)[0]
    d1q.answer_all(m, rows, out, log=name)
    print("done", name, flush=True)
