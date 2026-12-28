"""Every number format of one release, from the statistics its calibration pass kept: solve, pack, check, judge.

  every_format.py FAMILY SETTINGS.json [BUILD ...]        no BUILD: every one of BUILDS

FAMILY: a folder of calib/ ("d1": calib/ itself). SETTINGS.json, kept outside the repository, says where things are:

    python       the interpreter that has the family's packages           env      the variables its scripts read (DQ_WORK, LQ_BUNDLE ...)
    work         the scripts' work folder: stats/ is in it, or linked     release  the release's folder, for the tokenizer
    requests     the evaluation set (JSON lines)                          reference its float32 answers
    sample       a few of its requests, for the simulation (optional)     gds, backend_dir, threads (8), keep_free_gb (60)
    judge        "sample": hold gds on the CPU to float32 on the sample only, where the whole set would take hours; the
                 figures that count then come from a card
    solve        a program to run build.py with in place of `python`, for a solve on a card (formats.py, DQ_DEVICE);
                 GLINT_PASS names the variables of `env` for it to hand on
    simulate     false: no PyTorch run of the build on the sample (the golden file already holds gds to it);
    card         {gds: [program, arguments ...], backend, backend_dir, column, name}: the whole evaluation set is judged there. An
                 integer build then has no such run on the CPU (its sums are the same bits); a float build has both
    builds       {name: configuration} added to, or in place of, BUILDS   gds_family  the name `gds check --family` takes (FAMILY)

Per build: build.py for each pair the configuration names (GPTQ: codes, row scales and block scales; a finished matrix is
kept, so a stopped run goes on where it was), pack.py, golden.py, `gds check` on the CPU backend at stages, blocks and
graph, the simulation on the sample against gds, and the whole evaluation set against float32. DQ_EQ in `env`: the model equalised by eq.py, whose solved matrices have a folder of
their own. One line a build goes to
WORK/every_format.jsonl: exact or not, the figures, the verdict. Figures outside the limits are a result to publish with
the file; products that are not right are a bug, and the only thing that makes this script fail."""
import datetime, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
E = "e4m3"
BUILDS = {
    "w8a8": {"default": [8, 8]}, "w4a8": {"default": [4, 8]}, "int4-all": {"default": [4, 4]},
    "int4": {"default": [8, 8], "overrides": [["ffn_mid$", [4, 4]]]},                  # a start: widths.py says what a model can take
    "fp8": {"default": ["fp8", E]}, "mxfp8": {"default": ["mxfp8", E]},
    # The plain 4-bit names keep attention and what else the model cannot lose at 8 bits; `-all` has every matrix at 4.
    "mxfp4": {"default": ["fp8", E], "overrides": [["ffn", ["mxfp4", E]]]}, "mxfp4-all": {"default": ["mxfp4", E]},
    "nvfp4": {"default": ["fp8", E], "overrides": [["ffn", ["nvfp4", "nvfp4"]]]}, "nvfp4-all": {"default": ["nvfp4", "nvfp4"]}}

family, cfg = sys.argv[1], json.load(open(sys.argv[2])); builds = {**BUILDS, **cfg.get("builds", {})}; names = sys.argv[3:] or list(builds)
work, n = cfg["work"], str(cfg.get("threads", 8)); folder = HERE if family == "d1" else os.path.join(HERE, family)
env = {**os.environ, **{f"{k}_NUM_THREADS": n for k in ("OMP", "MKL")}, "DQ_THREADS": n, "D1_THREADS": n, "GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "passive",
       "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "GLINT_PASS": " ".join(cfg["env"]), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore", **cfg["env"]}
for d in ("builds/cache", "out", "logs"): os.makedirs(os.path.join(work, d), exist_ok=True)
path = lambda *p: os.path.join(work, *p)

def free(): return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2 ** 20

def run(log, args, ok=(0,)):
    with open(path("logs", log), "w") as f: rc = subprocess.run([str(a) for a in args], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=work).returncode
    text = open(path("logs", log)).read()
    if rc not in ok: sys.exit(f"{log}: exit {rc}\n" + "\n".join(text.splitlines()[-5:]))
    return rc, text

def script(log, name, *args, python=cfg["python"]):
    own = os.path.join(folder, name + ".py"); return run(log, [python, own, *args] if os.path.exists(own) else [python, os.path.join(folder, "run.py"), name, *args])

def fresh(name):     # `gds check --out` goes on where a file ends: an earlier build of the same name must not answer for this one
    p = path("out", name); os.path.exists(p) and os.remove(p); return p

def compared(text):
    m = re.search(r"compared (\d+) answers of (\d+) requests: mean ([\d.]+)\s+p99 ([\d.]+)\s+max ([\d.]+)", text); c = re.search(r"decisions changed: (\d+) of", text)
    return m and {"answers": int(m[1]), "requests": int(m[2]), "mean": float(m[3]), "p99": float(m[4]), "max": float(m[5]), "changed": int(c[1])}

rows = [json.loads(l) for l in open(cfg["requests"])]
# the golden request: the shortest that asks more than one question (nemotron: that asks one)
gold = min((r for r in rows if (len(r["request"]["questions"]) > 1) != (family == "nemotron")), key=lambda r: (len(json.dumps(r["request"])), r["id"]))["id"]
configs = path("configs.json"); old = json.load(open(configs)) if os.path.exists(configs) else {}
for p in (configs, path("configs_final.json")): json.dump({**old, **{b: builds[b] for b in names}}, open(p, "w"), indent=1)
wrong = []
for b in names:
    need = cfg.get("keep_free_gb", 60) + 15
    if free() < need: sys.exit(f"{b}: {free():.0f} GB of memory available, {need} wanted")
    c = builds[b]; pairs = sorted({tuple(map(str, p)) for p in [c["default"]] + [o[1] for o in c.get("overrides", [])]}); start = datetime.datetime.now()
    for w, a in pairs: script(f"{b}.build.{w}.{a}", "build", n, w, a, python=cfg.get("solve", cfg["python"]))
    script(f"{b}.pack", "pack", *([n] if family == "strands" else []), configs, b)
    if family == "d1":
        dev = path("dev.jsonl")
        with open(dev, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
        script(f"{b}.golden", "golden", b, [r["id"] for r in rows].index(gold))
    else: script(f"{b}.golden", "golden", *([n] if family == "nemotron" else []), configs, b, cfg["requests"], gold)
    model = [p for p in os.listdir(path("builds")) if p.endswith(f"-{b}.d1q.safetensors")]; assert len(model) == 1, model
    model = path("builds", model[0])
    gds = [cfg["gds"], "check", "--family", cfg.get("gds_family", family), "--release", cfg["release"], "--backend", "cpu", "--backend-dir", cfg["backend_dir"],
           "--backend-opt", f"threads={n}", "--model", model]
    right = all([run(f"{b}.gds.{l}", gds + ["--golden", path("builds", f"golden.{b}.safetensors"), "--level", l], ok=range(-20, 256))[0] == 0 for l in ("stages", "blocks", "graph")])
    out = {"build": b, "config": c, "file": model, "bytes": os.path.getsize(model), "products_right": right}
    if cfg.get("sample") and cfg.get("simulate", True):
        stem = os.path.basename(cfg["sample"]).rsplit(".", 1)[0]; script(f"{b}.evalq", "evalq", n, cfg["sample"], configs, b)
        out["against_simulation"] = compared(run(f"{b}.gds.sample", gds + ["--requests", cfg["sample"], "--expect", path("out", f"{stem}.{b}.jsonl")], ok=range(-20, 256))[1])
    card, floats = cfg.get("card"), any(not str(w).isdigit() for w, _ in pairs)
    if card:
        on = [*card["gds"], *gds[1:]]; on[on.index("--backend") + 1] = card["backend"]; on[on.index("--backend-dir") + 1] = card["backend_dir"]; i = on.index("--backend-opt"); on[i:i + 2] = []
        good = all([run(f"{b}.card.{l}", on + ["--golden", path("builds", f"golden.{b}.safetensors"), "--level", l], ok=range(-20, 256))[0] == 0 for l in ("stages", "blocks")]); right = right and good
        rc, text = run(f"{b}.card.judge", on + ["--requests", cfg["requests"], "--expect", cfg["reference"], "--out", fresh(f"eval.gds-card.{b}.jsonl")], ok=range(-20, 256))
        out["on_card"] = {**(compared(text) or {}), "within_limits": rc == 0, "products_right": good, "column": card["column"], "card": card["name"]}; out["products_right"] = right
    if (floats or not card) and b not in cfg.get("golden_only", []):          # a second mix of formats that another build of this model ran here
        rc, text = run(f"{b}.gds.judge", gds + ["--requests", cfg["sample"] if cfg.get("judge") == "sample" else cfg["requests"], "--expect", cfg["reference"], "--out", fresh(f"eval.gds-cpu.{b}.jsonl")], ok=range(-20, 256))
        out["against_float32"] = compared(text); out["within_limits"] = rc == 0; out["judged_on"] = cfg.get("judge", "requests")
    out["minutes"] = round((datetime.datetime.now() - start).total_seconds() / 60, 1)
    if not right or not (b in cfg.get("golden_only", []) or out.get("against_float32") or out["on_card"].get("answers")): wrong.append(b)
    with open(path("every_format.jsonl"), "a") as f: f.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("config", "file")}), flush=True)
if wrong: sys.exit("not right, do not publish: " + ", ".join(wrong))
