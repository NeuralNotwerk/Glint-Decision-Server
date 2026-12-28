#!/usr/bin/env python3
"""The builds listings, from docs/results/<model>.json: the support matrix in README.md (model by number format and
hardware) and one detailed table per model.

    python scripts/builds_matrix.py            write the tables into docs/builds-matrix.md, README.md and docs/<family>.md
    python scripts/builds_matrix.py --check    fail if a table is out of date
    python scripts/builds_matrix.py MODEL      print one model's table
    python scripts/builds_matrix.py --files MODEL   the table of its files, for the card on Hugging Face

A results file holds what was measured and nothing else:
    model, family, doc (the file its table goes into), evaluation, reference, why (no build at all: the reason)
    limits: {mean, p99, max, changed (%)}     how far from float32 a build of this model may be and still "run cleanly" on a card. The
              model's own: `gds check` applies its family's, which say whether a backend computes right, not whether a file is close enough
    releases: [{name, repo, parameters}]      what the family loads; the first is the one the builds are of. `parameters`
              is the sum over the headers of the release's safetensors files (an adapter's with its base)
    builds: {row: {label, simulation: {mean, p99, max, changed}, fails (outside the limits), published (Hugging Face
              repository), licence (why it may not be published), file, what, bytes, source}}
    runs:   [{build, column, card, verdict: clean | slow | fails | runs, against: float32 | simulation, mean, p99, max, changed,
              speed, note, source}]
A cell without a run gets its reason from SUPPORT below. Nothing is guessed: no run, no figures.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs/results"

ROWS = {
    "w8a8": "w8a8", "w8a8e": "w8a8e (equalised)", "w4a8": "w4a8", "int4": "int4, critical sections int8", "int4-late": "int4 in the last layers only",
    "int4-all": "int4-all", "fp8": "fp8", "mxfp8": "mxfp8", "mxfp4": "mxfp4, critical sections fp8", "mxfp4-ffn": "mxfp4 in every feed-forward matrix, attention fp8", "mxfp4-all": "mxfp4-all",
    "nvfp4": "nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)", "nvfp4-ffn": "nvfp4 in every feed-forward matrix, attention fp8", "nvfp4-all": "nvfp4-all, weights and activations (native on NVIDIA Blackwell only)",
}
ONE_MODEL = ("int4-late", "mxfp4-ffn", "nvfp4-ffn")       # no row in the tables of the models without it
COLUMNS = {
    "cpu": "CPU", "sycl": "SYCL (Intel)", "hip": "HIP (AMD)", "cuda": "CUDA (NVIDIA, to Ada)", "cuda-blackwell": "CUDA, Blackwell",
    "vulkan-intel": "Vulkan, Intel",
    "vulkan-amd": "Vulkan, AMD", "vulkan-nvidia": "Vulkan, NVIDIA", "metal": "Metal (Apple)", "rockchip": "Rockchip (RK3588, NPU)",
}

# The support matrix. A format of it and the builds that count, the one to use first.
FORMATS = {
    "int8": ("w8a8e", "w8a8"), "int4 x int8": ("w4a8",), "int4 x int4": ("int4", "int4-late", "int4-all"), "FP8": ("fp8",), "MXFP8": ("mxfp8",),
    "MXFP4": ("mxfp4", "mxfp4-ffn", "mxfp4-all"), "NVFP4": ("nvfp4", "nvfp4-ffn", "nvfp4-all"),
}
# Per hardware, per format: (what the hardware does with it, how far Glint's kernel is). "native": a matrix instruction takes
# these elements (and, for a block-scaled format, its scales). Sources: docs/builds-matrix.md. A kernel is "proven" when it ran
# on the card and its products were held to the CPU reference or to exact sums; the evidence is in kernels/<name>/README.md.
PROVEN, WAITS, UNTESTED, NONE = "proven", "written, never run on a card", "untested by us", "not written"
SUPPORT = {
    "cpu": ("CPU (x86-64, arm64)", "cpu", [("native", PROVEN), ("widened to int8", PROVEN), ("widened to int8", PROVEN)] + [("to float32", PROVEN)] * 4),
    "hip": ("AMD RDNA4 (R9700), HIP", "hip", [("native", PROVEN), ("widened to int8", PROVEN), ("native", PROVEN), ("native", PROVEN), ("native FP8, scales in software", PROVEN),
            ("to native FP8", PROVEN), ("to float16", PROVEN)]),
    "sycl": ("Intel Xe2 (Arc Pro B50, B70), SYCL", "sycl", [("native", PROVEN), ("native", PROVEN), ("native", PROVEN), ("to float16", PROVEN), ("to float16", PROVEN),
             ("to float16", PROVEN), ("to float16", PROVEN)]),
    "cuda": ("NVIDIA Ada (RTX 4090), CUDA", "cuda", [("native", PROVEN), ("widened to int8", PROVEN), ("native", PROVEN), ("to float16; native as an option, less exact", PROVEN), ("to float16, scales in software", PROVEN),
             ("to float16; native FP8 as an option", PROVEN), ("to float16", PROVEN)]),
    "cuda-blackwell": ("NVIDIA Blackwell (RTX 50), CUDA", "cuda-blackwell", [("native", UNTESTED), ("widened to int8", UNTESTED), ("no instruction: two int8 products", UNTESTED),
                       ("native", UNTESTED), ("native; ours folds the scales into FP8", UNTESTED), ("native; ours goes to native FP8", UNTESTED), ("**native**", "**native, untested by us**")]),
    "vulkan": ("Vulkan (Xe2, RDNA4, Ada)", "vulkan", [("native", PROVEN), ("widened to int8", PROVEN), ("no driver has it: as int8", PROVEN), ("native on RDNA4; Xe2 and Ada: to float16", PROVEN),
               ("native FP8 on RDNA4, or to float16", PROVEN), ("native FP8 on RDNA4, or to float16", PROVEN), ("to float16", PROVEN)]),
    "metal": ("Apple M4, Metal", "metal", [("shader arithmetic", "proven on tiny models"), ("shader arithmetic", "proven on tiny models"), ("widened to int8", "written, never run on a Mac")]
              + [("to float16; FP8 and MX types from macOS 27", "written, never run on a Mac")] * 3 + [("to float16", "written, never run on a Mac")]),
    "rockchip": ("Rockchip RK3588, NPU and CPU", "rockchip", [("native", PROVEN), ("widened to int8; to int4 as an option, slower", PROVEN), ("widened to int8; native as an option", PROVEN)]
                 + [("to float16", PROVEN)] * 4),
}
assert all(len(v[2]) == len(FORMATS) for v in SUPPORT.values())


def answers(d):
    """How many answers the evaluation set has."""
    return int(re.search(r"([\d,]+) answers", d["evaluation"])[1].replace(",", ""))


def measured(d, row):
    """Every distance of a build from float32 over the whole evaluation set: its runs on any backend, and the integer simulation."""
    runs = [r for r in d["runs"] if r["build"] == row and r["against"] == "float32" and r.get("mean") is not None]
    return runs + ([d["builds"][row]["simulation"]] if d["builds"][row].get("simulation") else [])


def over(d, r):
    """Which of its model's limits a run is over."""
    share = {**r, "changed": 100 * (r.get("changed") or 0) / answers(d)}
    return [k for k, most in d["limits"].items() if (share.get(k) or 0) > most + 1e-9]


def worst(d, row):
    """The worst of each figure over those runs, and the most answers changed; None without a run."""
    runs = measured(d, row)
    return {k: max(r[k] for r in runs if r.get(k) is not None) for k in ("mean", "p99", "max", "changed")} if runs else None


def advised_against(d, row):
    """The owner's rule: every calibrated build is published. One that changes 10% of the answers or more on its worst run is advised against, with the figure and a better file. The words, or None."""
    run = worst(d, row)
    if not run or run["changed"] / answers(d) < 0.10:
        return None
    changed = lambda b: (worst(d, b) or {"changed": answers(d)})["changed"]
    plain = row.removesuffix("-all").removesuffix("-ffn")
    better = [b for b in dict.fromkeys((plain, "w8a8e", "w8a8")) if b != row and b in d["builds"] and changed(b) / answers(d) < 0.10]
    return (f"**not recommended**: {run['changed']} of {answers(d):,} answers changed on the worst run ({100 * run['changed'] / answers(d):.1f}%)"
            + (f"; use `{better[0]}` ({changed(better[0])} changed)" if better else ""))


def outside(d, run):
    """What a run outside the limits is called, never without its figures."""
    if not run or run.get("mean") is None:
        return "outside limits (figures: " + d["doc"] + ")"
    share = f", {100 * run['changed'] / (run.get('answers') or answers(d)):.1f}% changed" if run.get("changed") is not None else ""
    return f"outside limits (mean {run['mean']:.3f}{share})"


def state(d, col, rows, kernel):
    """One cell of the support matrix: the weaker word wherever the results file does not say more."""
    built = [b for b in rows if b in d["builds"]]
    if kernel == NONE:
        return "no kernel yet"
    words = {}
    for b in built:
        build, runs = d["builds"][b], [r for r in d["runs"] if r["build"] == b]
        here = [r for r in runs if r["column"] == col or (col == "vulkan" and r["column"].startswith("vulkan"))]
        verdicts, failed = {r["verdict"] for r in here}, [r for r in here if r["verdict"] == "fails"]
        if failed:
            # its distance from the float model, wherever that was measured, not from its own simulation
            direct = [r for r in failed if r["against"] == "float32"]
            word = outside(d, max(direct, key=lambda r: r["mean"]) if direct else build.get("simulation") or max(failed, key=lambda r: r["mean"]))
        elif verdicts & {"clean", "slow"}:
            word = "proven"
        elif verdicts:
            word = "runs, not judged"
        elif build.get("fails"):
            word = "not run here; " + outside(d, next((r for r in runs if r["verdict"] == "fails"), build.get("simulation")))
        else:
            word = "not run here"
        where = f"[published](https://huggingface.co/{build['published']}), " if build.get("published") else "not published (licence), " if build.get("licence") else ""
        words[b] = where + word
        if advised_against(d, b):
            words[b] += "; " + advised_against(d, b)
    if not words:
        return "not built"
    good = [b for b in built if "outside" not in words[b] and "not recommended" not in words[b]] or [b for b in built if "not recommended" not in words[b]] or built
    best = max(good, key=lambda b: ("published]" in words[b], "proven" in words[b], -built.index(b)))
    rest = [f"{b}: {words[b]}" for b in built if b != best and (rows is not FORMATS["int8"])]
    return "; ".join(([f"{best}: {words[best]}"] if rest else [words[best]]) + rest)


def overview():
    out = ["| Hardware | " + " | ".join(FORMATS) + " |", "|---" * (len(FORMATS) + 1) + "|"]
    return "\n".join(out + [f"| {title} | " + " | ".join(f"{m}<br>*{k}*" for m, k in cells) + " |" for title, _, cells in SUPPORT.values()]) + "\n"


def support(models, group):
    title, col, cells = SUPPORT[group]
    out = [f"<details><summary><b>{title}</b></summary>", "", "| Model (parameters) | " + " | ".join(FORMATS) + " |", "|---" * (len(FORMATS) + 1) + "|"]
    for d in models:
        for i, m in enumerate(d["releases"]):
            own = d if i == 0 else {**d, "builds": {}, "runs": []}
            out.append(f"| {m['name']} ({m['parameters'] / 1e9:.2f}B) | " + " | ".join(state(own, col, rows, k) for rows, (_, k) in zip(FORMATS.values(), cells)) + " |")
    return "\n".join(out) + "\n\n</details>\n"


def kernel_of(row, col):
    group = "vulkan" if col.startswith("vulkan") else col
    return SUPPORT[group][2][next(i for i, rows in enumerate(FORMATS.values()) if row in rows)]


FLOATS = ("fp8", "mxfp8", "mxfp4", "mxfp4-all", "nvfp4", "nvfp4-all")


def figures(r):
    out = [f"{r[k]:.4f}" if k == "mean" else f"{r[k]:.3f}" if k in r and r[k] is not None else "-" for k in ("mean", "p99", "max") if r.get("mean") is not None]
    text = " / ".join(out)
    if text and r.get("changed") is not None:
        text += f", {r['changed']} changed"
    return text


def cell(d, row, col):
    math, kernel = kernel_of(row, col)
    runs = [r for r in d["runs"] if r["build"] == row and r["column"] == col]
    if runs:
        parts = []
        for r in runs:
            head = {"clean": "**runs cleanly**", "fails": "**outside limits**", "runs": "runs, accuracy not judged",
                    "slow": "**correct, slow**"}[r["verdict"]]
            parts.append("; ".join(x for x in (f"{head} ({r['card']})", figures(r), r.get("speed"), r.get("note")) if x))
        return "<br>".join(parts)
    if kernel == NONE:
        return f"no kernel yet ({math})"
    if row not in d["builds"]:
        return "not built" if kernel == PROVEN else f"not built (kernel {kernel.strip('*')})"
    return {"metal": "built; no real model has run on Metal yet", "cuda-blackwell": f"{math.strip('*')}, untested by us"}.get(col, "built, not run here")


def build_cell(d, row):
    b = d["builds"].get(row)
    if not b:
        return ROWS[row]
    text = f"**{ROWS[row]}**"
    if b.get("label"):
        text += f"<br>{b['label']}"
    if b.get("simulation"):
        text += f"<br>simulation against float32: {figures(b['simulation'])}"
        if b["simulation"].get("gates"):
            text += f", gates {b['simulation']['gates']}"
    return text


def table(d):
    out = [f"Evaluated on {d['evaluation']}. Differences of a cell are against {d['reference']}: mean / 99th percentile / largest, decisions changed."
           if d["builds"] else f"No build yet: {d['why']}.", ""]
    rows = list(ROWS) if d["builds"] else []
    if rows:
        out += ["| Build | " + " | ".join(COLUMNS.values()) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
        for row in rows:
            if row in ONE_MODEL and row not in d["builds"]:
                continue
            out.append("| " + " | ".join([build_cell(d, row)] + [cell(d, row, c) for c in COLUMNS]) + " |")
    return "\n".join(out).rstrip() + "\n"


KINDS = {"ffn_in": "feed-forward input", "ffn_mid": "feed-forward output", "attn_in": "attention input", "attn_out": "attention output",
         "conv_in": "convolution input", "conv_out": "convolution output"}


def widths(b):
    """Which matrices of a file are at which width, and how much of the work and of the file that is."""
    w = b.get("widths") or {}
    if len(w) == 1:
        return f"every matrix {next(iter(w))}"
    text = lambda e: "; ".join(f"{KINDS.get(k, k)} {v}" for k, v in e["inputs"].items())
    return "<br>".join(f"**{p}: {100 * e['work']:.0f}% of the multiply work, {100 * e['file']:.0f}% of the file**: {text(e)}"
                       for p, e in sorted(w.items(), key=lambda x: not x[0].startswith(("int4", "mxfp4", "nvfp4"))))


def files(d):
    """One row per file of the model's repository: what it is, how far from float32, and how it runs on each platform."""
    out = ["| File | What it is | Which matrices | Size | **Worst run**: mean / 99th percentile / largest, answers changed of " + f"{answers(d):,}" + " | " + " | ".join(COLUMNS.values()) + " |",
           "|---" * (len(COLUMNS) + 5) + "|"]
    for row in ROWS:
        b = d["builds"].get(row)
        if not b or "file" not in b:
            continue
        judge = worst(d, row)
        share = f" ({100 * judge['changed'] / answers(d):.1f}%)" if judge else ""
        accuracy = f"{figures(judge)}{share}{'; **outside our limits**' if b.get('fails') else ''}" if judge else "not judged against float32"
        accuracy += f"; {advised_against(d, row)}" if advised_against(d, row) else ""
        cells = []
        for c in COLUMNS:
            math, kernel = kernel_of(row, c)
            run = next((r for r in d["runs"] if r["build"] == row and r["column"] == c), None)
            how = "to float16" if c in ("vulkan-intel", "vulkan-nvidia") and row in FLOATS else "native" if math.strip("*").startswith("native") else math.strip("*")
            cells.append(f"{ {'clean': 'runs cleanly', 'slow': 'runs, slow', 'fails': 'runs', 'runs': 'runs, not judged'}[run['verdict']]}, {how}"
                         + (f", {run['speed']}" if run.get("speed") else "") + (f", {run['changed']} changed" if run["against"] == "float32" and run.get("changed") is not None else "") if run else "not offered yet" if kernel == NONE else f"untested, {how}")
        out.append(f"| `{b['file']}` | {b['what']} | {widths(b)} | {b['bytes'] / 1e9:.2f} GB | {accuracy} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def check(d, path):
    if not d.get("releases") or any(set(m) != {"name", "repo", "parameters"} for m in d["releases"]):
        sys.exit(f"{path.name}: `releases` is missing or malformed")
    if set(d.get("limits", {})) != {"mean", "p99", "max", "changed"}:
        sys.exit(f"{path.name}: `limits` is missing or malformed; a model does not fall back to its family's")
    for r in d["runs"]:
        bad = [k for k in ("build", "column", "card", "verdict", "against", "source") if k not in r]
        if bad or r["build"] not in ROWS or r["column"] not in COLUMNS or r["build"] not in d["builds"]:
            sys.exit(f"{path.name}: a run is malformed or names an unknown build or column: {r}")
        if r["verdict"] != "runs" and r.get("mean") is None:
            sys.exit(f"{path.name}: a verdict needs figures: {r}")
        if r["verdict"] == "clean" and r["against"] == "float32" and over(d, r):
            sys.exit(f"{path.name}: {r['build']} on {r['column']} is called clean, but is over the model's limits in {', '.join(over(d, r))}")


def replace(path, name, text, stale, write):
    """Between `<!-- builds:NAME -->` and `<!-- /builds:NAME -->`."""
    old = path.read_text()
    a, b = f"<!-- builds:{name} -->", f"<!-- /builds:{name} -->"
    if a not in old:
        sys.exit(f"{path.relative_to(ROOT)}: no marker {a}")
    new = re.sub(re.escape(a) + ".*?" + re.escape(b), lambda _: f"{a}\n{text}{b}", old, flags=re.S)
    if new != old:
        stale.append(str(path.relative_to(ROOT)))
        if write:
            path.write_text(new)


def main():
    models = []
    for p in sorted(RESULTS.glob("*.json")):
        d = json.loads(p.read_text())
        check(d, p)
        models.append((p.stem, d))
    models.sort(key=lambda m: (not m[1]["runs"], m[0]))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        for name, d in models:
            if name in args:
                print(files(d) if "--files" in sys.argv else table(d))
        return
    write, stale = "--check" not in sys.argv, []
    every = "".join(f"### {d['model']}\n\n{table(d)}\n" for _, d in models if d["builds"])
    waiting = ", ".join(d["model"] for _, d in models if not d["builds"])
    replace(ROOT / "docs/builds-matrix.md", "all", every + f"No build yet, their real models are not calibrated: {waiting}.\n", stale, write)
    tables = "\n".join([overview()] + [support([d for _, d in models], group) for group in SUPPORT])
    replace(ROOT / "README.md", "support", tables, stale, write)
    for name, d in models:
        replace(ROOT / d["doc"], name, table(d), stale, write)
    print(("written: " if write else "out of date: ") + (", ".join(dict.fromkeys(stale)) or "nothing"))
    if stale and not write:
        sys.exit(1)


main()
