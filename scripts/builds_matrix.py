#!/usr/bin/env python3
"""The builds listing: one table per model, which build runs where, from docs/results/<model>.json.

    python scripts/builds_matrix.py            write the tables into docs/builds-matrix.md, README.md and docs/<family>.md
    python scripts/builds_matrix.py --check    fail if a table is out of date
    python scripts/builds_matrix.py MODEL      print one model's table (for a model card)

A results file holds what was measured and nothing else:
    model, family, doc (the file its table goes into), evaluation, reference, why (no build at all: the reason)
    builds: {row: {label, simulation: {mean, p99, max, changed}, fails, source}}      the builds that exist
    runs:   [{build, column, card, verdict: clean | slow | fails | runs, against: float32 | simulation, mean, p99, max, changed,
              speed, note, source}]
A cell without a run gets its reason from HARDWARE below. Nothing is guessed: no run, no figures.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs/results"

ROWS = {
    "w8a8": "w8a8", "w8a8e": "w8a8e (equalised)", "w8a4-mix": "mixed int4 / int8", "w4a4": "w4a4", "fp8": "fp8", "mxfp8": "mxfp8",
    "mxfp4": "mxfp4", "mxfp4-fp8": "mxfp4 + fp8", "nvfp4": "nvfp4, weights and activations (native on NVIDIA Blackwell only)",
}
COLUMNS = {
    "cpu": "CPU", "sycl": "SYCL (Intel)", "hip": "HIP (AMD)", "cuda": "CUDA (NVIDIA, to Ada)", "cuda-blackwell": "CUDA, Blackwell",
    "vulkan-intel": "Vulkan, Intel",
    "vulkan-amd": "Vulkan, AMD", "vulkan-nvidia": "Vulkan, NVIDIA", "metal": "Metal (Apple)",
}
FLOATS = ("fp8", "mxfp8", "mxfp4", "mxfp4-fp8", "nvfp4")


def hardware(row, col):
    """What stands in the way of a build that exists nowhere or was not run here: (short state, never runs)."""
    if col == "metal" and row == "nvfp4":
        return "not offered: decoded, not native, and the Metal backend has no small-float products", True
    if col == "metal" and row in FLOATS:
        return "not supported: the Metal backend has no small-float products", True
    if col == "metal" and row in ("w8a4-mix", "w4a4"):
        return "not supported: the Metal backend has no product for 4-bit activations", True
    if row == "nvfp4" and col not in ("cpu", "cuda", "cuda-blackwell"):
        return "not offered: not native here, and 4-bit float activations are not written", True
    if row in ("w8a4-mix", "w4a4") and col == "cuda-blackwell":
        return "not supported: NVIDIA removed the 4-bit integer product after Ada", True
    return "", False


def figures(r):
    out = [f"{r[k]:.4f}" if k == "mean" else f"{r[k]:.3f}" if k in r and r[k] is not None else "-" for k in ("mean", "p99", "max") if r.get("mean") is not None]
    text = " / ".join(out)
    if text and r.get("changed") is not None:
        text += f", {r['changed']} changed"
    return text


def cell(d, row, col):
    runs = [r for r in d["runs"] if r["build"] == row and r["column"] == col]
    if runs:
        parts = []
        for r in runs:
            head = {"clean": "**runs cleanly**", "fails": "**runs, fails accuracy**", "runs": "runs, accuracy not judged",
                    "slow": "**correct, slow**"}[r["verdict"]]
            parts.append("; ".join(x for x in (f"{head} ({r['card']})", figures(r), r.get("speed"), r.get("note")) if x))
        return "<br>".join(parts)
    state, never = hardware(row, col)
    if never:
        return state
    build = d["builds"].get(row)
    if build is None:
        if row == "nvfp4":
            return {"cpu": "not built (decoded, not native)", "cuda": "not built (decoded, not native; kernel written, never run on a card)",
                    "cuda-blackwell": "not built (native, untested by us)"}[col]
        return "not built (kernel written, never run on a card)" if row in FLOATS and col != "cpu" else "not built"
    if col == "cuda-blackwell" and row == "nvfp4":
        return "native, untested by us" + ("; the build itself fails accuracy" if build.get("fails") else "")
    if build.get("fails"):
        return "not run: the build itself fails accuracy"
    return {"metal": "built; no real model has run on Metal yet", "cuda-blackwell": "untested by us"}.get(col, "built, not run here")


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
            out.append("| " + " | ".join([build_cell(d, row)] + [cell(d, row, c) for c in COLUMNS]) + " |")
    return "\n".join(out).rstrip() + "\n"


def summary(models):
    """One line per model: the builds that run cleanly, by column."""
    out = ["| Model | " + " | ".join(COLUMNS.values()) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for d in models:
        cells = []
        for c in COLUMNS:
            clean = [r["build"] for r in d["runs"] if r["column"] == c and r["verdict"] == "clean"]
            other = [r["build"] for r in d["runs"] if r["column"] == c and r["verdict"] != "clean" and r["build"] not in clean]
            text = ", ".join(dict.fromkeys(clean))
            if other:
                text += (", " if text else "") + ", ".join(f"({b})" for b in dict.fromkeys(other))
            cells.append(text or ("no real model run yet" if c == "metal" else "-"))
        out.append(f"| {d['model']} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def check(d, path):
    for r in d["runs"]:
        bad = [k for k in ("build", "column", "card", "verdict", "against", "source") if k not in r]
        if bad or r["build"] not in ROWS or r["column"] not in COLUMNS or r["build"] not in d["builds"]:
            sys.exit(f"{path.name}: a run is malformed or names an unknown build or column: {r}")
        if r["verdict"] != "runs" and r.get("mean") is None:
            sys.exit(f"{path.name}: a verdict needs figures: {r}")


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
                print(table(d))
        return
    write, stale = "--check" not in sys.argv, []
    every = "".join(f"### {d['model']}\n\n{table(d)}\n" for _, d in models if d["builds"])
    waiting = ", ".join(d["model"] for _, d in models if not d["builds"])
    replace(ROOT / "docs/builds-matrix.md", "all", every + f"No build yet, their real models are not calibrated: {waiting}.\n", stale, write)
    replace(ROOT / "README.md", "summary", summary([d for _, d in models]), stale, write)
    for name, d in models:
        replace(ROOT / d["doc"], name, table(d), stale, write)
    print(("written: " if write else "out of date: ") + (", ".join(stale) or "nothing"))
    if stale and not write:
        sys.exit(1)


main()
