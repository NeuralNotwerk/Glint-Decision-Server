#!/usr/bin/env python3
"""The builds listings, from docs/results/<model>.json: the support matrix in README.md (model by number format and
hardware) and one detailed table per model.

    python scripts/builds_matrix.py            write the tables into docs/builds-matrix.md, README.md and docs/<family>.md
    python scripts/builds_matrix.py --check    fail if a table is out of date
    python scripts/builds_matrix.py MODEL      print one model's table (for a model card)

A results file holds what was measured and nothing else:
    model, family, doc (the file its table goes into), evaluation, reference, why (no build at all: the reason)
    releases: [{name, repo, parameters}]      what the family loads; the first is the one the builds are of. `parameters`
              is the sum over the headers of the release's safetensors files (an adapter's with its base)
    builds: {row: {label, simulation: {mean, p99, max, changed}, fails, published (Hugging Face repository), source}}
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

# The support matrix: (column title, backend column of the runs, builds that count, the hardware's math, Glint's kernel).
# "native": a matrix instruction takes these elements (and, for a block-scaled format, its scales). Sources: docs/builds-matrix.md.
INT8, INT4, NEVER = ("w8a8", "w8a8e"), ("w8a4-mix", "w4a4"), "right on test data, no model run yet"
SUPPORT = {
    "amd-intel": [
        ("int8 RDNA4", "hip", INT8, "native", "proven"),
        ("int4 RDNA4", "hip", INT4, "native", "proven"),
        ("FP8 RDNA4", "hip", ("fp8",), "native", NEVER),
        ("MXFP4 RDNA4", "hip", ("mxfp4", "mxfp4-fp8"), "decoded, exactly, to native FP8", NEVER),
        ("MXFP8 RDNA4", "hip", ("mxfp8",), "FP8 native, block scales folded in", NEVER),
        ("int8 Xe2", "sycl", INT8, "native", "proven"),
        ("int4 Xe2", "sycl", INT4, "native", "proven"),
        ("FP8, MXFP8, MXFP4 Xe2", "sycl", ("fp8", "mxfp8", "mxfp4", "mxfp4-fp8"), "decoded to float16", NEVER),
    ],
    "nvidia": [
        ("int8 Ada", "cuda", INT8, "native", "proven"),
        ("int4 Ada", "cuda", INT4, "native", "proven"),
        ("FP8 Ada", "cuda", ("fp8",), "native", NEVER),
        ("MXFP4 Ada", "cuda", ("mxfp4", "mxfp4-fp8"), "decoded, exactly, to native FP8", NEVER),
        ("NVFP4 Ada", "cuda", ("nvfp4",), "decoded to float16", NEVER),
        ("NVFP4 Blackwell", "cuda-blackwell", ("nvfp4",), "**native**", "**native, untested by us**"),
        ("int8 Blackwell", "cuda-blackwell", INT8, "native", "untested by us"),
        ("FP8 Blackwell", "cuda-blackwell", ("fp8",), "native", "untested by us"),
    ],
    "others": [
        ("int8 Metal (M4)", "metal", INT8, "native type, no matrix unit", "proven on tiny models"),
        ("int4 Metal (M4)", "metal", INT4, "native type for weights only, no faster than int8", "weights only, tiny models"),
        ("MXFP4, MXFP8, FP8 Metal", "metal", ("fp8", "mxfp8", "mxfp4", "mxfp4-fp8"), "decoded; native types from macOS 27", "none"),
        ("NVFP4 Metal", "metal", ("nvfp4",), "decoded, never native", "none"),
        ("int8 Vulkan", "vulkan", INT8, "native", "proven on Xe2, RDNA4, Ada"),
        ("FP8, MXFP8, MXFP4 Vulkan", "vulkan", ("fp8", "mxfp8", "mxfp4", "mxfp4-fp8"), "FP8 native on RDNA4 and Ada; Xe2: float16", NEVER),
        ("int8 CPU", "cpu", INT8, "native (AVX2, NEON; VNNI unrun)", "proven, slow"),
        ("FP8, MXFP8, MXFP4, NVFP4 CPU", "cpu", ("fp8", "mxfp8", "mxfp4", "mxfp4-fp8", "nvfp4"), "decoded to float32", "proven, the reference"),
    ],
}


def state(d, col, rows, kernel):
    """One cell of the support matrix: the weaker word wherever the results file does not say more."""
    built = [b for b in rows if b in d["builds"]]
    if kernel == "none" or (col == "metal" and rows is INT4 and built):
        return "not offered"
    words = {}
    for b in built:
        runs = [r for r in d["runs"] if r["build"] == b and r["column"].startswith(col) and (col != "cuda" or r["column"] == col)]
        verdicts = {r["verdict"] for r in runs}
        if d["builds"][b].get("fails") or "fails" in verdicts:
            word = "fails eval"
        elif verdicts & {"clean", "slow"}:
            word = "proven"
        elif verdicts:
            word = "runs, not judged"
        else:
            word = "not run here" if any(r["verdict"] == "clean" for r in d["runs"] if r["build"] == b) else "CPU only"
        repo = d["builds"][b].get("published")
        words[b] = f"[published](https://huggingface.co/{repo}), {word}" if repo else word
    if not words:
        return "not built"
    # the build to use speaks for the cell; a failing one beside it is named, never dropped
    best = next((b for w in ("published", "proven", "not run here", "CPU only", "runs") for b in built if words[b].strip("[").startswith(w)), None)
    failing = [b for b in built if words[b] == "fails eval"]
    if best is None:
        return "fails eval"
    return words[best] + (f"; {', '.join(failing)} fails eval" if failing else "")


def support(models, group):
    cols = SUPPORT[group]
    out = ["| Model (parameters) | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|",
           "| *the hardware's math* | " + " | ".join(c[3] for c in cols) + " |", "| *Glint's kernel* | " + " | ".join(c[4] for c in cols) + " |"]
    for d in models:
        for i, m in enumerate(d["releases"]):
            own = d if i == 0 else {"builds": {}, "runs": []}
            out.append(f"| {m['name']} ({m['parameters'] / 1e9:.2f}B) | " + " | ".join(state(own, c[1], c[2], c[4]) for c in cols) + " |")
    return "\n".join(out) + "\n"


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
    if row in ("w8a4-mix", "w4a4") and col.startswith("vulkan"):
        return "not supported: the Vulkan backend has 8-bit integer products only", True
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
            return {"cpu": "not built (decoded, not native)", "cuda": "not built (decoded, not native; kernel right on test data, no model run yet)",
                    "cuda-blackwell": "not built (native, untested by us)"}[col]
        return "not built (kernel right on test data, no model run yet)" if row in FLOATS and col != "cpu" else "not built"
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


def check(d, path):
    if not d.get("releases") or any(set(m) != {"name", "repo", "parameters"} for m in d["releases"]):
        sys.exit(f"{path.name}: `releases` is missing or malformed")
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
    for group in SUPPORT:
        replace(ROOT / "README.md", f"support-{group}", support([d for _, d in models], group), stale, write)
    for name, d in models:
        replace(ROOT / d["doc"], name, table(d), stale, write)
    print(("written: " if write else "out of date: ") + (", ".join(dict.fromkeys(stale)) or "nothing"))
    if stale and not write:
        sys.exit(1)


main()
