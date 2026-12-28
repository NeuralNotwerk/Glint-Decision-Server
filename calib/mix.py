"""A mixed-width file from two finished builds of one release: each GEMM input's matrices are taken whole from one of them.

  mix.py WIDE.d1q.safetensors NARROW.d1q.safetensors OUT.d1q.safetensors MODEL_NAME BUILD REGEX | @INPUTS.json

GEMM inputs that REGEX finds (or that the JSON list names) come from NARROW, the others from WIDE. Every matrix was solved
in its own format against its own input's statistics, so the result is, tensor for tensor, what pack.py writes for the same
configuration: nothing is solved, rounded or converted here. Used to try many mixes (widths.py) without a pack each."""
import json, re, struct, sys
import formats

def head(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); return f, 8 + n, h, json.loads(h.pop("__metadata__")["manifest"])

def mix(wide, narrow, out, model, build, inputs):
    """inputs: a function of a GEMM input's name, true for those that come from `narrow`"""
    A, B = head(wide), head(narrow); a, b = A[3], B[3]; assert a["source"] == b["source"] and a["linears"].keys() == b["linears"].keys() and a["groups"].keys() == b["groups"].keys()
    man = {**a, "model": model, "build": build}; man.pop("config", None)
    man["groups"] = {g: (b if inputs(g) else a)["groups"][g] for g in a["groups"]}
    man["linears"] = {l: (b if inputs(e["input"]) else a)["linears"][l] for l, e in a["linears"].items()}
    if "d1q-2" in (a["format"], b["format"]): man["format"] = "d1q-2"
    for k in ("rotation", "activation", "weights", "rows"):          # the descriptions of both encodings
        t = [m[k] for m in (a, b) if m.get(k)]; man.update({k: t[0] if len(set(t)) == 1 else "; or: ".join(t)} if t else {})
    man["widths"] = formats.widths(man); place, at, new = [], 0, {}
    owner = {t: l for l in a["linears"] for t in [*(f"{l}.{x}" for x in ("codes", "scale", "block_scale"))]}
    for src, other in ((A, False), (B, True)):
        for t, e in src[2].items():
            l = owner.get(t); mine = bool(inputs(a["linears"][l]["input"])) if l else False
            if mine == other: place.append((t, src, e))
    for t, src, e in sorted(place, key=lambda x: x[0]):
        size = e["data_offsets"][1] - e["data_offsets"][0]; new[t] = {**e, "data_offsets": [at, at + size]}; at += size
    raw = json.dumps({"__metadata__": {"manifest": json.dumps(man)}, **new}, separators=(",", ":")).encode(); raw += b" " * (-len(raw) % 8)
    with open(out, "wb") as o:
        o.write(struct.pack("<Q", len(raw))); o.write(raw)
        for t, src, e in sorted(place, key=lambda x: x[0]): src[0].seek(src[1] + e["data_offsets"][0]); o.write(src[0].read(e["data_offsets"][1] - e["data_offsets"][0]))
    A[0].close(); B[0].close(); return man

if __name__ == "__main__":
    wide, narrow, out, model, build, which = sys.argv[1:7]
    if which[0] == "@": some = set(json.load(open(which[1:]))); f = some.__contains__
    else: f = lambda g: re.search(which, g)
    print(json.dumps(mix(wide, narrow, out, model, build, f)["widths"]))
