"""The vision section of a d1q file: the release's vision tower and projector, copied as they are.

  vision_pack.py RELEASE_DIR OUT.safetensors [--into MODEL.d1q.safetensors]

Every tensor of the vision tower and its projector in the release's `model.safetensors` is copied byte for byte in its
own precision (bfloat16) under `vision.<the release's name>`. An omni checkpoint's audio encoder, audio projector and
speech decoder are left out, by name: the audio input's are audio_pack.py's, the speech output's nobody's. A tensor of any other part stops the copy. Nothing is quantized and nothing is rounded: this is a copy.

Without --into, OUT holds only the section and its manifest: one file for every build of the model, given to gds
with `--vision OUT`. With --into, OUT is MODEL with the section added and `"vision"` in its manifest; MODEL is not
changed, and gds serves OUT with pictures without another option.

Needs only the Python standard library. Reads OUT back and compares every vision tensor's bytes with the release's."""
import sys, os, json, struct, hashlib

VISION = ("vision_tower", "multi_modal_projector")
LEFT_OUT = ("audio_encoder", "audio_projector", "codebook_embedding", "depth_decoder")
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read(path, base, entry):
    with open(path, "rb") as f:
        f.seek(base + entry["data_offsets"][0])
        return f.read(entry["data_offsets"][1] - entry["data_offsets"][0])


def main(kind="vision", take=VISION, leave=LEFT_OUT):
    args = sys.argv[1:]
    into = args[args.index("--into") + 1] if "--into" in args else None
    rel, out = args[0], args[1]
    src = os.path.join(rel, "model.safetensors")
    head, base = header(src)
    parts = {}  # the module right under the model -> its tensors
    for k in sorted(k for k in head if k != "__metadata__"):
        parts.setdefault(k.removeprefix("model.").split(".")[0], []).append(k)
    names = sorted(k for p in take for k in parts.get(p, []))
    if not names:
        sys.exit(f"this release has no {kind} encoder: nothing to pack")
    unknown = set(parts) - set(take) - set(leave) - {"language_model"}
    if unknown:
        sys.exit(f"this release has parts this script does not know: {', '.join(sorted(unknown))}")
    for p in leave:
        if p in parts: print(f"left out: {p}, {len(parts[p])} tensors")
    config = json.load(open(os.path.join(rel, "config.json")))
    # a Hub snapshot folder names its repository and revision; anything else is named by its folder
    parts = os.path.abspath(rel).split(os.sep)
    source = os.path.basename(os.path.abspath(rel))
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        source = parts[-3][len("models--"):].replace("--", "/") + "@" + parts[-1]
    section = {"format": f"d1q-{kind}-1", "source": source, "dtype": sorted({head[k]["dtype"] for k in names}),
               "tensors": len(names), "values": 0, "quantized": "nothing: every tensor is the release's own, byte for byte"}
    entries, blobs = {}, []  # (name, dtype, shape, source path, source base, source entry)
    if into:
        mhead, mbase = header(into)
        manifest = json.loads(mhead["__metadata__"]["manifest"])
        if any(k.startswith(kind + ".") for k in mhead):
            sys.exit(f"{into} already has a {kind} section")
        for k in sorted(k for k in mhead if k != "__metadata__"):
            blobs.append((k, mhead[k]["dtype"], mhead[k]["shape"], into, mbase, mhead[k]))
        manifest[kind] = section
        if kind == "vision": manifest["vision_tower"] = "included, float, as released (see \"vision\")"
    else:
        manifest = {"format": f"d1q-{kind}-1", "family": "d1", "arch": config, kind: section}
    for k in names:
        e = head[k]
        count = 1
        for d in e["shape"]:
            count *= d
        if (e["data_offsets"][1] - e["data_offsets"][0]) != count * DTYPE_BYTES[e["dtype"]]:
            sys.exit(f"{k}: byte length does not match its shape")
        section["values"] += count
        blobs.append((f"{kind}.{k}", e["dtype"], e["shape"], src, base, e))
    at = 0
    for name, dtype, shape, _, _, e in blobs:
        size = e["data_offsets"][1] - e["data_offsets"][0]
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    entries["__metadata__"] = {"manifest": json.dumps(manifest)}
    text = json.dumps(entries, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    tmp = out + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(text))); f.write(text)
        for _, _, _, path, pbase, e in blobs:
            f.write(read(path, pbase, e))
    os.replace(tmp, out)
    # read back: every one of its tensors' bytes against the release's
    back, bbase = header(out)
    for k in names:
        if hashlib.sha256(read(out, bbase, back[f"{kind}.{k}"])).digest() != hashlib.sha256(read(src, base, head[k])).digest():
            sys.exit(f"{kind}.{k}: the copy differs from the release")
    print(f"{out}: {len(names)} {kind} tensors, {section['values']} values, {os.path.getsize(out)} bytes, copied and verified"
          + (f", added to {os.path.basename(into)}" if into else ""))


if __name__ == "__main__":
    main()
