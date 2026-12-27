"""The vision section of a d1q file: the release's vision tower and projector, copied as they are.

  vision_pack.py RELEASE_DIR OUT.safetensors [--into MODEL.d1q.safetensors] [--tower BASE_DIR] [--for REPO@REV]

Every tensor of the vision tower and its projector in the release's `*.safetensors` is copied byte for byte in its
own precision (bfloat16) under `vision.<the release's name>`. A release on the Qwen3.5 trunk has them under `visual.`;
SenseNova-Decision's heads for boxes and time spans go with them. d1-3B's SigLIP2 and its projector are named as d1's.

  --tower   the folder the tower is taken from, for a release that uses its base model's and ships none.
  --for     the release the file is for, as the model file's manifest names it under `source`; by default RELEASE_DIR's
            repository and revision. gds refuses a Qwen3.5 or a d1-3B vision file for another release than its model's.

An omni checkpoint's audio encoder, audio projector and
speech decoder are left out, by name: the audio input's are audio_pack.py's, the speech output's nobody's. A tensor of any other part stops the copy. Nothing is quantized and nothing is rounded: this is a copy.

Without --into, OUT holds only the section and its manifest: one file for every build of the model, given to gds
with `--vision OUT`. With --into, OUT is MODEL with the section added and `"vision"` in its manifest; MODEL is not
changed, and gds serves OUT with pictures without another option.

Needs only the Python standard library. Reads OUT back and compares every vision tensor's bytes with the release's."""
import sys, os, glob, json, struct, hashlib

VISION = ("vision_tower", "multi_modal_projector")
# SenseNova-Decision's localization heads: read only behind a picture or a video, so they are part of its vision file
HEADS = {"bbox_head", "bbox_confidence_head", "temporal_head", "temporal_confidence_head"}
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


def named(folder):
    """A Hub snapshot folder names its repository and revision; anything else is named by its folder."""
    parts = os.path.abspath(folder).split(os.sep)
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3][len("models--"):].replace("--", "/") + "@" + parts[-1]
    return parts[-1]


def with_vision(folder):
    """The configuration in a release's JSON files that has a `vision_config`, however deep; {} if none has."""
    def find(c):
        if not isinstance(c, dict): return None
        if isinstance(c.get("vision_config"), dict): return c
        return next((f for f in map(find, c.values()) if f), None)
    for path in [os.path.join(folder, "config.json"), *sorted(glob.glob(os.path.join(folder, "**", "config.json"), recursive=True))]:
        if os.path.isfile(path) and (found := find(json.load(open(path)))): return found
    return {}


def main(kind="vision", take=VISION, leave=LEFT_OUT):
    args = sys.argv[1:]
    option = lambda name: args[args.index(name) + 1] if name in args else None
    into, tower = option("--into"), option("--tower")
    rel, out = args[0], args[1]
    head = {}  # every tensor of the release: its entry, and the file and offset it is read at
    for path in sorted(glob.glob(os.path.join(tower or rel, "*.safetensors"))):
        entries, base = header(path)
        for k, e in entries.items():
            if k == "__metadata__": continue
            if k in head: sys.exit(f"{k} is in {head[k]['path']} and in {path}")
            head[k] = {**e, "path": path, "base": base}
    config = with_vision(tower or rel) if kind == "vision" else {}
    qwen = config.get("vision_config", {}).get("model_type", "").startswith("qwen3_5")
    parts = {}  # the module right under the model -> its tensors
    for k in sorted(head):
        parts.setdefault("vision_tower" if qwen and {"visual", *HEADS} & set(k.split(".")) else "language_model" if qwen else k.removeprefix("model.").split(".")[0], []).append(k)
    names = sorted(k for p in take for k in parts.get(p, []))
    if not names:
        sys.exit(f"this release has no {kind} encoder: nothing to pack")
    unknown = set(parts) - set(take) - set(leave) - {"language_model"}
    if unknown:
        sys.exit(f"this release has parts this script does not know: {', '.join(sorted(unknown))}")
    for p in leave:
        if p in parts: print(f"left out: {p}, {len(parts[p])} tensors")
    section = {"format": f"d1q-{kind}-1", "source": named(tower or rel), "dtype": sorted({head[k]["dtype"] for k in names}),
               "tensors": len(names), "values": 0, "quantized": "nothing: every tensor is the release's own, byte for byte"}
    if qwen:
        section.update({"for": option("--for") or named(rel), "config": config["vision_config"], **{k: config[k] for k in ("image_token_id", "video_token_id")}})
    arch = {} if qwen else json.load(open(os.path.join(rel, "config.json")))
    if arch.get("model_type") == "lfm2_vl": section["for"] = option("--for") or named(rel)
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
        manifest = {"format": f"d1q-{kind}-1", **({} if qwen else {"family": "lfm2" if arch.get("model_type") == "lfm2_vl" else "d1", "arch": arch}), kind: section}
    for k in names:
        e = head[k]
        count = 1
        for d in e["shape"]:
            count *= d
        if (e["data_offsets"][1] - e["data_offsets"][0]) != count * DTYPE_BYTES[e["dtype"]]:
            sys.exit(f"{k}: byte length does not match its shape")
        section["values"] += count
        blobs.append((f"{kind}.{k}", e["dtype"], e["shape"], e["path"], e["base"], e))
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
        if hashlib.sha256(read(out, bbase, back[f"{kind}.{k}"])).digest() != hashlib.sha256(read(head[k]["path"], head[k]["base"], head[k])).digest():
            sys.exit(f"{kind}.{k}: the copy differs from the release")
    print(f"{out}: {len(names)} {kind} tensors, {section['values']} values, {os.path.getsize(out)} bytes, copied and verified"
          + (f", added to {os.path.basename(into)}" if into else ""))


if __name__ == "__main__":
    main()
