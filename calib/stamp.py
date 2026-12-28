"""Rewrite what a d1q file says about itself, never its weights.

  stamp.py IN.d1q.safetensors OUT.d1q.safetensors RELEASE_CONFIG.json FAMILY MODEL_NAME [BUILD]
  stamp.py IN.d1q.safetensors OUT.d1q.safetensors - - MODEL_NAME BUILD                 a new name for a file that has the rest

Writes `family`, `arch` (the release's config.json), `model`, `build` and `widths` (which matrices are at which width) into
the manifest. Tensor bytes are copied unchanged (only the header changes), so the golden sums of IN hold for OUT."""
import sys, json, struct, shutil
import formats
src, dst, cfg, family, model = sys.argv[1:6]
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n))
    man = json.loads(head["__metadata__"]["manifest"]); man["model"] = model
    if family != "-": man.update({"family": family, "arch": json.load(open(cfg))})
    if len(sys.argv) > 6: man["build"] = sys.argv[6]
    man["widths"] = formats.widths(man)
    head["__metadata__"]["manifest"] = json.dumps(man)
    raw = json.dumps(head, separators=(",", ":")).encode(); raw += b" " * (-len(raw) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(raw))); o.write(raw); shutil.copyfileobj(f, o, 1 << 24)
print(dst, "family", man.get("family"), "model", model, json.dumps(man["widths"]))
