"""Add the fields `gds` reads to pick a model family to a d1q file packed before they existed.

  stamp.py IN.d1q.safetensors OUT.d1q.safetensors RELEASE_CONFIG.json FAMILY MODEL_NAME [BUILD]

Writes `family`, `arch` (the release's config.json), `model` and `build` into the manifest. Tensor bytes are
copied unchanged (only the header grows), so the golden sums of IN hold for OUT."""
import sys, json, struct, shutil
src, dst, cfg, family, model = sys.argv[1:6]
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n))
    man = json.loads(head["__metadata__"]["manifest"])
    man.update({"family": family, "arch": json.load(open(cfg)), "model": model})
    if len(sys.argv) > 6: man["build"] = sys.argv[6]
    head["__metadata__"]["manifest"] = json.dumps(man)
    raw = json.dumps(head, separators=(",", ":")).encode(); raw += b" " * (-len(raw) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(raw))); o.write(raw); shutil.copyfileobj(f, o, 1 << 24)
print(dst, "family", family, "model", model)
