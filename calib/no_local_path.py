"""Take the place a release lay on the machine that packed it (`arch._name_or_path`) out of a packed file. No tensor byte changes: both hashes are printed.

  no_local_path.py [--set KEY=TEXT] FILE.d1q.safetensors...

Rewrites each file, and the size and sha256 in the .json beside it; --set corrects one text field of the manifest as
well. Needs nothing but Python."""
import hashlib, json, os, struct, sys
def digest(f, h):
    while c := f.read(1 << 24): h.update(c)
    return h.hexdigest()
args = sys.argv[1:]; put = dict([args[1].split("=", 1)]) if args[:1] == ["--set"] else {}
for p in args[2 if put else 0:]:
    with open(p, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])); at = f.tell(); before = digest(f, hashlib.sha256())
        man = json.loads(head["__metadata__"]["manifest"]); assert all(k in man for k in put)
        if man.get("arch", {}).pop("_name_or_path", None) is None and all(man[k] == v for k, v in put.items()): print(p, "needs no change"); continue
        man.update(put); head["__metadata__"]["manifest"] = json.dumps(man); h = json.dumps(head, separators=(",", ":")).encode(); h += b" " * (-(8 + len(h)) % 64)
        f.seek(at)
        with open(p + ".new", "wb") as o:
            o.write(struct.pack("<Q", len(h)) + h)
            while c := f.read(1 << 24): o.write(c)
    with open(p + ".new", "rb") as f:
        f.seek(8 + len(h)); after = digest(f, hashlib.sha256()); f.seek(0); whole = digest(f, hashlib.sha256())
    assert after == before; os.replace(p + ".new", p); side = p[:-len(".safetensors")] + ".json"
    if os.path.exists(side):
        j = json.load(open(side)); j.get("arch", {}).pop("_name_or_path", None); j.update(put); j["sha256"] = whole; j["bytes"] = os.path.getsize(p); json.dump(j, open(side, "w"), indent=1)
    print(os.path.basename(p), "tensor bytes", before[:16], "=", after[:16], "file", whole, os.path.getsize(p), flush=True)
