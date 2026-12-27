"""A copy of a packed decider file that answers yes/no questions at another temperature. No weight changes.

  retemper.py IN.d1q.safetensors OUT.d1q.safetensors TEMPERATURE

decider-2b ships 0.05, chosen for a benchmark: nearly every yes/no answer reads 0 or 1. Its author's calibrated value is
3.185. Only `arch.decider.temperature_by_type.noul` of the manifest is changed; needs nothing but Python."""
import json, shutil, struct, sys
src, dst, t = sys.argv[1], sys.argv[2], float(sys.argv[3]); assert t > 0 and src != dst
with open(src, "rb") as f, open(dst, "wb") as o:
    head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])); man = json.loads(head["__metadata__"]["manifest"])
    assert man["family"] == "decider", "not a decider file"
    old = man["arch"]["decider"]["temperature_by_type"]["noul"]; man["arch"]["decider"]["temperature_by_type"]["noul"] = t
    head["__metadata__"]["manifest"] = json.dumps(man); h = json.dumps(head, separators=(",", ":")).encode(); h += b" " * (-(8 + len(h)) % 64)
    o.write(struct.pack("<Q", len(h)) + h); shutil.copyfileobj(f, o, 1 << 24)
print(f"{dst}: noul temperature {old} -> {t}")
