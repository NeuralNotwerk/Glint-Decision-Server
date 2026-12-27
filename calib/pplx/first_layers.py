"""The first N layers of a release as a release of their own: a test of the real shapes and weights in little memory.
Its answers mean nothing.   DQ_BUNDLE=<release snapshot> first_layers.py OUT_DIR N      (weights copied as they are)"""
import glob, json, os, re, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file
src, out, n = os.environ["DQ_BUNDLE"], sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True); keep = {}
for p in glob.glob(os.path.join(src, "model*.safetensors")):
    with safe_open(p, "pt") as f:
        for k in f.keys():
            m = re.search(r"language_model\.layers\.(\d+)\.", k)
            if not m or int(m[1]) < n: keep[k] = f.get_tensor(k)
save_file(keep, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
for name in os.listdir(src):
    p = os.path.join(src, name)
    if name in ("source", "thx02"): shutil.copytree(p, os.path.join(out, name), dirs_exist_ok=True)
    elif name == "readout.safetensors" or name.endswith((".json", ".jinja")) and name not in ("model.safetensors.index.json", "release-manifest.json"): shutil.copy(p, os.path.join(out, name))
c = json.load(open(os.path.join(src, "config.json"))); t = c.get("backbone_config", c)["text_config"]
t["num_hidden_layers"], t["layer_types"] = n, t["layer_types"][:n]; json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out, len(keep), "tensors", sum(v.numel() for v in keep.values()), "parameters")
