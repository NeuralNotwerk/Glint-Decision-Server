"""The releases' own answers to requests with pictures, in float32 on the CPU, for `gds check --requests --expect`.

  qwen35_media_answers.py FAMILY RELEASE_DIR REQUESTS.jsonl MEDIA_DIR OUT.jsonl [VISION.safetensors]

Everything is the release's own code (`answerer` in `media_adapters/FAMILY.py`): its processor, its tower, its trunk and
its read-out. The whole model is loaded: about 10 GB for a 2B release, 20 GB for a 4B one. VISION is the packed file of a
release that ships no tower with its text model. A request the release refuses is left out, as `gds check` leaves it out.
MEDIA_DEVICE=cuda runs the layers of the trunk and of the tower there, still in float32 (19 GB for a 4B release)."""
import gc, importlib, json, os, sys, time
import torch
from torch.utils._pytree import tree_map
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_media_ref import parted
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))

family, release, requests, folder, out = sys.argv[1:6]
answer = importlib.import_module(f"media_adapters.{family}").answerer(release, *sys.argv[6:7])
def place(device):
    """The layers of the text trunk and of the tower on `device`: arguments go there, a stack's last output comes back."""
    models = [m for m in gc.get_objects() if isinstance(m, torch.nn.Module)]
    stacks = [m.layers for m in models if type(m).__name__.endswith("TextModel")] + [m.blocks for m in models if type(m).__name__.endswith("VisionModel")]
    assert len(stacks) == 2, f"{len(stacks)} stacks of layers, not a trunk and a tower"
    there = lambda t: t.to(device) if isinstance(t, torch.Tensor) else t; back = lambda t: t.cpu() if isinstance(t, torch.Tensor) else t
    def on(real, last):
        def forward(*a, **k):
            y = real(*tree_map(there, a), **tree_map(there, k)); return tree_map(back, y) if last else y
        return forward
    for layers in stacks:
        for l in layers: l.to(device); l.forward = on(l.forward, l is layers[-1])
if os.environ.get("MEDIA_DEVICE"): place(os.environ["MEDIA_DEVICE"])
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
with open(out, "a") as f, torch.inference_mode():
    for line in open(requests):
        row = json.loads(line); t = time.time()
        if row["id"] in done: continue
        try: got = answer(*parted(row["request"], folder))
        except (ValueError, KeyError, TypeError) as e: print(f"{row['id']}: refused: {e}"[:300], flush=True); continue
        f.write(json.dumps({"id": row["id"], **got}) + "\n"); f.flush()
        print(f"{row['id']} {time.time() - t:.1f}s", flush=True)
