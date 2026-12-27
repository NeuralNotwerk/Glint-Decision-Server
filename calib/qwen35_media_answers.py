"""The releases' own answers to requests with pictures, in float32 on the CPU, for `gds check --requests --expect`.

  qwen35_media_answers.py FAMILY RELEASE_DIR REQUESTS.jsonl MEDIA_DIR OUT.jsonl [VISION.safetensors]

Everything is the release's own code (`answerer` in `media_adapters/FAMILY.py`): its processor, its tower, its trunk and
its read-out. The whole model is loaded: about 10 GB for a 2B release, 20 GB for a 4B one. VISION is the packed file of a
release that ships no tower with its text model. A request the release refuses is left out, as `gds check` leaves it out."""
import importlib, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_media_ref import parted
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))

family, release, requests, folder, out = sys.argv[1:6]
answer = importlib.import_module(f"media_adapters.{family}").answerer(release, *sys.argv[6:7])
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
with open(out, "a") as f, torch.inference_mode():
    for line in open(requests):
        row = json.loads(line); t = time.time()
        if row["id"] in done: continue
        try: got = answer(*parted(row["request"], folder))
        except (ValueError, KeyError, TypeError) as e: print(f"{row['id']}: refused: {e}"[:300], flush=True); continue
        f.write(json.dumps({"id": row["id"], **got}) + "\n"); f.flush()
        print(f"{row['id']} {time.time() - t:.1f}s", flush=True)
