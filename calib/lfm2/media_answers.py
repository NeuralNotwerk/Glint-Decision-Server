"""The release's own answers to requests with pictures, in float32 on the CPU, for `gds check --requests --expect`.

  LQ_BUNDLE=<release snapshot> media_answers.py REQUESTS.jsonl MEDIA_DIR OUT.jsonl

The whole model is loaded, about 14 GB. A request the release refuses is left out, as `gds check` leaves it out."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from media_ref import picture  # before lq, which puts calib/ and its own media_ref first
import lq, torch

src, folder, out = sys.argv[1:4]
dec = lq.Decider(int(os.environ.get("OMP_NUM_THREADS", 8)))
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
with open(out, "a") as f, torch.inference_mode():
    for row in lq.read_rows(src):
        r, t = row["request"], time.time()
        if row["id"] in done: continue
        try:
            qs = lq.questions_of(r); shown = [picture(m, folder) for m in r.get("media") or r.get("images") or []]
            [(probs, read)] = dec.runner.run([(r.get("state"), list(qs.values()), shown)])
        except (RuntimeError, ValueError, KeyError, TypeError) as e: print(f"{row['id']}: refused: {e}"[:300], flush=True); continue
        f.write(json.dumps({"id": row["id"], "answers": {n: lq.gds_answer(q, p) for (n, q), p in zip(qs.items(), probs)}, "usage": {"input_tokens": read, "output_tokens": 0}}) + "\n"); f.flush()
        print(f"{row['id']} {time.time() - t:.1f}s", flush=True)
