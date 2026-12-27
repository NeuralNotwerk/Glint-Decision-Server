"""Reference answers: the release's own engine (`SystemOneEngine.evaluate`, adapter applied by PEFT at run time as the
release does), float32 on CPU.   ref.py THREADS REQUESTS.jsonl OUT.jsonl

Written in the shape gds answers in, from the probabilities before the release rounds them to four digits. The release
also shapes them differently (a score is the expected level, confidence is a formula of its own): "release" on each
line holds its own answers. OUT.jsonl.versions records the library versions."""
import sys, os, json, time, torch
import importlib.metadata as md
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
torch.set_num_threads(int(sys.argv[1]))
from strands_decider import infer
from strands_decider.schema import SystemOneRequest
json.dump({"release": f"{dq.REPO}@{dq.REV}", "torch_threads": int(sys.argv[1]), **{p: md.version(p) for p in ("torch", "transformers", "peft", "tokenizers", "pydantic", "safetensors")}}, open(sys.argv[3] + ".versions", "w"))
engine = infer.load_engine(dq.BUNDLE, device="cpu"); seen = []; shape = infer.to_answer
def to_answer(rq, probs, **kw): seen.append((rq, probs)); return shape(rq, probs, **kw)
infer.to_answer = to_answer
rows = dq.read_rows(sys.argv[2]); t0 = time.time(); n = refused = 0
with open(sys.argv[3], "w") as f, open(sys.argv[3] + ".refused", "w") as fr:
    for i, r in enumerate(rows):
        seen.clear(); t = time.time()
        try: req = SystemOneRequest(**r["request"]); out = engine.evaluate(req)
        except ValueError as e: fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        answers = {name: dq.gds_answer(dq.answer_meta(name, rq.kind, rq.slot_labels, req.questions[name]), p) for name, (rq, p) in zip(req.questions, seen, strict=True)}
        f.write(json.dumps({"id": r["id"], "answers": answers, "release": out.model_dump()["answers"], "usage": out.usage.model_dump(), "seconds": round(time.time() - t, 3)}) + "\n"); f.flush(); n += 1
        if i % 10 == 0: print(f"ref {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
print("done", n, "answered", refused, "refused")
