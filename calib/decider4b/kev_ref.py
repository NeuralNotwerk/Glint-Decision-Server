"""The release's own answers for a kev adapter release: kev.checkpoint's loader (transformers + peft) in float32 on CPU
and DecisionModel.probs, one causal row per question. The truth that dq.py's merged model and `gds` are held to.

  kev_ref.py THREADS REQUESTS.jsonl OUT.jsonl      answers in the shape `gds` serves, OUT.jsonl.refused for refusals,
                                                   OUT.jsonl.weights.json = versions and a sha256 per merged tensor
  kev_ref.py --weights OUT.jsonl.weights.json      the same hashes of the model dq.py loads, compared (no answers)

Environment as kev_release.py; the base is found by the name and revision in head.pt (HF_HOME, HF_HUB_OFFLINE=1)."""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, dq, kev_release as kr


def hashes(model): return {k: hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k, v in model.state_dict().items()}


if sys.argv[1] == "--weights":
    want = json.load(open(sys.argv[2]))["weights"]; got = hashes(dq.Decider(int(os.environ.get("DQ_THREADS", 6))).model)
    bad = [k for k in sorted(want.keys() | got.keys()) if want.get(k) != got.get(k)]
    print(f"{len(got)} tensors, {len(bad)} differ from the release's merge", bad[:5]); sys.exit(bool(bad))
torch.set_num_threads(int(sys.argv[1])); kr.runtime()
from kev import checkpoint
import transformers, peft
_, model = checkpoint.Checkpoint(kr.BUNDLE).load("cpu"); tok = kr.tokenizer(); t0 = time.time()
json.dump({"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "temperature": model.head.temperature,
           "weights": hashes(model.lm)}, open(sys.argv[3] + ".weights.json", "w"), indent=1)
with open(sys.argv[3], "w") as f, open(sys.argv[3] + ".refused", "w") as fr, torch.inference_mode():
    for i, r in enumerate(dq.read_rows(sys.argv[2])):
        try: enc, state, branches, meta = kr.prepare(tok, r["request"])
        except ValueError as e: fr.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); continue
        t = time.time(); p = [x.tolist() for x in model.probs(enc)]
        f.write(json.dumps({"id": r["id"], "answers": {m["id"]: dq.gds_answer(m, x) for m, x in zip(meta, p)},
                            "usage": {"input_tokens": len(enc["ids"]), "output_tokens": 0}, "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
        print(f"ref {i + 1} {len(enc['ids'])} tokens {time.time() - t0:.0f}s", flush=True)
print("done")
