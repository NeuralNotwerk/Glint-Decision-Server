"""Reference answers of the float32 model on CPU (fp32 holds the bf16 release exactly), HF transformers.

  ref.py THREADS REQUESTS.jsonl OUT.jsonl            the context once, each row from its cache; the answers in gds' shape
  ref.py THREADS REQUESTS.jsonl OUT.jsonl --release  the release's own Decider.system_one, eager, one full row each, in the
                                                     release's own answer shape (rounded to 4 decimals), and how far the
                                                     first form is from it

The library versions go to OUT.jsonl.versions.json."""
import sys, os, json, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, torch, transformers, tokenizers
from importlib.metadata import version
threads, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
dec = dq.Decider(threads)
json.dump({"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
           "decider-ai": version("decider-ai"), "release": f"{dq.REPO}@{dq.REV}", "dtype": "float32", "threads": threads}, open(out + ".versions.json", "w"), indent=1)
if "--release" not in sys.argv:
    dq.answer_all(dec, dq.read_rows(src), out, log="ref"); print("done"); sys.exit()
from decider.infer import Decider
del dec.model; rel = Decider(dq.BUNDLE, device="cpu", dtype=torch.float32, use_graphs=False); dec.model = rel.m.lm.model
worst = n = refused = 0
with open(out, "w") as f, torch.inference_mode():
    for r in dq.read_rows(src):
        try: ours, meta, _ = dec.probabilities(r["request"])
        except ValueError as e: f.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        a = rel.system_one(r["request"]["state"], r["request"]["questions"]); f.write(json.dumps({"id": r["id"], **a}) + "\n"); f.flush()
        for m, p in zip(meta, ours):
            x = a["answers"][m["id"]]; want = [1 - x["noul"], x["noul"]] if m["type"] == "noul" else list(x["probabilities"].values())
            d = max(abs(u - v) for u, v in zip(p, want)); worst = max(worst, d); n += 1
            if d > 2e-4: print(f"  {r['id']} {m['id']}: {d:.2e}", flush=True)
print(f"{n} answers, {refused} requests refused; largest difference from the release's own answers {worst:.2e} (it rounds to 1e-4)")
