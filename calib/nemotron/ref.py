"""Reference answers in full precision on CPU, one layer of the release at a time (dq.Decider).

  ref.py THREADS REQUESTS.jsonl OUT.jsonl              float32 (holds the bfloat16 release exactly)
  ref.py THREADS REQUESTS.jsonl OUT.jsonl --release    the release's own class, NemotronForDecision, in its bfloat16 (17 GB):
                                                       its forward pass and probabilities, to hold the first against"""
import sys, os, json, time, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq, torch, transformers, tokenizers
print("versions", json.dumps({"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "release": dq.REV}))
threads, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if "--release" not in sys.argv:
    dq.answer_all(dq.Decider(threads), dq.read_rows(src), out, log="ref")
else:
    torch.set_num_threads(threads); mod, du = dq.release()
    dtype = getattr(torch, os.environ.get("DQ_DTYPE", "bfloat16"))
    m = mod.NemotronForDecision.from_pretrained(dq.BUNDLE, dtype=dtype).eval(); tok = dq.tokenizer()
    with open(out, "w") as f, torch.inference_mode():
        for r in dq.read_rows(src):
            t = time.time(); answers = {}; n = 0
            try: batches = m.prepare_decisions(r["request"], tokenizer=tok)
            except ValueError as e: print(r["id"], "refused", str(e)[:120]); continue
            for b in batches:
                q = b.questions[0]; n += b.model_inputs["input_ids"].numel()
                answers[q["name"]] = dq.gds_answer(q, m.decide(**b.model_inputs)[0].float().softmax(-1).tolist())
            f.write(json.dumps({"id": r["id"], "answers": answers, "usage": {"input_tokens": n, "output_tokens": 0}, "seconds": round(time.time() - t, 3)}) + "\n"); f.flush()
print("done")
