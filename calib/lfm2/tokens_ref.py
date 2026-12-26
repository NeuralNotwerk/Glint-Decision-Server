"""The release's own token ids for a request file, for `gds tokens --family lfm2 --expect`.

  LQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's runner (runner.SystemOne.run and its prompt code) with its tokenizer, a recorder in the model's
place: what is written is exactly what the release hands its model, and per question the answer tokens. A request the
release refuses is written as {"id", "refused"}; `gds` must refuse it too."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
src, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(lq.BUNDLE, "config.json"))); tok = lq.tokenizer(); model = lq.Recorder(cfg)
runner = lq.release("runner").SystemOne(model=model, tokenizer=tok, device="cpu"); prompt = lq.release("prompt"); n = refused = tokens = 0
with open(out, "w") as f:
    for r in lq.read_rows(src):
        n += 1; model.calls.clear()
        try:
            qs = list(lq.questions_of(r["request"]).values()); [(probs, read)] = runner.run([(r["request"].get("state"), qs, ())])
        except (RuntimeError, ValueError, KeyError, TypeError) as e:
            f.write(json.dumps({"id": r["id"], "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        # over its token budget the release reads the state again for the further questions: one sequence here
        trunk, rows = model.calls[0]
        for t, more in model.calls[1:]: assert t == trunk; rows = rows + more
        s = lq.sequence(trunk, rows); assert len(s["ids"]) == read and len(s["ends"]) == len(qs); tokens += read
        f.write(json.dumps({"id": r["id"], "sequences": [s], "readouts": [prompt.readout_ids(tok, q) for q in qs]}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens, "bos", repr(runner.bos), "lead", repr(runner.lead), lq.versions())
