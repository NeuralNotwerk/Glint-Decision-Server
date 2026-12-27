"""The release's own token ids for a request file, for `gds tokens --family intern --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's `validate_request` and `HFBackend.encode` (its compile step, chat template and tokenizer) with no
model. Per request: the ids, every question's answer position (the token before its <decision>), and the tokens of its
answer symbols. A request the release refuses, or one of the few `gds` refuses on purpose (dq.gds_refuses; the reason
starts with "gds:"), is written as {"id", "refused"}."""
import collections, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
import tokenizers, transformers
src, out = sys.argv[1], sys.argv[2]
t = dq.Text(); n = tokens = 0; refused = collections.Counter()
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try: compiled, ids, ends = t.encode(req)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused["gds" if str(e).startswith("gds:") else "release"] += 1; continue
        assert all(ids[e + 1] == t.backend.marker_id for e in ends)
        read = [[[t.symbols[t.mod.ANSWER_SYMBOLS.index(s)]] for s in compiled.symbols[k]] for k in compiled.fields]
        f.write(json.dumps({"id": rid, "sequences": [{"ids": ids, "state": len(ids), "group": [-1] * len(ids), "ends": ends}], "readouts": read}) + "\n"); tokens += len(ids)
print("requests", n, "refused", dict(refused), "tokens", tokens, "transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
