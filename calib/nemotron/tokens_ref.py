"""The release's own token ids for a request file, for `gds tokens --family nemotron --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's prepare_decisions (its request checks, chat template, control-token sanitizer and label lookup) with
its tokenizer and no model. Per question: the sequence, the state's length (its closing <SPECIAL_101> included), the
position read, and the vocabulary token of every option. A request the release refuses is written as {"id", "refused"};
`gds` must refuse it too."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
src, out = sys.argv[1], sys.argv[2]
tok, cfg = dq.tokenizer(), dq.settings(); n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try: batches = dq.prepare(tok, cfg, req)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        seqs = []
        for b in batches:
            ids = b.model_inputs["input_ids"][0].tolist(); s = ids.index(cfg.state_end_token_id) + 1
            seqs.append({"ids": ids, "state": s, "group": [-1] * s + [1] * (len(ids) - s), "ends": [len(ids) - 1]}); tokens += len(ids)
        f.write(json.dumps({"id": rid, "sequences": seqs, "readouts": [[[t] for t in b.model_inputs["candidate_ids"][0]] for b in batches]}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
