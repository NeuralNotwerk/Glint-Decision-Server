"""The release's own token ids for a request file, for `gds tokens --family decider4b --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's request code (jev_runtime.schema.to_record, jev_runtime.model.encode and rows_of, and the checks of
vllm-fast-text/server.py) with its tokenizer and no model. Per request: the packed sequence encode() returns (the
state, then every question's branch), the state length, each token's question (-1 on the state), every question's
decide position, and per option the position of its closing token. A request the release refuses is written as
{"id", "refused"}; `gds` must refuse it too."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
src, out = sys.argv[1], sys.argv[2]
tok = dq.tokenizer(); n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try:
            enc, state, branches, meta = dq.prepare(tok, req)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        # the rows the release feeds its engine are the packed sequence cut at the question boundaries
        at = len(state)
        for b, d, oi in zip(branches, enc["decide_idx"], enc["opt_idx"]):
            assert enc["ids"][at:at + len(b["ids"])] == b["ids"] and d == at + b["decide"] and oi == [at + o for o in b["opts"]]
            at += len(b["ids"])
        assert at == len(enc["ids"]) and enc["pos"][:len(state)] == list(range(len(state)))
        tokens += len(enc["ids"])
        f.write(json.dumps({"id": rid, "sequences": [{"ids": enc["ids"], "state": len(state), "group": [s if s else -1 for s in enc["seg"]],
                                                     "ends": enc["decide_idx"]}],
                            "readouts": [[[o] for o in oi] for oi in enc["opt_idx"]]}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
