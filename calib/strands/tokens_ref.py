"""The release's own token ids for a request file, for `gds tokens --family strands --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl [MAX_TOKENS=32768]

Runs the release's package with its tokenizer and no model. Per request, per pass (dq.passes): the state and the
questions behind it, the state length, each token's question (-1 on the state), each question's last position; and per
option the position it is read at. A request the release refuses is written as {"id", "refused"}; `gds` must refuse it
too."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
src, out = sys.argv[1], sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else dq.MAX_TOKENS
tok = dq.tokenizer(); window = dq.release_config()["max_length"]; n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try:
            state, qs, options, _ = dq.prepare(tok, req, window)
        except (ValueError, TypeError) as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        seqs, reads = [], []
        for part in dq.passes(state, qs, limit):
            s = {"ids": list(state), "state": len(state), "group": [-1] * len(state), "ends": []}
            for j, k in enumerate(part):
                reads.append([[len(s["ids"]) + o] for o in options[k]])
                s["ids"] += qs[k]; s["group"] += [j + 1] * len(qs[k]); s["ends"].append(len(s["ids"]) - 1)
            seqs.append(s); tokens += len(s["ids"])
        f.write(json.dumps({"id": rid, "sequences": seqs, "readouts": reads}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
