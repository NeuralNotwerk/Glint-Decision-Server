"""The release's own sequences for a request file, for `gds tokens --family pplx --expect`. Loads no weights.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl
Any exception of the release's encoder counts as a refusal (it fails on some malformed requests without a message of its
own), except for the names listed in KEEP, which would be a fault of this script."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
import tokenizers, transformers
KEEP = (ImportError, AssertionError, MemoryError, OSError)
plan = dq.encoder(); n = refused = tokens = 0
with open(sys.argv[2], "w") as f:
    for i, line in enumerate(open(sys.argv[1])):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try:
            chunks = plan(req)
        except KEEP: raise
        except Exception as e:
            f.write(json.dumps({"id": rid, "refused": f"{type(e).__name__}: {e}"[:200]}) + "\n"); refused += 1; continue
        seqs = [{"ids": c.input_ids.tolist(), "state": 0, "group": [1] * len(c.input_ids), "ends": c.markers.tolist()} for c in chunks]
        assert [k for c in chunks for k in c.keys] == list(req["questions"])
        f.write(json.dumps({"id": rid, "sequences": seqs, "readouts": [[[j] for j in range(n)] for c in chunks for n in c.counts]}) + "\n")
        tokens += sum(len(s["ids"]) for s in seqs)
print("requests", n, "refused", refused, "tokens", tokens, "| transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
