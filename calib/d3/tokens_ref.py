"""The release's own token ids for a request file, for `gds tokens --family d3 --expect`. Loads no weights.
Control tokens spelled out in caller text are read as characters; with DQ_CONTROLS=release, as the package itself does.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
model = dq.prompter(); n = refused = tokens = 0
with open(sys.argv[2], "w") as f:
    for i, line in enumerate(open(sys.argv[1])):
        row = json.loads(line); rid = row.get("id", str(i)); n += 1
        try:
            asked = dq.prepare(model, row.get("request", row))
            f.write(json.dumps({"id": rid, "sequences": [{"ids": ids, "state": 0, "group": [1] * len(ids), "ends": [len(ids) - 1]} for _, _, ids in asked],
                                "readouts": [[[j] for j in range(len(q.keys))] for _, q, _ in asked]}) + "\n")
            tokens += sum(len(ids) for _, _, ids in asked)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1
print("requests", n, "refused", refused, "tokens", tokens)
