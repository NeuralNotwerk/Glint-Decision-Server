"""The release's own token ids for a request file, for `gds tokens --family sensenova --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl
Each question is an independent complete sequence; readouts are head row indices.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
src, out = sys.argv[1], sys.argv[2]
proc = dq.processor(); n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try:
            encoded = list(proc.encode(req))
            sequences, readouts = [], []
            for qid, q in encoded:
                ids = q.inputs["input_ids"][0].tolist()
                sequences.append({"ids": ids, "state": 0, "group": [1] * len(ids), "ends": [len(ids) - 1]})
                readouts.append([[j] for j in range(len(q.keys))])
                tokens += len(ids)
            f.write(json.dumps({"id": rid, "sequences": sequences, "readouts": readouts}) + "\n")
        except (ValueError, TypeError) as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1
print("requests", n, "refused", refused, "tokens", tokens)
