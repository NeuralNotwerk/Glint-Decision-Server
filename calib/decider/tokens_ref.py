"""The release's own token ids for a request file, for `gds tokens --family decider --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's server code (decider.serve: S1Req, prepare, check_size) with its tokenizer and no model. Per request:
its rows as one packed sequence (the context once, then what each row adds), the context's length, each token's row (-1 on the
context), every question's answer position (a score judged level by level: its last level's), and per option the label
tokens read there. A refused request is written as {"id", "refused"}; `gds` must refuse it too."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
from decider.prompt import letter_ids
src, out = sys.argv[1], sys.argv[2]
tok = dq.tokenizer(); serve = dq.settings(); lab = letter_ids(tok); n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try:
            rqs, index, items, c, _ = dq.prepare(tok, req, serve)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        ids = list(items[0]["ids"][:c]); group = [-1] * c; end = []
        for k, it in enumerate(items):
            assert it["ids"][:c] == ids[:c] and it["slots"] == [len(it["ids"]) - 1]
            ids += it["ids"][c:]; group += [k + 1] * (len(it["ids"]) - c); end.append(len(ids) - 1)
        ends = [end[s + k - 1] for _, _, s, k in index]
        read = [[lab[:2]] * k if kind == "iso" else [[t] for t in lab[:items[s]["nopts"][0]]] for _, kind, s, k in index]
        tokens += len(ids)
        f.write(json.dumps({"id": rid, "sequences": [{"ids": ids, "state": c, "group": group, "ends": ends}], "readouts": read}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
