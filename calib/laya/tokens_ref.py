"""The release's own token ids for a request file, for `gds tokens --family laya --expect`.

  LQ_BUNDLE=<checkpoint folder> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's build_sequence (rl_common.py) with its tokenizer and no model. The release makes one row per
question; they are written as `gds` packs them: whole questions one after another, a new pass when the next would
take it past lq.PACK rows. Per pass: ids, each token's question in it (from 1), each question's last row; per
question, each option's [MASK] row. Refusals (the shared contract's, and options that do not fit) are {"id", "refused"}."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
tok, cfg = lq.tokenizer(), lq.config(); n = refused = tokens = 0
with open(sys.argv[2], "w") as f:
    for i, line in enumerate(open(sys.argv[1])):
        row = json.loads(line); rid = row.get("id", str(i)); n += 1
        try: prep = lq.prepare(tok, cfg, row.get("request", row))
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        passes, readouts = [], []
        for _, _, ids, markers in prep:
            if not passes or len(passes[-1]["ids"]) + len(ids) > lq.PACK: passes.append({"ids": [], "state": 0, "group": [], "ends": []})
            p = passes[-1]; at = len(p["ids"]); tokens += len(ids)
            p["ids"] += ids; p["group"] += [len(p["ends"]) + 1] * len(ids); p["ends"].append(len(p["ids"]) - 1)
            readouts.append([[at + m] for m in markers])
        f.write(json.dumps({"id": rid, "sequences": passes, "readouts": readouts}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
