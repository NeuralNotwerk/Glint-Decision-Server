"""The release's own token ids for a request file, for `gds tokens --family h2o --expect`.

  DQ_BUNDLE=<release snapshot> tokens_ref.py REQUESTS.jsonl OUT.jsonl

Runs the release's shim (its per-mode contracts, its state cut, its chat text) with its tokenizer and no model: every
read answers "all options alike", so every question the release could read a second time is read again. Per request: one
sequence a read, first reads then re-reads, and per question the label tokens in the order gds reads them (a yes/no
question's positive option first), then the reading mode. A request the release refuses, or that gds does not serve, is
written as {"id", "refused"}."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
import numpy as np
src, out = sys.argv[1], sys.argv[2]
sh = dq.shim_module(); ch = sys.modules["calhead_head"]; zeros = np.zeros(len(ch.RES_LAYERS) * ch.RES_DIM)
srv = dq.Server(lambda ids, labels: ([-math.log(len(labels))] * len(labels), zeros)); n = refused = tokens = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i)); n += 1
        try: mode, ans = srv.decide(req)
        except dq.Refused as e:
            f.write(json.dumps({"id": rid, "refused": str(e)[:200]}) + "\n"); refused += 1; continue
        c, prompts, qs = srv.shims[mode].c, list(srv.engine.prompts), list(req["questions"].values())
        reads = []
        for (ids, labels), q in zip(prompts, qs):
            if q.get("type", "choice") == "noul":
                t = sh._positive_index(c.options(q)[0]); labels = [labels[t]] + labels[:t] + labels[t + 1:]
            reads.append([[x] for x in labels] + [[dq.MODES.index(mode)]])
        seqs = [{"ids": p, "state": len(p), "group": [-1] * len(p), "ends": [len(p) - 1]} for p, _ in prompts]
        tokens += sum(len(p) for p, _ in prompts)
        f.write(json.dumps({"id": rid, "sequences": seqs, "readouts": reads, "input_tokens": ans["usage"]["input_tokens"]}) + "\n")
print("requests", n, "refused", refused, "tokens", tokens)
