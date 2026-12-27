"""The token ids of the publisher's own server, vLLM Semantic Router, for `gds tokens --family d3 --expect`: its
`Decision3Model.plan` on a request, with the release's tokenizer and settings and no weights.

  DQ_BUNDLE=<release snapshot> tokens_server.py <semantic-router checkout>/src/model-runtime REQUESTS.jsonl OUT.jsonl TAKEN.jsonl

The server refuses some requests that the release package and `gds` take (a state that is a number, a question with a
field it does not know, ...) and takes an empty question name, so the requests it takes are written to TAKEN.jsonl, to compare those alone. Checked with
the server's commit 5b95c68908b2 (2026-12-27), which holds pull request 6997.
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from vllm_srun.families.decision3 import prompt
from vllm_srun.families.decision3.family import Decision3Model
root = Path(os.environ["DQ_BUNDLE"]); decision = json.loads((root / "decision_config.json").read_text())
prompt.check_chat_template(root)
tok, _ = prompt.load_tokenizer(root)
prompt.check_codes(tok, decision["codes"], decision["token_ids"])
assert not {"prompt_layout", "temperature_by_questions"} & decision.keys(), "a release with a prompt of another kind"


class Prompts(Decision3Model):                       # what `plan` reads of a loaded model
    def __init__(self):
        self.prompts, self.codes, self.temperatures, self.layout = prompt.PromptEncoder(tok), decision["codes"], None, None
        self.limit, self.validated = json.loads((root / "config.json").read_text())["text_config"]["max_position_embeddings"], None


Prompts.__abstractmethods__ = frozenset()
model = Prompts(); n = taken = tokens = 0
with open(sys.argv[3], "w") as out, open(sys.argv[4], "w") as kept:
    for i, line in enumerate(open(sys.argv[2])):
        row = json.loads(line); body = row.get("request", row); n += 1
        if not isinstance(body, dict) or set(body) - {"state", "questions", "model"} or not isinstance(body.get("questions"), dict) or not body["questions"] or "" in body["questions"]: continue
        try: plan = model.plan(body.get("state"), body["questions"])
        except ValueError: continue
        if plan.errors: continue
        rid = row.get("id", str(i)); taken += 1; tokens += sum(len(q.ids) for q in plan.items)
        out.write(json.dumps({"id": rid, "sequences": [{"ids": q.ids, "state": 0, "group": [1] * len(q.ids), "ends": [len(q.ids) - 1]} for q in plan.items],
                              "readouts": [[[j] for j in range(len(q.keys))] for q in plan.items]}) + "\n")
        kept.write(line)
print("requests", n, "taken by the server", taken, "tokens", tokens)
