"""The release's own token ids for a request file, for `gds tokens --expect`.

  tokens_ref.py RELEASE_DIR REQUESTS.jsonl OUT.jsonl

Runs the release's prompt code (prompt.py, attention.pack_set, runner.SlotReader._sequences) with its tokenizer and
no model: per request, every packed sequence (ids, state length, each token's question, answer positions) and every
question's answer tokens. RELEASE_DIR is the snapshot folder; it is imported as a package, so its relative imports work."""
import sys, os, json, importlib.util, types
rel, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("d1rel", os.path.join(rel, "__init__.py"), submodule_search_locations=[rel])
pkg = types.ModuleType("d1rel"); pkg.__path__ = [rel]; pkg.__spec__ = spec; sys.modules["d1rel"] = pkg
import importlib
runner, prompt = importlib.import_module("d1rel.runner"), importlib.import_module("d1rel.prompt")
importlib.import_module("d1rel.lfm3")  # registers the answer lead
from transformers import AutoTokenizer
cfg = json.load(open(os.path.join(rel, "config.json")))
tok = AutoTokenizer.from_pretrained(rel, trust_remote_code=False)

class Reader(runner.SlotReader):
    def __init__(self):
        self.tokenizer = tok
        self.bos = tok.bos_token if isinstance(tok.bos_token, str) else ""
        self.lead = prompt.default_lead(cfg["model_type"], tok)
        self.state_style, self.system, self.option_style = prompt.DEFAULT_STATE_STYLE, prompt.DEFAULT_SYSTEM, "desc"
        self.processor = None
        self._serve(types.SimpleNamespace(**{k: v for k, v in cfg.items() if k.startswith("d1_")}))
r = Reader(); n = 0
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row)
        qs = [prompt.as_question(q) for q in req["questions"].values()]
        for q in req["questions"].values(): prompt.check_question(q, tok)
        seqs = r._sequences([(req.get("state"), qs, [])])
        f.write(json.dumps({"id": row.get("id", str(i)),
                            "sequences": [{"ids": s[2], "state": s[3], "group": s[4], "ends": [e[0] for e in s[5]]} for s in seqs],
                            "readouts": [prompt.readout_ids(tok, q) for q in qs]}) + "\n"); n += 1
print("requests", n, "lead", repr(r.lead), "bos", repr(r.bos), "set_size", r.set_size, "attention", r.attention)
