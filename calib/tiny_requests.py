"""Synthetic request sets and build configurations for tiny.py's model (no real text), into D1_WORK:
calib.jsonl (48 requests), dev.jsonl (3), eval.jsonl (24), configs_final.json.   tiny_requests.py RELEASE_DIR OUT_DIR

The words are drawn from the whole vocabulary. A random model's token embeddings point in unrelated directions, and the
weight solve gives up the directions calibration never saw: with 26 words in the calibration text the 8-bit build sat
0.037 (mean) from float on requests with other words and 0.007 on requests with the same ones."""
import json, os, random, sys
from tokenizers import Tokenizer
rel, out = sys.argv[1:3]; random.seed(5)
tok = Tokenizer.from_file(os.path.join(rel, "tokenizer.json")); size = tok.get_vocab_size(with_added_tokens=False)


def text(n):
    return " ".join(w for w in (tok.decode([random.randrange(300, size)]).strip() for _ in range(n)) if w and "\ufffd" not in w) or "nothing"


def request(i, n):
    qs = {f"q{k}": {"type": "noul", "instructions": f"Does it mention {text(3)}?"} for k in range(random.randint(1, 18))}
    qs["c"] = {"type": "choice", "instructions": "Pick one", "criteria": {f"{text(1)} {k}": None if k % 2 else text(4) for k in range(random.randint(2, 40))}}
    qs["s"] = {"type": "score", "instructions": "How urgent?", "criteria": [text(1) for _ in range(random.randint(2, 10))]}
    return {"state": text(n) if i % 3 else {"claim": text(n // 2), "n": i, "items": [text(5), 1.5, None]}, "questions": qs}


for name, count, low, high in (("calib", 48, 5, 700), ("dev", 3, 20, 200), ("eval", 24, 5, 900)):
    with open(os.path.join(out, name + ".jsonl"), "w") as f:
        for i in range(count):
            r = request(i, random.randint(low, high))
            f.write(json.dumps({"id": f"{name}-{i}", "purpose": "synthetic", "state_chars": len(json.dumps(r["state"])), "request": r}) + "\n")
json.dump({"w8a8": {"default": [8, 8]}, "mixB": {"default": [8, 8], "overrides": [["L[34]\\.(ffn|conv)", [4, 4]]]}, "w4a4": {"default": [4, 4]}},
          open(os.path.join(out, "configs_final.json"), "w"))
