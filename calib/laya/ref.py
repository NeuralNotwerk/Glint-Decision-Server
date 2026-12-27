"""Reference answers: the release's own forward pass (float32, its padded batch of a request's questions) on CPU, and
beside them <OUT>.versions.json, the library versions they were made with.   ref.py THREADS REQUESTS.jsonl OUT.jsonl"""
import sys, os, json, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, torch, transformers, tokenizers, safetensors, numpy
lq.answer_all(lq.Laya(int(sys.argv[1])), lq.read_rows(sys.argv[2]), sys.argv[3], log="ref", release=True)
json.dump({"source": f"{lq.REPO}@{lq.REV}", "python": platform.python_version(), **{m.__name__: m.__version__ for m in (torch, transformers, tokenizers, safetensors, numpy)}},
          open(sys.argv[3] + ".versions.json", "w"), indent=1)
print("done")
