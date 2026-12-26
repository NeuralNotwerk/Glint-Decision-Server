"""Reference answers: the release's code in full precision (float32 holds its bfloat16 weights exactly), HF
transformers, CPU.   ref.py THREADS REQUESTS.jsonl OUT.jsonl     Library versions go to OUT.jsonl.versions"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
dec = lq.Decider(int(sys.argv[1]))
json.dump({**lq.versions(), "source": f"{lq.REPO}@{lq.REV}", "dtype": "float32", "device": "cpu"}, open(sys.argv[3] + ".versions", "w"))
lq.answer_all(dec, lq.read_rows(sys.argv[2]), sys.argv[3], log="ref")
print("done", lq.versions())
