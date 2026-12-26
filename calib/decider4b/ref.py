"""Reference answers: the release's request code and backbone in full precision (fp32 holds the bf16 release
exactly), HF transformers, CPU.   ref.py THREADS REQUESTS.jsonl OUT.jsonl"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
dec = dq.Decider(int(sys.argv[1]))
dq.answer_all(dec, dq.read_rows(sys.argv[2]), sys.argv[3], log="ref")
print("done")
