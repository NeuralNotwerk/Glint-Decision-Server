"""Reference answers: the release's own processor and DecisionModel in float32.

  ref.py THREADS REQUESTS.jsonl OUT.jsonl
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
dec = dq.SenseNova(int(sys.argv[1])); dq.stream(dec)
dq.answer_all(dec, dq.read_rows(sys.argv[2]), sys.argv[3], log="ref")
print("done")
