"""Answers of an integer configuration on a request set (CPU, exact simulation of the integer GEMMs).

  evalq.py THREADS REQUESTS.jsonl CONFIGS.json NAME     ->  $DQ_WORK/out/<requests stem>.<NAME>.jsonl
CONFIGS.json: {"name": {"default": [wbits, abits], "overrides": [["regex on GEMM input name", [w, a]], ...]}}"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src, name = int(sys.argv[1]), sys.argv[2], sys.argv[4]; cfg = json.load(open(sys.argv[3]))[name]
stem = os.path.basename(src).rsplit(".", 1)[0]
dec = dq.Decider(threads); q, groups = dq.wrap(dec); dq.install(q, groups, cfg)
dq.answer_all(dec, dq.read_rows(src), os.path.join(dq.WORK, "out", f"{stem}.{name}.jsonl"), log=name)
print("done", name)
