"""Answers of an integer configuration on a request set (CPU, exact simulation of the integer GEMMs).

  evalq.py THREADS REQUESTS.jsonl CONFIGS.json NAME     ->  $LQ_WORK/out/<requests stem>.<NAME>.jsonl
CONFIGS.json: {"name": {"default": [wbits, abits], "overrides": [["regex on GEMM input name", [w, a]], ...]}}"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
threads, src, name = int(sys.argv[1]), sys.argv[2], sys.argv[4]; cfg = json.load(open(sys.argv[3]))[name]
dec = lq.Decider(threads); q, groups = lq.wrap(dec); lq.install(q, groups, cfg)
lq.answer_all(dec, lq.read_rows(src), os.path.join(lq.WORK, "out", f"{os.path.basename(src).rsplit('.', 1)[0]}.{name}.jsonl"), log=name)
print("done", name)
