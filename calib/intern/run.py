"""Run one of ../decider4b's scripts on this family's adapter (`dq.py` here, which that script then imports).

  run.py build THREADS 8 8 [NAME_REGEX]            run.py golden CONFIGS.json NAME REQUESTS.jsonl REQUEST_ID
  run.py evalq THREADS REQUESTS.jsonl CONFIGS.json NAME
  run.py eq THREADS 8 [OUT]                        run.py ablate THREADS REQUESTS.jsonl CONFIGS.json NAME TAG ACT_FLOAT [WEIGHT_FLOAT]
  run.py ref THREADS REQUESTS.jsonl OUT.jsonl     run.py floor THREADS REQUESTS.jsonl OUT.jsonl float bf16 | CONFIGS.json:NAME NOISE"""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import dq  # noqa: E402,F401  registered as `dq` before the script asks for it
name = sys.argv[1]; assert name in ("build", "golden", "evalq", "eq", "ablate", "ref", "floor"), name
sys.argv = [name + ".py"] + sys.argv[2:]
os.makedirs(os.path.join(dq.WORK, "builds"), exist_ok=True); os.makedirs(os.path.join(dq.WORK, "out"), exist_ok=True)
runpy.run_path(os.path.join(os.path.dirname(here), "decider4b", name + ".py"), run_name="__main__")
