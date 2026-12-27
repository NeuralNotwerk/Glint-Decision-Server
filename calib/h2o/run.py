"""Runs one of ../decider4b's scripts on this family's adapter (dq.py here): the trunk, its GEMM inputs and the solver are
the same, so the scripts are not copied.

  DQ_BUNDLE=<release snapshot> DQ_WORK=<work folder> run.py SCRIPT [ARGS...]
  SCRIPT: calibrate | build | golden | evalq | ref | eq | ablate      (each script's own docstring has its arguments)"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dq  # noqa: F401  registers this adapter as `dq` before the script imports one
name = sys.argv[1]; path = os.path.join(os.path.dirname(HERE), "decider4b", name + ".py")
if name not in ("calibrate", "build", "golden", "evalq", "ref", "eq", "ablate"): sys.exit(__doc__)
sys.argv = [path] + sys.argv[2:]
runpy.run_path(path, run_name="__main__")
