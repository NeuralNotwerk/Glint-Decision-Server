"""Runs one of ../sensenova's scripts on this family's adapter (dq.py here): the trunk, its GEMM inputs, the solver and
the container are the same, so the scripts are not copied.

  DQ_BUNDLE=<release snapshot> DQ_WORK=<work folder> run.py SCRIPT [ARGS...]
  SCRIPT: calibrate | calibrate_layers | build | pack | golden | evalq | ref      (each script's own docstring has its arguments)
          eq THREADS 8 OUT      ../decider4b's channel equalisation, without DQ_STREAM; then build, pack and golden with DQ_EQ=OUT"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dq  # noqa: F401  registers this adapter as `dq` before the script imports one
name = sys.argv[1] if len(sys.argv) > 1 else ""
if name not in ("calibrate", "calibrate_layers", "build", "pack", "golden", "evalq", "ref", "eq"): sys.exit(__doc__)
path = os.path.join(os.path.dirname(HERE), "decider4b" if name == "eq" else "sensenova", name + ".py"); sys.argv = [path] + sys.argv[2:]
runpy.run_path(path, run_name="__main__")
