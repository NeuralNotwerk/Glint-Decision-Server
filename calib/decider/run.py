"""Run one of the decider4b family's scripts on this family's model: the trunk is the same, so the solver, the
equalisation, the golden file and the integer simulation are too. This folder's dq.py takes the place of theirs.

  run.py SCRIPT ARGS...      SCRIPT: build, eq, golden, evalq, ablate, selftest (../decider4b/<SCRIPT>.py has each one's arguments)

calibrate.py, pack.py, tokens_ref.py, ref.py and tiny.py are this folder's own."""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import dq  # noqa: E402,F401  stays in sys.modules under the name those scripts import
SHARED = ("build", "eq", "golden", "evalq", "ablate", "selftest")
if len(sys.argv) < 2 or sys.argv[1] not in SHARED: sys.exit(__doc__)
path = os.path.join(os.path.dirname(here), "decider4b", sys.argv[1] + ".py"); sys.argv = [path] + sys.argv[2:]
runpy.run_path(path, run_name="__main__")
