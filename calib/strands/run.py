"""Run one of ../decider4b's scripts on this family: the scripts that only use dq's functions need no copy.

  run.py eq|evalq|golden|ablate|gptq_check ARGS...      arguments as each script documents them

`import dq` inside the script gives this folder's dq.py."""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import dq  # noqa: F401  registered as `dq` before the script imports it
name = sys.argv[1]
assert name in ("eq", "evalq", "golden", "ablate", "gptq_check"), name
if name == "gptq_check": assert sys.argv[2:] == ["synthetic"], "its other mode reads decider4b's own release layout"
os.makedirs(os.path.join(dq.WORK, "out"), exist_ok=True)
sys.argv = [os.path.join(here, "..", "decider4b", f"{name}.py")] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
