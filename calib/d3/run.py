"""Run one of `calib/sensenova`'s scripts on a d3 release: same trunk, same statistics, solve, container and simulation.

  run.py calibrate|build|golden|evalq|ref ARGUMENTS...      (each script's own header has its arguments; pack.py is d3's own)
"""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import dq                                            # what `import dq` finds in the script from here on
name = sys.argv[1]
assert name in ("calibrate", "build", "golden", "evalq", "ref"), name
assert not os.environ.get("DQ_LAYERS") or name in ("calibrate", "build"), "DQ_LAYERS is for a smoke run of calibrate and build"
script = os.path.join(here, "..", "sensenova", name + ".py")
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
