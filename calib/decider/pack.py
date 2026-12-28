"""Write one configuration as a d1q container (../qwen35_pack.py has the layout): the trunk alone, the answers being read
from the embedding.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, the last part of $DQ_REPO by default

The manifest's arch carries the release's config.json and, as arch.decider, what decider_config.json decides of a
request and its answer."""
import sys, os, re, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
meta_path = os.path.join(dq.WORK, "stats", "meta.json"); stats = json.load(open(meta_path)); assert stats["complete"], "calibration pass not finished"
dec = dq.Decider(int(os.environ.get("OMP_NUM_THREADS", "6"))); arch = dec.model.config.to_dict()
s = dec.serve; release = json.load(open(os.path.join(dq.BUNDLE, "decider_config.json"))); assert "by_options" not in s.TEMP_BY_TYPE, "temperature_by_options is not served"
BASE = re.search(r"Qwen/Qwen3\.5-[\d.]+B-Base", release.get("base") or "Qwen/Qwen3.5-2B-Base")[0]      # as the release's own note names it
arch["decider"] = {"version": str(release.get("version", "")), "layout": s.LAYOUT, "schema_first": False, "temperature": s.TEMP, "temperature_by_type": s.TEMP_BY_TYPE,
                   "isolated_levels": s.ISOLATED, "max_state_tokens": s.MAX_STATE_TOKENS, "max_rows": s.MAX_ROWS, "max_row_tokens": s.MAX_ROW_TOKENS, "max_request_tokens": s.MAX_REQUEST_TOKENS}
def check(linear, solved, group):
    if solved["hessian_rows"] != stats["groups"][group]["hessian_rows"] or os.path.getmtime(dq.cache_path(linear, *dq.choose(cfg, group))) < os.path.getmtime(meta_path):
        sys.exit(f"{linear} was solved from another calibration pass; solve it again (run.py build)")
pack.write(dq, dec, dec.model, cfg, name, os.environ.get("DQ_NAME", dq.REPO.split("/")[-1]), {
    "family": "decider", "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "license": f"Apache-2.0 (the release's; base model {BASE}, Apache-2.0)",
    "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits), set {stats['set']}; GPTQ, no rounded tensor"}, check)
