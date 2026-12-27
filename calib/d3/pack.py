"""Write a d3 d1q container (../qwen35_pack.py has the layout) and verify it on read-back.

  pack.py CONFIGS.json NAME -> $DQ_WORK/builds/<DQ_NAME, "d3" by default>-<NAME>.d1q.safetensors
The manifest's `arch` is the release's config.json with its decision_config.json under `decision`. The embedding and the
code matrix are stored in one type, float32, because the host joins them into one table.
"""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats.get("complete"), "calibration pass not finished"; cal = dq.calibration_id(stats)
dec = dq.D3(8)
def check(linear, solved, group): assert solved.get("calibration") == cal, f"{linear}: solved against calibration {solved.get('calibration')}, the statistics here are {cal}; run build.py again"
pack.write(dq, dec, dec.model.model.language_model, cfg, name, os.environ.get("DQ_NAME", "d3"), {
    "family": "d3", "arch": dq.config(), "source": f"{dq.REPO}@{dq.REV}", "license": "Apache-2.0 (the release's; base model Qwen3.5, Apache-2.0)", "float": pack.FLOAT + ", separate 255-row lm_head",
    "calibration_id": cal, "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused); GPTQ, no rounded tensor"},
    check, head={"lm_head.weight": dec.model.lm_head.weight}, wide=("embed_tokens.weight", "in_proj_ab.weight", "linear_attn.norm.weight"))
