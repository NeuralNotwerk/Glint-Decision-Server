"""Write a SenseNova d1q container (../qwen35_pack.py has the layout) and verify it on read-back. ../pplx/run.py runs
this script for that family: what the manifest says of the family comes from `dq`.

  pack.py CONFIGS.json NAME -> $DQ_WORK/builds/<$DQ_NAME, or dq.NAME>-<NAME>.d1q.safetensors
The embedding and the separate answer head are stored in one type, float32, because the host joins them into one table.
The manifest names the family, architecture, build and calibration set.
"""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats.get("complete"), "calibration pass not finished"; cal = dq.calibration_id(stats)
dec = dq.SenseNova(8)
def check(linear, solved, group): assert solved.get("calibration") == cal, f"{linear}: solved against calibration {solved.get('calibration')}, the statistics here are {cal}; run build.py again"
# keep the release's own configuration: the family reads both the text trunk and the separate head from it
arch = dq.config(); arch["model_type"] = dq.ARCH
pack.write(dq, dec, dec.model.model.language_model, cfg, name, os.environ.get("DQ_NAME", dq.NAME), {
    "family": dq.FAMILY, "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "license": dq.LICENSE, "float": pack.FLOAT + ", separate 255-row lm_head",
    "calibration_id": cal, "calibration": f"{stats['requests_used']} real requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused); GPTQ, no rounded tensor"},
    check, head={"lm_head.weight": dec.model.lm_head.weight}, wide=("embed_tokens.weight", "in_proj_ab.weight", "linear_attn.norm.weight"))
