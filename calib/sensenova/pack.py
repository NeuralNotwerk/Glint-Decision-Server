"""Write a SenseNova d1q container (../qwen35_pack.py has the layout) and verify it on read-back.

  pack.py CONFIGS.json NAME -> $DQ_WORK/builds/sensenova-<NAME>.d1q.safetensors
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
# keep the release's `backbone` + `head` shape: the family reads both the text trunk and the separate head from it
arch = dq.config(); arch["model_type"] = "sensenova_decision"
pack.write(dq, dec, dec.model.model.language_model, cfg, name, os.environ.get("DQ_NAME", "sensenova"), {
    "family": "sensenova", "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "license": "Apache-2.0 (the release's; base model Qwen3.5-4B, Apache-2.0)", "float": pack.FLOAT + ", separate 255-row lm_head",
    "calibration_id": cal, "calibration": f"{stats['requests_used']} real requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused); GPTQ, no rounded tensor"},
    check, head={"lm_head.weight": dec.model.lm_head.weight}, wide=("embed_tokens.weight", "in_proj_ab.weight", "linear_attn.norm.weight"))
