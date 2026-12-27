"""Write one configuration as a d1q container (../qwen35_pack.py has the layout): the trunk, and the pointer head in float32.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, "decider-4b" by default"""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats.get("complete", True), "calibration pass not finished"
dec = dq.Decider(int(os.environ.get("DQ_THREADS", 8))); arch = dec.model.config.to_dict(); arch["decider"] = dec.settings
pack.write(dq, dec, dec.model, cfg, name, os.environ.get("DQ_NAME", "decider-4b"), {
    "family": "decider4b", "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "license": "Apache-2.0 (the release's; its Qwen3.5 base model, Apache-2.0)", "float": pack.FLOAT + ", pointer head",
    "calibration": f"{stats['requests_used']} real requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"},
    pack.same_rows(stats), head={"pointer." + k: v for k, v in dec.head.state_dict().items()})
