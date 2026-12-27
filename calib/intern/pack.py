"""Write one configuration as a d1q container (../qwen35_pack.py has the layout): the trunk alone, the answers being read
from the embedding. Text only: no vision tensor is written.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, else the release's own name in lower case"""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats["complete"], "calibration pass not finished"
arch, model_name = dq.arch(); dec = dq.Decider(int(os.environ.get("OMP_NUM_THREADS", "6"))); assert dec.temperature == arch["intern"]["temperature"]
pack.write(dq, dec, dec.model, cfg, name, os.environ.get("DQ_NAME", model_name.lower()), {
    "family": "intern", "arch": arch, "source": f"internlm/{model_name}@{dq.REV}",
    "license": "Apache-2.0 (the release's LICENSE; base model Qwen3.5, Apache-2.0, its LICENSE-QWEN). Modified: weights quantized, vision tower left out",
    "calibration": f"{stats['requests_used']} requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"}, pack.same_rows(stats))
