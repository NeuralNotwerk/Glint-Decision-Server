"""Write one configuration as a d1q container of the `strands` family (../qwen35_pack.py has the layout): the merged
trunk, and in float32 the head's layer norm beside its two linears (`float.pointer.norm.*`).

  pack.py THREADS CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                            <model> is $DQ_NAME, the release's name by default"""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, qwen35_pack as pack
name = sys.argv[3]; cfg = json.load(open(sys.argv[2]))[name]; meta = dq.stats_meta(); cal = dq.calibration_id(meta)
dec = dq.Decider(int(sys.argv[1])); arch = dec.model.config.to_dict(); c = dec.config
for k in ("_name_or_path", "transformers_version"): arch.pop(k, None)
arch["strands"] = {"head_type": c.head_type, "pointer_dim": dec.head.q.out_features, "max_length": c.max_length, "temperature": c.temperature, "temperature_by_kind": c.temperature_by_kind, "ordinal_smoothing": c.ordinal_smoothing}
def check(linear, solved, group): assert solved["calibration"] == cal, f"{linear}: solved from pass {solved['calibration']}, the statistics here are {cal}; run build.py again"
pack.write(dq, dec, dec.model, cfg, name, os.environ.get("DQ_NAME", dq.REPO.split("/")[-1]), {
    "family": "strands", "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "base": f"{c.base_model if not os.path.isabs(c.base_model) else 'local'}@{c.base_revision}",
    "license": os.environ.get("DQ_LICENSE", "Apache-2.0 (the release's LICENSE.md; base model Qwen3.5-2B-Base, Apache-2.0)"), "float": pack.FLOAT + ", pointer head with its layer norm",
    "changes": "LoRA adapter merged into the base model in float32; trunk linears quantized to integers", "calibration_id": cal,
    "calibration": f"{meta['requests_used']} requests, {meta['tokens']} tokens ({meta['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"},
    check, head={"pointer." + k: v for k, v in dec.head.state_dict().items()})
