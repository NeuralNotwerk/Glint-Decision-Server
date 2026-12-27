"""Write one configuration as a d1q container (../qwen35_pack.py has the layout). Text only.

  pack.py CONFIGS.json NAME     ->  $DQ_WORK/builds/<model>-<NAME>.d1q.safetensors (+ .json manifest)
                                    <model> is $DQ_NAME, "h2o-lightning-4b" by default

Beside the trunk: the calibration head's tensors as the release stores them (float32, float64). The manifest's
`arch.h2o` holds the release's serve_config.json and the head's scalars, so a model file needs only the tokenizer
beside it."""
import sys, os, json
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_here, os.path.dirname(_here)]
import dq, numpy as np, torch, qwen35_pack as pack
name = sys.argv[2]; cfg = json.load(open(sys.argv[1]))[name]
stats = json.load(open(os.path.join(dq.WORK, "stats", "meta.json"))); assert stats.get("complete", True), "calibration pass not finished"
dec = dq.Decider(8); arch = dec.model.config.to_dict()
if not arch.get("tie_word_embeddings", True): sys.exit("the labels are read through the embedding table: this release has a head of its own")
if arch.get("model_type") != "qwen3_5_text": sys.exit(f"unexpected trunk {arch.get('model_type')}")
# the calibration head (Y_FR): a linear layer over the answer's features and a projection of the residual stream
meta = json.load(open(os.path.join(dq.BUNDLE, "calhead_4b_yfr.json"))); npz = np.load(os.path.join(dq.BUNDLE, meta["weights"]), allow_pickle=False); d = int(npz["d"])
if int(npz["ep"]) != 0: sys.exit("this calibration head blends in its nets (ep > 0): gds computes the linear part only")
if meta["feature_index"] != [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]: sys.exit("this calibration head reads other features than gds computes")
if (float(npz["zlo"]), float(npz["zhi"])) != (meta["zlo"], meta["zhi"]): sys.exit("the head's limits differ between its two files")
raw = {}
for k in ("pca_mu", "pca_sd", "pca_mean", "pca_comp", "base_mu", "base_sd", "base_th"):
    v = npz[k][:d] if k == "pca_comp" else npz[k]
    assert v.dtype == (np.float32 if k in ("pca_mu", "pca_sd") else np.float64), k
    raw["calhead." + k] = torch.from_numpy(v.copy())
arch["h2o"] = {"serve_config": json.load(open(os.path.join(dq.BUNDLE, "serve_config.json"))),
               "calhead": {"layers": meta["residual"]["layers"], "zlo": meta["zlo"], "zhi": meta["zhi"], "weights_md5": meta["weights_md5"]}}
pack.write(dq, dec, dec.model, cfg, name, os.environ.get("DQ_NAME", "h2o-lightning-4b"), {
    "family": "h2o", "arch": arch, "source": f"{dq.REPO}@{dq.REV}", "license": "Apache-2.0 (the release's; base model Qwen3.5-4B, Apache-2.0)", "float": pack.FLOAT + ", calibration head",
    "calibration": f"{stats['requests_used']} real requests, {stats['tokens']} tokens ({stats['requests_refused']} more refused by the release's own limits); GPTQ, no rounded tensor"},
    pack.same_rows(stats), raw=raw)
