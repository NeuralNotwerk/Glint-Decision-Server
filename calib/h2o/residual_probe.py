"""Which hidden state the calibration head was fitted on: the release names layers 10/16/21/26 but not whether that is
the value before or after the layer. For a few requests, the residual stream at every depth, standardised with the
head's own mean and spread: the depth it was fitted on is the one whose mean correlates best with the head's.
Result on 17 reads: r is largest at depth = the layer number for all four, so "layer N" is the stream after N layers;
the release's engine (h2oai/vllm a36449a1, `_maybe_add_hidden_state`) says the same.

  DQ_BUNDLE=<release snapshot> residual_probe.py THREADS REQUESTS.jsonl      depth d = after d layers (0 = the embedding)"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
import numpy as np
dec = dq.Decider(int(sys.argv[1])); dec.norms = []
for r in dq.read_rows(sys.argv[2]):
    try: print(r["id"], json.dumps(dec.answer(r["request"])["answers"])[:300], flush=True)
    except dq.Refused as e: print(r["id"], "refused", e)
D = torch.stack(dec.norms).double().numpy(); z = np.load(os.path.join(dq.BUNDLE, "calhead_4b_yfr.npz")); d = D.shape[2]
print("reads", D.shape[0])
for k, layer in enumerate(dec.res_layers):
    mu, sd = z["pca_mu"][k * d:(k + 1) * d], z["pca_sd"][k * d:(k + 1) * d]
    ms = {n: float((((D[:, n] - mu) / sd) ** 2).mean()) for n in range(max(layer - 2, 0), min(layer + 4, D.shape[1]))}
    cos = {n: float(np.corrcoef(D[:, n].mean(0), mu)[0, 1]) for n in ms}
    print(f"layer {layer}: " + "  ".join(f"depth {n}: ms {v:.2f} r {cos[n]:.4f}" for n, v in ms.items()))
