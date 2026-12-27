"""Cases for the Rust test of the answer pipeline (src/family/h2o/answer.rs): made-up label scores and residual streams
through the release's own shim, from the first read's probabilities to the served answer.

  DQ_BUNDLE=<release snapshot> answer_cases.py OUT.json        (no model; everything in the output is synthetic)

The calibration head is a random one of the release's form over 2 layers of width 4 with 3 components."""
import sys, os, hashlib, json, shutil, tempfile, numpy as np
src = os.environ["DQ_BUNDLE"]; tmp = tempfile.mkdtemp(); r = np.random.default_rng(7); W, d, X = 8, 3, 15
for f in os.listdir(src):
    if f.endswith(".py") or f == "serve_config.json": shutil.copyfile(os.path.join(src, f), os.path.join(tmp, f))
os.symlink(os.path.realpath(os.path.join(src, "tokenizer")), os.path.join(tmp, "tokenizer"))
z = np.load(os.path.join(src, "calhead_4b_yfr.npz"), allow_pickle=False); w = {k: z[k] for k in z.files}
r6 = lambda a: np.round(a, 6)
w.update(d=np.int64(d), pca_mu=r6(r.normal(0, .5, W)).astype(np.float32), pca_sd=r6(1 + r.random(W)).astype(np.float32), pca_mean=r6(r.normal(0, .1, W)), pca_comp=r6(r.normal(0, .4, (d, W))),
         base_mu=r6(r.normal(0, .3, X)), base_sd=r6(.5 + r.random(X)), base_th=r6(r.normal(0, .15, X + 1)))
np.savez(os.path.join(tmp, "calhead_4b_yfr.npz"), **w); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
man = json.load(open(os.path.join(src, "calhead_4b_yfr.json"))); man["residual"].update(layers=[1, 2], dim=4); man["weights_md5"] = md5(os.path.join(tmp, "calhead_4b_yfr.npz"))
json.dump(man, open(os.path.join(tmp, "calhead_4b_yfr.json"), "w"))
serve = open(os.path.join(tmp, "serve_config.json")).read().replace(md5(os.path.join(src, "calhead_4b_yfr.json")), md5(os.path.join(tmp, "calhead_4b_yfr.json")))
open(os.path.join(tmp, "serve_config.json"), "w").write(serve)
os.environ["DQ_BUNDLE"] = tmp; os.environ.setdefault("DQ_WORK", tmp); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
reads = []; now = {}
def read(ids, labels):
    x = r6(r.normal(0, now["spread"], len(labels))).astype(np.float32).astype(float); lp = x - np.log(np.exp(x).sum()); reads.append((labels, x.tolist())); return lp.tolist(), now["residual"]
srv = dq.Server(read, lambda ids, urls, pixels: ids); sh = dq.shim_module(); cases = []
qs = [{"type": "noul", "instructions": "a"}, {"type": "noul", "instructions": "a", "criteria": {"no": "n", "yes": "y"}}, {"type": "noul", "criteria": {"false": "f", "maybe": "m", "true": "t"}},
      {"type": "choice", "criteria": {"a": "x"}}, {"type": "choice", "criteria": {"a": "x", "b": "y"}}, {"type": "choice", "criteria": {"a": "x", "b": "I don't know", "c": "z"}},
      {"type": "choice", "criteria": {k: k for k in "abcdefg"}}, {"type": "choice", "criteria": {"idk": None, "b": "y", "c": "not sure"}}, {"type": "choice", "criteria": {f"o{i}": i for i in range(30)}},
      {"type": "score", "criteria": ["l", "m", "h"]}]
png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
for i in range(200):      # the last 60 with a picture
    q = qs[i % len(qs)]; mode = ("aa", "decision_index", "jevbench")[i // len(qs) % 3]; reads.clear()
    now.update(spread=(0.7, 2.0, 5.0)[i % 3], residual=r6(r.normal(0, 1.5, W)).astype(np.float32)); body = {"state": "s" * (1 + i), "questions": {"q": q}, "mode": mode, **({"images": [png]} if i >= 140 else {})}
    _, out = srv.decide(body); a = out["answers"]["q"]; c = srv.shims[mode].c; order = lambda labels, x: x
    if q["type"] == "noul":
        t = sh._positive_index(c.options(q)[0]); order = lambda labels, x: [x[t]] + x[:t] + x[t + 1:]
    p = [a["noul"], 1 - a["noul"]] if q["type"] == "noul" else list(a["probabilities"].values())
    cases.append({"request": body, "input_tokens": out["usage"]["input_tokens"], "residual": [float(v) for v in now["residual"]], "reads": [order(l, x) for l, x in reads], "answer": p})
head = {k: np.asarray(w[k], np.float64).ravel().tolist() for k in ("pca_mu", "pca_sd", "pca_mean", "pca_comp", "base_mu", "base_sd", "base_th")}; head.update(zlo=man["zlo"], zhi=man["zhi"])
with open(sys.argv[1], "w") as f: f.write('{"head": ' + json.dumps(head) + ',\n"cases": [\n' + ",\n".join(json.dumps(c) for c in cases) + "\n]}\n")
shutil.rmtree(tmp); print(len(cases), "cases,", sum(len(c["reads"]) - 1 for c in cases), "read twice")
