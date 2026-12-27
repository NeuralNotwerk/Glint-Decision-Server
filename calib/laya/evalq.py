"""Answers of an integer configuration by exact simulation, whole or with part of it left in float (an ablation:
a measurement of where the error comes from, never a model file).

  evalq.py THREADS REQUESTS.jsonl CONFIGS.json NAME [TAG ACT_FLOAT [WEIGHT_FLOAT]]   ->  $LQ_WORK/out/<requests stem>.<NAME>[.TAG].jsonl
CONFIGS.json: {"name": {"default": [wbits, abits], "overrides": [["regex on GEMM input name", [w, a]], ...]}}
ACT_FLOAT, WEIGHT_FLOAT: regexes on GEMM input names (L7.ffn_mid, H0.attn_in ...); "" = none"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq
src, name, extra = sys.argv[2], sys.argv[4], sys.argv[5:]; m = lq.Laya(int(sys.argv[1])); q, groups = lq.wrap(m)
lq.install(q, groups, json.load(open(sys.argv[3]))[name], *extra[1:3]); stem = os.path.basename(src).rsplit(".", 1)[0]
lq.answer_all(m, lq.read_rows(src), os.path.join(lq.WORK, "out", ".".join([stem, name] + extra[:1] + ["jsonl"])), log=name); print("done", name)
