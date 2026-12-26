"""Typed answers of two answer files, by component: gds's (`gds check --out`) against the release's (vision_ref.py).

  typed_stats.py GDS_ANSWERS.jsonl REFERENCE_ANSWERS.jsonl

`gds check` judges a box by its presence, a probability like any other. This adds what is not a probability: how far
the edges sit from the reference's (in fractions of the picture; `edge_sure` over the boxes the reference is at least
0.5 confident of), the confidences, and how many boxes, counts, estimates and option sets changed."""
import json, sys
got_path, ref_path = sys.argv[1:3]
ref = {json.loads(l)['id']: json.loads(l) for l in open(ref_path)}
S = {k: [] for k in ("found", "edge", "edge_sure", "confidence", "presence", "multiple", "noul/choice/score")}
flips = {k: [0, 0] for k in ("box drawn", "boxes count", "number median", "number interval end", "multiple set", "noul/choice/score")}
worst = {}
def note(kind, d, where):
    S[kind].append(d)
    if d > worst.get(kind, (0, ""))[0]: worst[kind] = (d, where)
for l in open(got_path):
    r = json.loads(l)
    if 'answers' not in r or 'answers' not in ref.get(r['id'], {}): continue
    for name, a in r['answers'].items():
        w = ref[r['id']]['answers'][name]; where = f"{r['id']}:{name}"; t = a['type']
        if t == 'box':
            note("found", abs(a['found'] - w['found']), where)
            flips["box drawn"][1] += 1; flips["box drawn"][0] += (a['box'] is None) != (w['box'] is None)
            if a['box'] and w['box']:
                e = max(abs(a['box'][k] - w['box'][k]) for k in a['box'])
                note("edge", e, where); note("confidence", abs(a['confidence'] - w['confidence']), where)
                if w['confidence'] >= 0.5: note("edge_sure", e, where)
        elif t == 'boxes':
            for x, y in zip(a['presence'], w['presence']): note("presence", abs(x - y), where)
            flips["boxes count"][1] += 1; flips["boxes count"][0] += a['count'] != w['count']
            if a['count'] == w['count']:
                for x, y in zip(a['boxes'], w['boxes']):
                    e = max(abs(x['box'][k] - y['box'][k]) for k in x['box'])
                    note("edge", e, where); note("confidence", abs(x['confidence'] - y['confidence']), where)
                    if y['confidence'] >= 0.5: note("edge_sure", e, where)
        elif t == 'number':
            flips["number median"][1] += 1; flips["number median"][0] += a['number'] != w['number']
            flips["number interval end"][1] += 2; flips["number interval end"][0] += sum(x != y for x, y in zip(a['interval'], w['interval']))
        elif 'choices' in a:
            for k in a['probabilities']: note("multiple", abs(a['probabilities'][k] - w['probabilities'][k]), where)
            flips["multiple set"][1] += 1; flips["multiple set"][0] += a['choices'] != w['choices']
        else:
            key = {'noul': 'noul', 'choice': 'choice', 'score': 'score'}[t]
            d = abs(a['noul'] - w['noul']) if t == 'noul' else max(abs(a['probabilities'][k] - w['probabilities'][k]) for k in a['probabilities'])
            note("noul/choice/score", d, where)
            flips["noul/choice/score"][1] += 1
            flips["noul/choice/score"][0] += ((a['noul'] >= .5) != (w['noul'] >= .5)) if t == 'noul' else a[key] != w[key]
for k, v in S.items():
    if v:
        v2 = sorted(v); print(f"{k:18} n={len(v):4} mean {sum(v)/len(v):.4f} median {v2[len(v)//2]:.4f} p90 {v2[int(len(v)*.9)]:.4f} max {v2[-1]:.4f} ({worst[k][1]})")
for k, (a, b) in flips.items(): print(f"changed: {k:22} {a} of {b}")
