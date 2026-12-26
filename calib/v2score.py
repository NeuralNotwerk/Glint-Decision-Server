"""Reference implementation of the Rust v2 router score (prompts/decider/claim_verify_v2.json): request + features."""
import json, math
from lex import feats
from spans import spans
def request(asset, claim, cited):
    cov, miss, nums = feats(claim, cited)
    sp, nsp = spans(claim, cited, asset['max_spans'])
    q = dict(asset['questions'])
    for i, s in enumerate(sp):
        t = json.dumps(asset['span_question']).replace('{span}', json.dumps(s.replace('"', '”'))[1:-1])
        q[f'span{i}'] = json.loads(t)
    return {'state': {'claim': claim, 'cited_text': cited, 'claim_words_not_in_text': sorted(set(miss))}, 'questions': q}, (cov, nums, sp, nsp)
def score(asset, ans, lexs):
    cov, nums, sp, nsp = lexs; c = asset['logit_clip']; m = asset['model']
    L = lambda p: math.log(min(max(p, c), 1 - c) / (1 - min(max(p, c), 1 - c)))
    n = lambda k: ans[k]['noul']
    rp = ans['rel']['probabilities']
    p = [n(f'span{i}') for i in range(len(sp))]
    f = {'coverage': cov, 'missing_number': 1.0 if nums else 0.0, 'says': L(n('says')), 'adds': L(n('adds')),
         'rel_supporting': L(1 - rp['none'] - rp['contradicts']), 'rel_contradicts': L(rp['contradicts']),
         'outside': L(n('outside')), 'partial': L(n('partial')), 'stronger': L(n('stronger')), 'opposite': L(n('opposite')),
         'topic': L(n('topic')), 'span_min': L(min(p)) if p else L(1.0), 'span_mean': sum(L(x) for x in p) / len(p) if p else L(1.0),
         'span_low': float(sum(x < 0.5 for x in p)), 'span_count': float(min(nsp, asset['max_spans']))}
    z = m['bias'] + sum(m[k] * v for k, v in f.items())
    return 1 / (1 + math.exp(-z)), f

def requests(asset, claim, cited):
    """The format-2 asset's two requests, as verify_router::requests_v2 builds them (asset_v2_final.json layout)."""
    cov, miss, nums = feats(claim, cited)
    sp, nsp = spans(claim, cited, asset['max_spans'])
    q = dict(asset['narrow_questions'])
    for i, s in enumerate(sp):
        t = json.dumps(asset['span_question']).replace('{span}', json.dumps(s.replace('"', '\u201d'))[1:-1])
        q[f'span{i}'] = json.loads(t)
    base = {'state': {'claim': claim, 'cited_text': cited, 'claim_words_not_in_text': sorted(set(miss))}, 'questions': asset['questions']}
    narrow = {'state': {'claim': claim, 'cited_text': cited}, 'questions': q}
    return base, narrow, (cov, nums, sp, nsp)
