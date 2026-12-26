"""Missing spans of a claim: maximal runs of claim content tokens absent from the cited text (lex.py's
tokenizer + stemmer; numbers compared raw), joined across stop words / short tokens, surface text from the claim."""
import re
from lex import STOP, stem
TOK = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
TOKI = re.compile(TOK.pattern, re.I)
def spans(claim, cited, max_spans=6):
    cited_toks = [w for w in TOK.findall(cited.lower()) if w not in STOP and len(w) > 1]
    cs = set(stem(w) for w in cited_toks); craw = set(cited_toks)
    toks = []
    for m in TOKI.finditer(claim):
        w = m.group().lower()
        content = len(w) > 1 and w not in STOP
        miss = content and (stem(w) not in cs or (any(c.isdigit() for c in w) and w not in craw))
        toks.append((m.start(), m.end(), content, miss))
    out = []; cur = None
    for s, e, content, miss in toks:
        if miss:
            if cur: cur[1] = e
            else: cur = [s, e]
        elif content:
            if cur: out.append(cur); cur = None
    if cur: out.append(cur)
    return [claim[s:e] for s, e in out][:max_spans], len(out)
if __name__ == '__main__':  # made-up sentences
    print(spans("The Red Kettle test is part of the Kettle group within TEAWARE.", "The Kettle group comprises Red Kettle, in which"))
    print(spans("taking two days using 3 Model K9 boards with 12GB memory.", "3 Model K9 boards with 12GB memory."))
    print(spans("Other brewing methods such as cold steeping are left for later, while the current batch is brewed hot.", "We leave other brewing methods, such as cold steeping, to later work."))

def entity_missing(claim, cited):
    """Claim tokens that look like names or identifiers (an uppercase letter after the first character of the
    claim, or a digit) whose stem the cited text lacks."""
    cited_toks = [w for w in TOK.findall(cited.lower()) if w not in STOP and len(w) > 1]
    cs = set(stem(w) for w in cited_toks)
    n = 0
    for m in TOKI.finditer(claim):
        w = m.group(); lw = w.lower()
        if len(lw) <= 1 or lw in STOP: continue
        named = any(c.isdigit() for c in w) or (m.start() > 0 and any(c.isupper() for c in w))
        if named and stem(lw) not in cs: n += 1
    return n
