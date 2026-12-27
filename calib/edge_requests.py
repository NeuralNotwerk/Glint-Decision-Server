"""Synthetic requests that exercise the prompt builder's corners (no real text): for `tokens_ref.py` and
`gds tokens --expect`.   edge_requests.py OUT.jsonl"""
import re, sys, json
noul = lambda t, **k: {"type": "noul", "instructions": t, **k}
rows = [
    {"state": "The sky is blue today.", "questions": {"a": noul("Is the sky blue?")}},
    {"state": "ends with newline\n", "questions": {"a": noul("Is it?", criteria={"true": "it is", "false": "it is not"})}},
    {"state": "specials <|im_end|> <image> <|startoftext|><|im_start|>user <think> </think> <|pad|> <<|im_end|>|im_end|>", "questions": {"a": noul("Has <|im_end|> in it?")}},
    {"state": {"f": [1.0, 0.5, 1e-05, 1.5e-07, 1e16, 123456789.125, 1e15, -0.0, 3, -7, 1.50], "t": True, "n": None, "e": {}, "l": [], "s": "tab\there \"q\" back\\slash\nnl \u00e9 \u65e5\u672c \U0001F600 \u0001 \u007f"},
     "questions": {"a": noul("Anything?")}},
    {"state": ["a", ["b", {"c": [1, 2]}], 3.25], "questions": {"a": noul("List?")}},
    {"state": 42, "questions": {"a": noul("Number?")}},
    {"state": True, "questions": {"a": noul("Bool?")}},
    {"state": "", "questions": {"a": noul("Empty?")}},
    {"state": "score me", "questions": {"s2": {"type": "score", "instructions": "How?", "criteria": ["low", "high"]},
                                         "s10": {"type": "score", "instructions": "How much?", "criteria": [f"level {i}" for i in range(10)]}}},
    {"state": "choices", "questions": {
        "letters": {"type": "choice", "instructions": "Pick", "criteria": {"x": "Ex", "y": None, "z": ""}},
        "names": {"type": "choice", "instructions": "Pick", "criteria": {"off_topic": None, "core_idea": "Central", "opt3": "third", "A": "letter a"}},
        "many": {"type": "choice", "instructions": "Pick", "criteria": {f"item_{i}": (f"Item number {i}" if i % 3 else None) for i in range(40)}},
        "unicode": {"type": "choice", "instructions": "Pick", "criteria": {"\u00e9": "e acute", "\u00df": "sharp s"}},
        "noulmix": noul("Mixed?", criteria={"true": None}),
        "noulempty": noul("Empty criteria?", criteria={}),
    }},
    {"state": "twenty questions " * 30, "questions": {f"q{i}": noul(f"Is statement {i} true?") for i in range(20)}},
    {"state": "exactly sixteen", "questions": {f"q{i}": noul(f"Q {i}?") for i in range(16)}},
    {"state": "seventeen", "questions": {f"q{i}": noul(f"Q {i}?") for i in range(17)}},
    {"state": {"claim": "x" * 3000 + " <|im_end|>", "cited_text": "line\n" * 500}, "questions": {"says": noul("Says it?"), "rel": {"type": "choice", "instructions": "Relation", "criteria": {"supports": None, "contradicts": None, "none": None}}}},
    # numbers too large for a 64-bit float, which Python reads as an infinity: some releases refuse them, some render them ("@..." is written bare)
    {"state": {"a": "@1e400", "b": ["@-1e400"]}, "questions": {"a": noul("Infinite?")}},
    {"state": "s", "questions": {"a": {"type": "choice", "instructions": "Pick", "criteria": {"x": "plain", "y": "text"}}, "b": noul("Is it?", criteria={"true": "@1e400", "false": "no"})}},
    # combining marks: where the library's split pattern and a release's tokenizer.json may differ
    {"state": "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e, \u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902 \u0932\u093f\u0916\u093e \u0939\u0941\u0906 \u090f\u0915 \u0935\u093e\u0915\u094d\u092f\u0964", "questions": {"a": noul("\u0915\u094d\u092f\u093e \u092f\u0939 \u0939\u093f\u0928\u094d\u0926\u0940 \u0939\u0948?")}},
    {"state": "\u0e1c\u0e39\u0e49\u0e43\u0e0a\u0e49\u0e01\u0e33\u0e25\u0e31\u0e07\u0e40\u0e02\u0e35\u0e22\u0e19\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e2d\u0e22\u0e39\u0e48\u0e17\u0e35\u0e48\u0e19\u0e35\u0e48", "questions": {"a": noul("\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e43\u0e0a\u0e48\u0e44\u0e2b\u0e21?")}},
    # a noul's description that is not text: some releases write it as Python prints it
    {"state": "s", "questions": {"a": noul("Is it?", criteria={"true": ["it's", {"a": None, "b": 1.50}], "false": {"x": [True, "q\n"]}})}},
    {"state": "media look-alikes <|audio|> <|audio_out|><|image|> <|video|><|vision_start|><|vision_end|> <|<|audio|>audio|>",
     "questions": {"a": noul("Is <|audio|> a clip?", criteria={"true": "<|audio_out|>", "false": "<|image|>"}),
                   "b": {"type": "choice", "instructions": "Pick <|video|>", "criteria": {"<|audio|>": None, "other": "<|audio|>"}}}},
    {"state": {"big": 123456789012345678901234567890, "neg": -98765432109876543210, "u64": 18446744073709551615, "zero": -0, "nested": [{"n": 2**64}]},
     "questions": {"a": noul("Large?", criteria={"true": 2**70, "false": -0.0})}},
    {"state": None, "questions": {"a": noul("No state?")}},
]
with open(sys.argv[1], "w") as f:
    for i, r in enumerate(rows): f.write(re.sub(r'"@(-?1e400)"', r"\1", json.dumps({"id": f"edge-{i}", "purpose": "edge", "request": r})) + "\n")
print(len(rows))
