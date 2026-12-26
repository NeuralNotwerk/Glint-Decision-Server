"""Synthetic requests that exercise the prompt builder's corners (no real text): for `tokens_ref.py` and
`gds tokens --expect`.   edge_requests.py OUT.jsonl"""
import sys, json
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
    {"state": "media look-alikes <|audio|> <|audio_out|><|image|> <|video|><|vision_start|><|vision_end|> <|<|audio|>audio|>",
     "questions": {"a": noul("Is <|audio|> a clip?", criteria={"true": "<|audio_out|>", "false": "<|image|>"}),
                   "b": {"type": "choice", "instructions": "Pick <|video|>", "criteria": {"<|audio|>": None, "other": "<|audio|>"}}}},
    {"state": {"big": 123456789012345678901234567890, "neg": -98765432109876543210, "u64": 18446744073709551615, "zero": -0, "nested": [{"n": 2**64}]},
     "questions": {"a": noul("Large?", criteria={"true": 2**70, "false": -0.0})}},
    {"state": None, "questions": {"a": noul("No state?")}},
]
with open(sys.argv[1], "w") as f:
    for i, r in enumerate(rows): f.write(json.dumps({"id": f"edge-{i}", "purpose": "edge", "request": r}) + "\n")
print(len(rows))
