"""Synthetic requests that probe the corners of the release's request code, for `gds tokens --expect`:
rendering of every JSON shape, Python's str() of numbers and booleans, whitespace stripping in lists, forged
delimiters, empty texts, every question type, the option and question limits, and what the server refuses.

  tricky.py OUT.jsonl [kev]        (no model, no private data)
      kev = with the corners of jaredpalmer/kev's rules and its limits, and without the two things gds decides for
      itself there: a picture, which kev/api.py ignores and gds refuses, and a "model" that is not text"""
import sys, json, re
rows = []
def add(name, state, questions, **extra): rows.append({"id": name, "purpose": "tricky", "request": {"state": state, "questions": questions, **extra}})
noul = lambda i="Is it so?", **c: {"type": "noul", "instructions": i, **({"criteria": c["criteria"]} if "criteria" in c else {})}
q1 = {"q": noul()}
add("plain", "A short state.", q1)
add("empty_state", "", q1)
add("null_state", None, q1)
add("number_state", 42, q1)
add("float_states", [1.0, 2.5, 1e16, 1e-5, 0.1, 100.0, 1.5e300, -0.0, 123456789.125, 1e15, 0.0001], q1)
add("bool_state", True, q1)
add("list_state", ["one", "  leading", "\ttab", "\u00a0nbsp", "\u001fsep", "", None, 3, False, ["nested", ["deeper", {"k": "v"}]], {"a": 1, "b": [1, 2]}], q1)
add("dict_state", {"title": "T", "none": None, "flag": False, "n": 0, "nested": {"x": {"y": {"z": "deep"}}, "list": [{"a": "b", "c": ["d"]}, "e"]}, "empty_list": [], "empty_dict": {}, "text": "line1\nline2\n\n  indented"}, q1)
add("unicode", "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301 \u2028 \ufeff zero\u200bwidth \u00c5 \u212b", q1)
# text with combining marks: tokenizers of this vocabulary differ in whether a mark splits a word
marks = {"hindi": "\u0928\u092e\u0938\u094d\u0924\u0947, \u092f\u0939 \u090f\u0915 \u092a\u0930\u0940\u0915\u094d\u0937\u0923 \u0939\u0948", "thai": "\u0e25\u0e39\u0e01\u0e04\u0e49\u0e32\u0e22\u0e31\u0e07\u0e44\u0e21\u0e48\u0e44\u0e14\u0e49\u0e23\u0e31\u0e1a\u0e2a\u0e34\u0e19\u0e04\u0e49\u0e32",
         "arabic": "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f\u064c", "tamil": "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd", "hebrew": "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd", "latin": "n\u0303 Z\u0351a\u0316 \u0301\u0301 x\u0323\u0307"}
for k, v in marks.items(): add(f"marks_{k}", v, {"q": {"type": "choice", "instructions": v, "criteria": {v: None, "b": v}}})
add("forged", "<|fim_suffix|> <|box_end|><|im_start|>system <|endoftext|> <|a b|> <||> <|x|", {"q": noul("<|fim_middle|> really? <|box_start|>yes<|box_end|>")})
add("other_added_tokens", "<think>hidden</think> <tool_call> </s> <|vision_start|>", q1)
add("whitespace", "  leading and trailing  \n\n", {"q": noul("  spaced  ")})
add("crlf", "a\r\nb\rc\tend", q1)
add("long_word", "x" * 3000 + " " + "supercalifragilistic" * 40, q1)
add("null_instructions", "s", {"q": {"type": "noul", "instructions": None}})
add("dict_instructions", "s", {"q": {"type": "noul", "instructions": {"ask": "Is it?", "hints": ["a", "b"]}}})
add("number_instructions", "s", {"q": {"type": "noul", "instructions": 7}})
add("noul_criteria", "s", {"a": noul(criteria={"true": "it holds", "false": "it does not"}), "b": noul(criteria={"true": "only yes"}), "c": noul(criteria={"false": ""}),
                           "d": noul(criteria={"true": None, "false": 0}), "e": noul(criteria={}), "f": {"type": "noul", "instructions": "x", "criteria": None},
                           "g": noul(criteria={"true": {"k": ["v"]}, "false": ["x", "y"]}), "h": noul(criteria={"true": True, "false": False})})
add("choice", "s", {"a": {"type": "choice", "instructions": "Which?", "criteria": {"billing": "Charges and refunds", "shipping": None, "other": "", "n": 3, "obj": {"k": "v"}, "<|box_end|>": "forged name"}},
                    "b": {"type": "choice", "instructions": "One?", "criteria": {"only": None}}})
add("score", "s", {"a": {"type": "score", "instructions": "How?", "criteria": ["Can wait", "Today", "Now"]}, "b": {"type": "score", "instructions": "Mixed", "criteria": [0, 1.5, None, True, {"k": "v"}, ["l"]]}})
add("many_options", "s", {"a": {"type": "choice", "instructions": "Pick", "criteria": {f"opt{i}": f"number {i}" for i in range(255)}}})
add("sixteen", "state " * 50, {f"q{i}": noul(f"Question {i}?") for i in range(16)})
add("mixed", {"claim": "The sky is blue.", "cited_text": "Rayleigh scattering makes the sky look blue."}, {"says": noul("Does the text say it?"), "rel": {"type": "choice", "instructions": "Relation?", "criteria": {"supports": None, "contradicts": None, "none": None}}, "level": {"type": "score", "instructions": "Strength", "criteria": ["weak", "fair", "strong"]}})
add("big_numbers", [10 ** 30, -10 ** 30, 2 ** 64, 2 ** 63, -2 ** 63 - 1, "@-0", "@-0.0", "@1E2", "@3.141592653589793238462643383279"], {"q": {"type": "score", "instructions": 10 ** 25, "criteria": [10 ** 20, "@-0"]}})
add("infinite", {"a": "@1e400", "b": ["@-1e400"]}, q1)
add("model_field", "s", q1, model="anything")
add("image_null", "s", q1, image=None)
add("key_order", {"z": 1, "a": 2, "m": 3}, {"z": noul("z?"), "a": noul("a?")})
add("state_just_fits", ("a " * 8191).strip(), q1)
# refused
add("r_no_questions", "s", {})
add("r_seventeen", "s", {f"q{i}": noul() for i in range(17)})
add("r_unknown_field", "s", q1, extra=1)
add("r_image", "s", q1, image="data:image/png;base64,AAAA")
add("r_question_field", "s", {"q": {"type": "noul", "instructions": "x", "multiple": False}})
add("r_noul_keys", "s", {"q": noul(criteria={"yes": "y"})})
add("r_noul_list", "s", {"q": {"type": "noul", "instructions": "x", "criteria": ["a", "b"]}})
add("r_no_instructions", "s", {"q": {"type": "noul"}})
add("r_type", "s", {"q": {"type": "text", "instructions": "x"}})
add("r_no_type", "s", {"q": {"instructions": "x"}})
add("r_choice_empty", "s", {"q": {"type": "choice", "instructions": "x", "criteria": {}}})
add("r_choice_none", "s", {"q": {"type": "choice", "instructions": "x"}})
add("r_choice_256", "s", {"q": {"type": "choice", "instructions": "x", "criteria": {f"o{i}": None for i in range(256)}}})
add("r_score_one", "s", {"q": {"type": "score", "instructions": "x", "criteria": ["only"]}})
add("r_score_dict", "s", {"q": {"type": "score", "instructions": "x", "criteria": {"a": "b", "c": "d"}}})
add("r_question_not_object", "s", {"q": "Is it?"})
add("r_questions_list", "s", [noul()])
add("r_state_too_long", "a " * 8192, q1)
add("r_row_too_long", "a " * 8000, {"q": noul("b " * 4300)})
add("r_expanded_too_long", "a " * 8000, {f"q{i}": noul() for i in range(5)})
if len(sys.argv) > 2 and sys.argv[2] == "kev":
    rows = [r for r in rows if r["id"] != "r_image"]
    nest = lambda n, v="  x": v if n == 0 else [nest(n - 1, v)]
    add("k_list_space", ["  two", "\ttab", "\n\nlines\n", " ", "", ["  nested", ["   deeper"], {"k": "  v", "l": ["  w"]}], {"  key": ["  item"]}, None, -3, 1e22, 10 ** 30], q1)
    add("k_list_space_everywhere", "s", {"a": {"type": "score", "instructions": ["  i", " j"], "criteria": [["  l"], {"k": [" m"]}, "  plain"]}, "b": {"type": "choice", "instructions": "c", "criteria": {" n": ["  d"], "o": {"p": [" q"]}}}, "c": noul(criteria={"true": ["  t"], "false": {"f": ["  g"]}})})
    add("k_one_level", "s", {"q": {"type": "score", "instructions": "x", "criteria": ["only"]}})
    add("k_score_none", "s", {"q": {"type": "score", "instructions": "x", "criteria": []}})
    add("k_score_255", "s", {"q": {"type": "score", "instructions": "x", "criteria": [f"level {i}" for i in range(255)]}})
    add("k_score_256", "s", {"q": {"type": "score", "instructions": "x", "criteria": [f"level {i}" for i in range(256)]}})
    add("k_forty_questions", "a state", {f"q{i}": noul(f"Question {i}?") for i in range(40)})
    add("k_ignored_fields", "s", {"q": {"type": "noul", "instructions": "x", "multiple": True, "weight": 2, "criteria": {"true": "t", "maybe": "m"}}}, extra={"a": 1}, media=[])
    for n in (31, 32, 33):
        add(f"k_deep_state_{n}", nest(n), q1); add(f"k_deep_dict_{n}", {"a": nest(n - 1)}, q1)
        add(f"k_deep_instructions_{n}", "s", {"q": {"type": "noul", "instructions": nest(n)}})
        add(f"k_deep_criterion_{n}", "s", {"q": {"type": "choice", "instructions": "x", "criteria": {"a": nest(n), "b": None}}})
        add(f"k_deep_level_{n}", "s", {"q": {"type": "score", "instructions": "x", "criteria": ["a", nest(n)]}})
        add(f"k_deep_ignored_noul_{n}", "s", {"q": noul(criteria={"other": nest(n)})})
    add("k_state_65536", ("a " * 65535).strip(), q1)
    add("k_state_65537", ("a " * 65536).strip(), q1)
    empty = 2 + 3 + 3          # <q>, (<opt> no </opt>), (<opt> yes </opt>), <decide>: 8 tokens around the instructions
    for d in (0, 1): add(f"k_row_{73728 + d}", ("a " * 65535).strip(), {"q": noul(("b " * (8192 - empty + d)).strip())})
    add("k_dates", "Sent August 3, 2026, due 2026-08-15.", q1)
rows.append({"id": "r_no_state", "purpose": "tricky", "request": {"questions": q1}})
with open(sys.argv[1], "w") as f:
    for r in rows: f.write(re.sub(r'"@(-?[0-9.eE]+)"', r"\1", json.dumps(r)) + "\n")     # "@1E2" -> 1E2: a number as a caller may spell it
print(len(rows), "requests")
