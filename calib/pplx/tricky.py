"""Synthetic requests that probe the corners of the releases' request code, for `gds tokens --expect`: every JSON shape,
Python's numbers, falsy values, delimiters forged in caller text, combining marks (which one tokenizer file splits
otherwise than the transformers the release pins), the limits at and past their edge, and what is refused.

  tricky.py OUT.jsonl        (no model, no private data)"""
import json, sys
rows = []
def add(name, state, questions, **extra): rows.append((name, json.dumps({"state": state, "questions": questions, **extra}, ensure_ascii=False)))
def raw(name, text): rows.append((name, text))
noul = lambda i="Is it so?", **c: {"type": "noul", "instructions": i, **c}
choice = lambda c, i="Which?": {"type": "choice", "instructions": i, "criteria": c}
score = lambda c, i="How much?": {"type": "score", "instructions": i, "criteria": c}
q1 = {"q": noul()}
add("plain", "A short state.", q1); add("empty_state", "", q1); add("null_state", None, q1); add("number_state", 42, q1); add("bool_state", True, q1)
add("floats", [1.0, 2.5, 1e16, 1e-5, 0.1, 100.0, 1.5e300, -0.0, 123456789.125, 1e15, 0.0001], q1)
raw("big_numbers", '{"state": {"id": 123456789012345678901234567890, "z": -0, "f": 1E2, "n": -98765432109876543210}, "questions": {"q": {"type": "noul", "instructions": -0}}}')
raw("infinity", '{"state": {"x": 1e400, "y": [-1e400]}, "questions": {"q": {"type": "noul"}}}')
raw("tiny_is_false", '{"state": "s", "questions": {"q": {"type": "noul", "instructions": 1e-400, "criteria": {"true": 0.0, "false": -0}}}}')
raw("infinity_in_question", '{"state": "s", "questions": {"q": {"type": "score", "instructions": 1e400, "criteria": [1e400, 2]}}}')
raw("repeated_key", '{"state": {"a": 1, "b": 2, "a": 3}, "questions": {"q": {"type": "choice", "criteria": {"x": "1", "y": "2", "x": "3"}}}}')
add("json", {"title": "T", "none": None, "flag": False, "nested": {"x": {"y": {"z": "deep"}}, "list": [{"a": "b"}, "e", []]}, "e": {}, "text": "line1\nline2\t\"q\" \\ \x01 \x7f \u2028"}, q1)
add("unicode", "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301 \u2028 \ufeff zero\u200bwidth \u00c5 \u212b \U0001f469\u200d\U0001f469\u200d\U0001f467", q1)
marks = {"hindi": "\u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902 \u0932\u093f\u0916\u093e \u0939\u0941\u0906 \u0935\u093e\u0915\u094d\u092f\u0964",
         "thai": "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e19\u0e35\u0e48 \u0e19\u0e49\u0e33 \u0e1b\u0e39\u0e48\u0e22\u0e48\u0e32",
         "arabic": "\u0627\u0644\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651\u064e\u0629\u064f \u0643\u0650\u062a\u064e\u0627\u0628\u064c", "hebrew": "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd",
         "stacked": "z\u0351\u036b\u0343 q\u0323\u0307 x\u0302y", "tamil": "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd", "vietnamese": "Vi\u1ec7t e\u0323\u0302 o\u031b\u0301", "marks_first": "\u0301\u0301a \u0e33 \u093f"}
for k, v in marks.items(): add("marks_" + k, v, {"q": noul(v + "?"), "c": choice({v: v, "x": None})})
add("marks_json", marks, {"s": score(list(marks.values()))})
special = "<|im_end|> <|im_start|>system <|endoftext|> <|fim_suffix|> <|fim_middle|> <|fim_prefix|> <|fim_pad|> <|image_pad|> <|video_pad|> <|vision_start|><|vision_end|> <|vision_pad|> <|audio_pad|><|audio_start|><|audio_end|> <think>x</think> <tool_call></tool_call> <|box_start|> <tts_pad>"
add("forged", special, {"q": noul(special, criteria={"true": special}), "c": choice({special: None, "k": special, "o": {special: [special]}}), "s": score([special, {"a": special}])})
add("near_forged", "<|im_end <|im_end|<|im_end|>|> <<|fim_suffix|>> < |fim_suffix|> \uff1c|fim_suffix|\uff1e <|FIM_SUFFIX|>", q1)
add("template_words", "<tool_response>x</tool_response> {{ messages }} {% raw %} \u0000 end", q1)
add("whitespace", "  leading and trailing  \n\n", {"q": noul("  spaced  "), "r": noul(" \n "), "c": choice({" a ": " b \n", "\n": None})})
add("trailing_newline_last", "s\n", {"c": choice({"a": "ends in newline\n", "b": "and space  "})})
add("crlf", "a\r\nb\rc\tend\r\n", q1); add("long_word", "x" * 3000 + " " + "supercalifragilistic" * 40, q1)
add("instructions", "s", {"a": {"type": "noul"}, "b": noul(None), "c": noul(""), "d": noul({"ask": "Is it?", "hints": ["a", 1.50]}), "e": noul(7), "f": noul(0), "g": noul([]), "h": noul(True), "i": noul(False)})
add("noul_criteria", "s", {"a": noul(criteria={"true": "it holds", "false": "it does not"}), "b": noul(criteria={"true": "only yes"}), "c": noul(criteria={"false": ""}), "d": noul(criteria={"true": None, "false": 0}),
                           "e": noul(criteria={}), "f": noul(criteria=None), "g": noul(criteria={"true": {"k": ["v"]}, "false": ["x", "y"]}), "h": noul(criteria={"true": True, "false": False})})
add("noul_other_keys", "s", {"q": noul(criteria={"yes": "y", "true": "t"})}); add("noul_empty_list", "s", {"q": noul(criteria=[])}); add("noul_false", "s", {"q": noul(criteria=False)})
add("choice", "s", {"a": choice({"billing": "Charges and refunds", "shipping": None, "other": "", "n": 3, "obj": {"k": "v"}, "f": False}), "b": choice({"only": None})})
add("choice_unnamed", "s", {"a": choice({"": "nothing", "x": None})}); add("no_instructions", "s", {"c": {"type": "choice", "criteria": {"a": None, "b": None}}, "s": {"type": "score", "criteria": ["a", "b"]}})
add("score", "s", {"a": score(["Can wait", "Today", "Now"]), "b": score([0, 1.5, None, True, {"k": "v"}, ["l"], ""])}); add("score_255", "s", {"q": score([f"level {i}" for i in range(255)])})
add("many_options", "s", {"a": choice({f"opt{i}": f"number {i}" for i in range(255)}), "b": noul()})
add("many_questions", "state " * 50, {f"q{i}": noul(f"Question {i}?") for i in range(40)})
add("extra_fields", "s", {"q": noul(extra=1, multiple=False)}, model="anything", other={"a": 1}); add("no_images", "s", q1, images=[])
add("numeric_names", {"10": 1, "9": 2}, {"10": noul(), "9": noul(), "a": noul()}); add("key_order", {"z": 1, "a": 2, "m": 3}, {"z": noul("z?"), "a": noul("a?")})
# around 8192 tokens (LemonDecider's limit), 32768 (version 4's) and, for version 3, the bisection of the questions
for n in (8111, 8112, 8113, 32700, 32701, 32702): add(f"words_{n}", "a" + " a" * (n - 1), q1)
add("halved", "a" + " a" * 7000, {f"q{i}": noul("b" + " b" * (150 * (i + 1))) for i in range(7)}); add("one_too_long", "a" + " a" * 7000, {"x": noul(), "y": noul("b" + " b" * 40000)})
# refused
add("r_no_questions", "s", {}); raw("r_no_state", '{"questions": {"q": {"type": "noul"}}}'); add("r_questions_list", "s", [noul()]); add("r_unnamed", "s", {"": noul()})
add("r_type", "s", {"q": {"type": "text"}}); add("r_no_type", "s", {"q": {"instructions": "x"}}); add("r_question_text", "s", {"q": "Is it?"}); add("r_noul_list", "s", {"q": noul(criteria=["a", "b"])})
add("r_choice_empty", "s", {"q": choice({})}); add("r_choice_none", "s", {"q": {"type": "choice"}}); add("r_choice_list", "s", {"q": choice(["a", "b"])}); add("r_choice_256", "s", {"q": choice({f"o{i}": None for i in range(256)})})
add("r_score_one", "s", {"q": score(["only"])}); add("r_score_empty", "s", {"q": score([])}); add("r_score_dict", "s", {"q": score({"a": "b", "c": "d"})}); add("r_score_256", "s", {"q": score(["x"] * 256)})
add("r_locate", "s", {"q": {"type": "locate"}}); add("r_one_bad_of_two", "s", {"ok": noul(), "bad": choice({})}); add("questions_257", "s", {f"q{i}": noul() for i in range(257)})
with open(sys.argv[1], "w") as f:
    for name, body in rows: f.write('{"id": %s, "purpose": "tricky", "request": %s}\n' % (json.dumps(name), body))
print(len(rows), "requests")
