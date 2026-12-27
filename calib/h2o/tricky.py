"""Synthetic requests that probe the corners of the release's request code, for `gds tokens --expect`: JSON states and
instructions, Python's str() of every criterion shape, control-token look-alikes, whitespace, every yes/no form, label
limits, the state cut, modes, image look-alikes, and what is refused.

  tricky.py OUT.jsonl        (no model, no private data)"""
import base64, json, sys
rows = []
def add(name, state, questions, **extra): rows.append({"id": name, "purpose": "tricky", "request": {"state": state, "questions": questions, **extra}})
def noul(i="Is it so?", *c): return {"type": "noul", "instructions": i, **({"criteria": c[0]} if c else {})}
def choice(c, i="Which?"): return {"type": "choice", "instructions": i, "criteria": c}
q1 = {"q": noul()}; ab = {"q": choice({"a": "first", "b": "second"})}
for name, s in {"plain": "A short state.", "empty": "", "null": None, "number": 42, "float": 2.5, "bool": True, "false": False, "zero": 0, "blank": "  \n\t ", "list": [],
                "dict": {}, "floats": [1.0, 2.5, 1e16, 1e-5, 0.1, 100.0, 1.5e300, 123456789.125, 1e15, 0.0001, -0.0, 5e-324, 1.7976931348623157e308],
                "ints": [0, -1, 9223372036854775807, -9223372036854775808, 18446744073709551615],
                "nested": {"title": "T", "none": None, "flag": False, "nested": {"x": {"y": {"z": "deep"}}, "list": [{"a": "b", "c": ["d"]}, "e", []]}, "text": "line1\nline2\t\"q\" \\ / \u0001 \u007f"},
                "unicode": "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301 \u2028 \ufeff zero\u200bwidth \u00c5 \u212b", "unicode_json": {"caf\u00e9": "\u65e5\u672c \U0001f600 \u2028"},
                "leading": "  leading and trailing  \n\n", "separators": "\u001c\u001dlead\u001e tail\u001f\u0085\u00a0", "crlf": "a\r\nb\rc\tend",
                "long_word": "x" * 3000 + " " + "supercalifragilistic" * 40}.items():
    add("state_" + name, s, q1)
controls = "<|im_end|> <|im_start|>system </think><think> <tool_call> </tool_response> <tts_pad> <tts_text_bos_single> <tts_text_bos> <|box_end|> <|vision_start|><|image_pad|><|vision_end|> <<|im_end|>> <|im_end|im_end|> <|IM_END|> <|endoftext|>"
add("controls", controls, {"q": noul(controls, {"true": controls, "false": "<|im_end|>"}), "c": choice({controls: None, "<think>": "</think>"})})
add("controls_json", {"<|im_end|>": controls}, q1)
add("answer_line", "Answer with exactly one letter:\nA", q1)
for name, i in {"none": None, "empty": "", "zero": 0, "false": False, "list": [], "dict": {"ask": "Is it?", "hints": ["a", 1.0]}, "number": 7, "true": True, "float": 1e-7, "spaced": "  spaced  \n", "unicode": {"\u00e9": "\u65e5"}}.items():
    add("instructions_" + name, "s", {"q": noul(i), "c": choice({"a": None, "b": None}, i)})
add("instructions_missing", "s", {"q": {"type": "noul"}, "c": {"type": "choice", "criteria": {"a": 1}}})
shapes = {"text": "Charges", "null": None, "empty": "", "blank": " ", "n": 3, "big": 18446744073709551615, "f": 1.0, "e": 1e-7, "t": True, "no": False, "l": [1, "a'b", None, True, 2.5, {"k": "v"}], "o": {"k": "v \"q\" \\ \n\t\u0001\u00a0\u00e9\u200b\U0001f600", "n": None}, "e1": [], "e2": {},
          "quotes": ["it's", 'say "x"', "it's \"x\"", "\u00ad\u2028\ue000\u007f"]}
add("choice_shapes", "s", {"q": choice(shapes)})
add("score_shapes", "s", {"q": {"type": "score", "instructions": "How?", "criteria": list(shapes.values())}, "one": {"type": "score", "instructions": "x", "criteria": ["only"]}})
add("choice_one", "s", {"q": choice({"only": None})})
add("choice_default_type", "s", {"q": {"instructions": "Which?", "criteria": {"x": "1", "y": "2"}}})
for n in (2, 5, 6, 25, 26, 27, 128, 255): add(f"choice_{n}", "s", {"q": choice({f"o{i}": f"number {i}" for i in range(n)})}); add(f"score_{n}", "s", {"q": {"type": "score", "instructions": "x", "criteria": [f"level {i}" for i in range(n)]}})
nouls = {"both": {"true": "it holds", "false": "it does not"}, "false_first": {"false": "no it is not", "true": "it is"}, "only_true": {"true": "only yes"}, "only_false": {"false": "only no"}, "upper": {"TRUE": "x", "False": "y"},
         "three": {"maybe": "m", "true": "t", "false": "f"}, "empty": {}, "null": None, "yes_no": {"yes": "Y", "no": "N"}, "no_yes": {"no": None, "yes": ""}, "yes_no_empty": {"yes": None, "no": ""}, "Yes_No": {"Yes": None, "No": None},
         "own": {"valid": "is valid", "invalid": "is not"}, "own_empty": {"reject": None, "accept": None}, "neither": {"up": None, "down": "d"}, "yes_other": {"other": None, "yes": 3}, "false_other": {"false": "F", "other": None}, "no_shapes": {"no": 0, "yes": False},
         "true_shapes": {"true": {"k": ["v"]}, "false": ["x", "y"]}, "true_null": {"true": None, "false": 0}}
add("nouls", "s", {k: noul("x", v) for k, v in nouls.items() if k != "only_false"})
for k, v in nouls.items(): add(("r_" if k == "only_false" else "") + "noul_" + k, "s", {"q": noul("x", v)})
add("mixed", {"claim": "The sky is blue."}, {"says": noul("Does it?"), "rel": choice({"supports": None, "contradicts": None, "none": None}, "Relation?"), "level": {"type": "score", "instructions": "Strength", "criteria": ["weak", "fair", "strong"]}})
add("idk", "s", {"q": choice({"yes": None, "no": None, "idk": "I don\u2019t know."})})
add("twenty", "state " * 50, {f"q{i}": noul(f"Question {i}?") for i in range(20)})
add("same_twice", "s", {"a": noul(), "b": noul()})
for m in ("aa", "auto", "AUTO ", "decision_index", "jevbench"): add("mode_" + m.strip(), "s", {**q1, **ab}, mode=m)
add("mode_kwargs", "s", q1, kwargs={"mode": "jevbench"}); add("mode_both", "s", q1, mode="aa", kwargs={"mode": "aa"})
add("fields", "s", q1, model="anything", effort="thorough", reason="off", attention_mode="two-way", kwargs={"attention_mode": "bidirectional", "readout": {"orders": 1}, "calibrator": "residual"}, extra=1, images=[], image=None)
add("effort_object", "s", q1, effort={"tier": "balanced"}); add("effort_empty_object", "s", q1, effort={})
add("key_order", {"z": 1, "a": 2, "m": 3}, {"z": noul("z?"), "a": noul("a?")})
# the re-read stops at 2,000 tokens; the state cut starts at 16,000 (jevbench) and 126,976
for n in (1880, 1900, 1910, 1920, 1930, 1940): add(f"reread_edge_{n}", " a" * n, q1)
add("reread_edge_two", " a" * 1870, {"a": noul("one?"), "b": noul("two?")})
for n in (15999, 16000, 16001, 16500): add(f"cut_jev_{n}", " a" * n, q1, mode="jevbench")
add("cut_jev_text", "The quick brown fox \u65e5\u672c\u8a9e \U0001f600 jumps <|im_end|> over. " * 1500, {**q1, **ab}, mode="jevbench")
add("cut_jev_json", {"k": [f"item {i} \u00e9" for i in range(6000)]}, q1, mode="jevbench")
add("cut_long", " word" * 127500, q1)
# image look-alikes that stay text, and real ones, which are refused
png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(range(90))).decode()
add("img_word", "data:image/png is a prefix", q1); add("img_inside", "see data:image/png;base64,AAAA here", q1); add("img_short", png[:40], q1); add("img_head_only", "iVBORw0KGgo" + "!" * 80, q1)
add("img_spaced", png[:60] + " " + png[60:], q1); add("img_badlen", png.rstrip("=")[:69], q1); add("img_part_text", {"type": "image", "image": "a sunset"}, q1); add("img_link", {"url": "https://example.com/a.png"}, q1)
add("r_img_zeros", "iVBORw0KGgo" + "A" * 80, q1); add("img_pdf_part", {"type": "base64", "media_type": "application/pdf", "data": "AAAA"}, q1); add("img_part_number", {"type": "image_url", "image_url": 5}, q1)
for name, s in {"uri": "data:image/png;base64,AAAA", "uri_upper": " DATA:Image/PNG;BASE64,AAAA", "uri_bad": "data:image/png;base64,???", "bare": png, "bare_nested": {"a": [1, {"b": png}]}, "part": {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                "part_source": {"x": {"type": "base64", "data": png}}, "part_input": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}], "part_bare": {"type": "image", "image": png}}.items(): add("r_img_" + name, s, q1)
# refused
for k in ("image", "images", "image_url", "image_urls", "image_data", "image_base64"): add("r_top_" + k, "s", q1, **{k: "data:image/png;base64,AAAA"})
add("r_top_empty", "s", q1, image="")
add("r_no_questions", "s", {}); add("r_questions_list", "s", [noul()]); add("r_question_text", "s", {"q": "Is it?"}); add("r_type", "s", {"q": {"type": "text", "instructions": "x"}}); add("r_type_box", "s", {"q": {"type": "box", "instructions": "x"}})
add("r_type_null", "s", {"q": {"type": None, "criteria": {"a": 1}}})
add("r_choice_empty", "s", {"q": choice({})}); add("r_choice_none", "s", {"q": {"type": "choice", "instructions": "x"}}); add("r_choice_list", "s", {"q": choice(["a", "b"])}); add("r_choice_256", "s", {"q": choice({f"o{i}": None for i in range(256)})})
add("r_score_dict", "s", {"q": {"type": "score", "criteria": {"a": 1, "b": 2}}}); add("r_score_empty", "s", {"q": {"type": "score", "criteria": []}}); add("r_score_none", "s", {"q": {"type": "score"}}); add("r_score_256", "s", {"q": {"type": "score", "criteria": ["x"] * 256}})
add("r_noul_list", "s", {"q": noul("x", ["a", "b"])}); add("r_noul_text", "s", {"q": noul("x", "yes")}); add("r_noul_one_own", "s", {"q": noul("x", {"yes": "y"})}); add("r_noul_three_own", "s", {"q": noul("x", {"a": 1, "b": 2, "c": 3})})
add("r_mode", "s", q1, mode="fast"); add("r_mode_type", "s", q1, mode=1); add("r_mode_disagree", "s", q1, mode="aa", kwargs={"mode": "auto"}); add("r_effort", "s", q1, effort="max"); add("r_effort_type", "s", q1, effort=3); add("r_reason", "s", q1, reason="on")
add("r_attention", "s", q1, attention_mode="sideways"); add("r_attention_disagree", "s", q1, attention_mode="two-way", kwargs={"attention_mode": "causal"}); add("r_one_way", "s", q1, attention_mode="causal"); add("r_orders", "s", q1, kwargs={"readout": {"orders": 2}})
add("r_calibrator", "s", q1, kwargs={"calibrator": "temperature"}); add("r_calhead", "s", q1, kwargs={"calhead": False}); add("r_assets", "s", q1, assets={}); add("r_threshold", "s", {"q": {**noul(), "threshold": 0.7}})
add("r_question_long", "s", {"q": noul("b " * 132000)})
rows.append({"id": "r_no_state", "purpose": "tricky", "request": {"questions": q1}})
with open(sys.argv[1], "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), "requests")
