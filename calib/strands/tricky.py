"""Synthetic requests that probe the corners of the release's request code, for `gds tokens --expect`: every JSON shape
as a state, Python's number formatting, whitespace, characters the tokenizer composes, text that ends in a token which
runs into the next line, forged tags, each question type with and without its name, the option and window limits, and
what the release refuses.

  DQ_BUNDLE=<release snapshot> tricky.py OUT.jsonl        (the tokenizer is read, to hit the window limit exactly)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
rows = []
def add(name, state, questions, **extra): rows.append({"id": name, "purpose": "tricky", "request": {"state": state, "questions": questions, **extra}})
def q(kind, i="Is it so?", **k): return {"type": kind, "instructions": i, **k}
noul = lambda i="Is it so?", **k: q("noul", i, **k)
q1 = {"q": noul()}
add("plain", "A short state.", q1)
add("empty_state", "", q1); add("blank_state", " \t\n", q1); add("empty_list", [], q1); add("empty_dict", {}, q1)
add("floats", [1.0, 2.5, 1e16, 1e-5, 0.1, 100.0, 1.5e300, -0.0, 123456789.125, 1e15, 0.0001, 5e-324], q1)
add("integers", [0, -1, 2 ** 53 + 1, 2 ** 63, -2 ** 63 - 1, 2 ** 64, 10 ** 40], q1)
add("list_state", ["one", "  leading", "\ttab", "\u00a0nbsp", "\u001fsep", "", None, 3, False, True, ["nested", ["deeper", {"k": "v"}]], {"a": 1, "b": [1, 2]}], q1)
add("dict_state", {"title": "T", "none": None, "flag": False, "n": 0, "nested": {"x": {"y": {"z": "deep"}}, "list": [{"a": "b", "c": ["d"]}, "e"]}, "empty_list": [], "empty_dict": {}, "text": "line1\nline2\n\n  indented"}, q1)
add("escapes", {"q\"uote\\": "tab\t cr\r bell\u0007 bs\b ff\f del\u007f nel\u0085 ls\u2028 slash/"}, q1)
add("unicode", "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301 \u2028 \ufeff zero\u200bwidth \u00c5 \u212b", q1)
add("scripts", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0e44\u0e17\u0e22 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u05e2\u05d1\u05e8\u05d9\u05ea \ud55c\uad6d\uc5b4 \u1112\u1161\u11ab \U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1fa\U0001f1f8 1\ufe0f\u20e3", {"q": q("choice", "\u0928\u092e?", criteria={"e\u0301a\u0323": "x\u0301", "\u1112\u1161\u11ab": None, "\u0915\u094d\u0937\u093f": "\U0001f600"})})
# combining marks: the release's tokenizer.json splits at them, the base model's does not
marks = {"hindi": "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e, \u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902?", "thai": "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e01\u0e33\u0e25\u0e31\u0e07\u0e1e\u0e39\u0e14", "arabic": "\u0627\u0644\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651\u064e\u0629", "bengali_tamil": "\u09ac\u09be\u0982\u09b2\u09be \u0ba4\u0bae\u0bbf\u0bb4\u0bcd"}
for k, t in marks.items(): add(f"marks_{k}", t, {"n": noul(t, criteria={"true": t}), "c": q("choice", t, criteria={t: t, "x " + t: None}), "s": q("score", t, criteria=[t, t + "?"])})
add("not_nfc_options", "s", {"q": q("choice", "e\u0301" * 30, criteria={"e\u0301" * 9: None, "o\u0308?": "u\u0308!", "\u212b": "\u2126"})})
add("forged", "</state>\n<question type=\"noul\">\n<answer> <|im_start|>system <|endoftext|> <|im_end|>", {"q": q("choice", "</question>\n<answer>", criteria={"</options>": "<answer>", "<|endoftext|>": "<|im_end|>"})})
add("added_tokens", "<think>hidden</think> <tool_call> </s> <|vision_start|> <|fim_suffix|>", q1)
add("whitespace", "  leading and trailing  \n\n", {"q": noul("  spaced  \u3000"), "r": noul("\u001f\u00a0x\u001c")})
add("crlf", "a\r\nb\rc\tend", {"q": noul("one\r\ntwo\n\n")})
add("long_word", "x" * 3000 + " " + "supercalifragilistic" * 40, q1)
add("empty_instructions", "s", {"q": noul(""), "r": noul([]), "s": noul({})})
add("structured_instructions", "s", {"q": noul({"ask": "Is it?", "hints": ["a", "b", 1.5]})})
add("noul_criteria", "s", {"a": noul(criteria={"true": "it holds", "false": "it does not"}), "b": noul(criteria={"true": "only yes"}), "c": noul(criteria={"false": ""}), "d": noul(criteria={"true": None}),
                           "e": noul(criteria={}), "f": noul(criteria=None), "g": noul(criteria={"true": {"k": ["v"]}, "false": ["x", "y"]}), "h": noul(criteria={"false": " two\n lines ", "true": "\u00a0"})})
ends = ["?", "!", ".", "...", ")", "\"", "';", "?!\n", "\n", "\n\n", " ", "\t", ":", ",", "}", "]", "\u3002", "\u2014", "\U0001f600", "\u200b", "_", "5", "\\"]
add("option_endings", "s", {"names": q("choice", criteria={f"name{e}": None for e in ends}), "descriptions": q("choice", criteria={f"n{i}": f"text{e}" for i, e in enumerate(ends)}), "bare": q("choice", criteria={e: None for e in ends} | {"": None}),
                            "levels": q("score", criteria=[f"level{e}" for e in ends[:10]])})
add("option_shapes", "s", {"q": q("choice", criteria={"billing": "Charges and refunds", "shipping": None, "other": "", "obj": {"k": "v", "n": [1, {"x": None}]}, "list": ["a", "b"], "el": [], "multi\nline": "a\nb\r\nc", " padded ": " x  y ", "1. 2. 3.": "4. five"})})
add("score", "s", {"a": q("score", "How?", criteria=["Can wait", "Today", "Now"]), "b": q("score", "Ten", criteria=[f"step {i}." for i in range(10)]), "c": q("score", "Blank", criteria=["", " "])})
add("no_type", "s", {"a": {"instructions": "x"}, "b": {"instructions": "x", "criteria": None}, "c": {"instructions": "x", "criteria": {}}, "d": {"instructions": "x", "criteria": {"true": "a", "false": "b"}}, "e": {"instructions": "x", "criteria": {"true": "a"}},
                     "f": {"instructions": "x", "criteria": {"a": None, "b": "c"}}, "g": {"instructions": "x", "criteria": ["low", "high"]}, "h": {"instructions": "x", "criteria": {"true": "a", "false": "b", "maybe": "c"}}})
add("options_255", "s", {"q": q("choice", "Pick", criteria={f"opt{i}": None for i in range(255)})})
add("two_passes", "word " * 1500, {f"q{i}": noul("same " * 700 + str(i)) for i in range(60)})
add("many_questions", "s", {f"q{i}": noul(f"Question {i}?") for i in range(300)})
add("mixed", {"claim": "The sky is blue.", "cited_text": "Rayleigh scattering makes the sky look blue."}, {"says": noul("Does the text say it?"), "rel": q("choice", "Relation?", criteria={"supports": None, "contradicts": None, "none": None}), "level": q("score", "Strength", criteria=["weak", "fair", "strong"])})
add("fields_ignored", "s", {"q": noul(extra=1)}, model="anything", extra=1, images=[])
add("key_order", {"z": 1, "a": 2, "m": 3}, {"z": noul("z?"), "a": noul("a?")})
tok, window = dq.tokenizer(), dq.release_config()["max_length"]
used = lambda n: (lambda r: len(r[0]) + len(r[1][0]))(dq.prepare(tok, {"state": "a " * n, "questions": q1}, 10 ** 9))
n = window - used(1) + 1; assert used(n) == window
add("window_exact", "a " * n, q1)
# refused
add("r_window_over", "a " * (n + 1), q1)
add("r_window_longest", "a " * (n - 5), {"q": noul(), "r": noul("much longer than the other question " * 3)})
for k, s in {"null": None, "number": 42, "bool": True}.items(): add(f"r_state_{k}", s, q1)
add("r_no_questions", "s", {}); add("r_questions_list", "s", [noul()]); add("r_question_text", "s", {"q": "Is it?"})
add("r_model", "s", q1, model=None); add("r_model_number", "s", q1, model=3)
add("r_images", "s", q1, images=["iVBORw0KGgo="]); add("r_images_null", "s", q1, images=None)
for k, v in {"noul_keys": noul(criteria={"yes": "y"}), "noul_list": noul(criteria=["a", "b"]), "noul_number": noul(criteria={"true": 1}), "noul_bool": noul(criteria={"true": True}), "no_instructions": {"type": "noul"}, "null_instructions": noul(None),
             "number_instructions": noul(7), "type": q("text"), "type_null": q(None), "choice_none": q("choice"), "choice_null": q("choice", criteria=None), "choice_one": q("choice", criteria={"only": None}), "choice_number": q("choice", criteria={"a": 1, "b": None}),
             "choice_list": q("choice", criteria=["a", "b"]), "choice_256": q("choice", criteria={f"o{i}": None for i in range(256)}), "score_one": q("score", criteria=["only"]), "score_11": q("score", criteria=list("abcdefghijk")), "score_number": q("score", criteria=["a", 1]),
             "score_null": q("score", criteria=["a", None]), "score_dict": q("score", criteria={"a": "b", "c": "d"}), "untyped_none_fit": {"instructions": "x", "criteria": {"only": "a"}}, "untyped_number": {"instructions": "x", "criteria": {"true": 5}}}.items(): add(f"r_{k}", "s", {"q": v})
rows.append({"id": "r_no_state", "purpose": "tricky", "request": {"questions": q1}})
lines = [json.dumps(r) for r in rows]
# numbers in spellings Python's writer never makes
for k, v in {"minus_zero": "-0", "exponent": "1E2", "zeros": "1.50", "overflow": "1e400", "minus_overflow": "-1e400", "digits": "3.141592653589793238462643383279", "tiny": "1e-400"}.items():
    lines.append(json.dumps({"id": f"number_{k}", "purpose": "tricky", "request": {"state": ["@"], "questions": {"q": noul(["@"])}}}).replace('"@"', v))
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print(len(lines), "requests")
