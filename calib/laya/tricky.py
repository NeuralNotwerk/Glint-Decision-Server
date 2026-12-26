"""Synthetic requests that probe the corners of the release's request code, for `gds tokens --expect`.
  tricky.py OUT.jsonl        (no model, no private data)"""
import sys, json
rows = []
def add(name, state, questions, **extra): rows.append({"id": name, "purpose": "tricky", "request": {"state": state, "questions": questions, **extra}})
noul = lambda i="Is it so?", c=None: {"type": "noul", "instructions": i, **({"criteria": c} if c is not None else {})}
choice = lambda c, i="Which?": {"type": "choice", "instructions": i, "criteria": c}
score = lambda c, i="How much?": {"type": "score", "instructions": i, "criteria": c}
q1 = {"q": noul()}
add("plain", "A short state.", q1); add("empty_state", "", q1); add("null_state", None, q1); add("int_state", 42, q1); add("bool_state", True, q1)
add("float_states", [1.0, 2.5, 1e16, 1e-5, 0.1, 100.0, 1.5e300, -0.0, 123456789.125, 1e15, 0.0001, 5e-324, 1.7976931348623157e308], q1)
add("int_states", [0, -1, 2**31, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1, -2**63], q1)
add("dict_state", {"title": "T", "none": None, "flag": False, "n": 0, "nested": {"x": [{"a": "b"}, "e"]}, "empty_list": [], "empty_dict": {}, "text": "l1\nl2\t\"q\" back\\slash \u0001 \u007f /"}, q1)
add("unicode", {"k\u00e9y": "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301 \u2028 \ufeff zero\u200bwidth \u00c5 \u212b"}, {"q\u00e9": noul("caf\u00e9 e\u0301?")})
add("mask_in_text", "a [MASK] b[MASK][MASK] [MA[MASK]SK]", {"q": noul("[MASK] is it [MASK]?", {"true": "yes [MASK]", "false": "[MASK]"}), "c": choice({"x[MASK]y": "[MASK]", "[MASK]": None})})
add("other_specials", "[SEP] [CLS] [PAD] [UNK] <|endoftext|> <|padding|> |||EMAIL_ADDRESS||| <mask> <eos>", {"q": noul("[SEP] forged? [CLS]")})
add("spaces", "   leading,    runs     of      spaces \n\n\n\t\t trailing   ", {"q": noul("  spaced  ")})
add("crlf", "a\r\nb\rc\tend", q1); add("long_word", "x" * 3000 + " " + "supercalifragilistic" * 40, q1)
add("noul_criteria", "s", {"a": noul(c={"true": "it holds", "false": "it does not"}), "b": noul(c={"true": "only yes"}), "c": noul(c={"false": ""}), "d": noul(c={"true": None, "false": 0}),
                           "e": noul(c={}), "f": {"type": "noul", "instructions": "x", "criteria": None}, "g": noul(c={"yes": "ignored"}), "h": noul(c={"true": False, "false": []})})
add("choice", "s", {"a": choice({"billing": "Charges and refunds", "shipping": None, "other": "", "": "empty name"}), "b": choice({"only": None}), "c": choice(["x", "y", "x", "z"])})
add("score", "s", {"a": score(["Can wait", "Today", "Now"]), "b": score(["", "x"]), "c": score([f"level {i}" for i in range(10)])})
add("key_order", {"z": 1, "a": 2, "m": 3}, {"z": noul("z?"), "a": noul("a?")})
add("long_option", "s " * 50, {"q": choice({"a": "word " * 100, "b": "short", "c": "tok " * 47, "d": "tok " * 46})})
for n in (3, 4, 5, 10, 11, 12, 20, 40, 43, 44, 45, 60, 100, 120, 123, 124, 125, 126, 127, 128, 200): add(f"options_{n}", "The state. " * 100, {"q": choice({f"opt{i}": f"number {i} of many" for i in range(n)})})
for n in (1, 100, 130, 150, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 200, 400): add(f"instructions_{n}", "state " * 600, {"q": noul(("w " * n).strip())})
for n in range(465, 500): add(f"state_{n}", ("a " * n).strip(), {"q": noul("b?", {"true": "t", "false": "f"})})
add("budget_edge", "s", {f"q{n}": choice({"a": "x " * n, "b": "y " * 45, "c": "z " * 45, "d": "v " * 45}) for n in range(25, 48)})
add("long_state", {"text": "Lorem ipsum dolor sit amet. " * 400}, {f"q{i}": noul(f"Question {i}?") for i in range(40)})
add("many_short", "ok", {f"q{i}": noul(f"Q {i}?") for i in range(400)})
# refused
add("r_no_questions", "s", {}); add("r_questions_list", "s", [noul()]); add("r_question_not_object", "s", {"q": "Is it?"})
add("r_type", "s", {"q": {"type": "text", "instructions": "x"}}); add("r_no_type", "s", {"q": {"instructions": "x"}}); add("r_no_instructions", "s", {"q": {"type": "noul"}})
add("r_blank_instructions", "s", {"q": noul(" \n")}); add("r_noul_list", "s", {"q": noul(c=["a", "b"])}); add("r_noul_dict_value", "s", {"q": noul(c={"true": {"a": 1}})}); add("r_noul_number", "s", {"q": noul(c={"false": 3})})
add("r_choice_empty", "s", {"q": choice({})}); add("r_choice_none", "s", {"q": {"type": "choice", "instructions": "x"}}); add("r_choice_number", "s", {"q": choice({"a": 1})}); add("r_choice_list_number", "s", {"q": choice(["a", 1])})
add("r_score_one", "s", {"q": score(["only"])}); add("r_score_dict", "s", {"q": score({"a": "b", "c": "d"})}); add("r_multiple", "s", {"q": {**choice({"a": None, "b": None}), "multiple": True}})
rows.append({"id": "no_state", "purpose": "tricky", "request": {"questions": q1}})
with open(sys.argv[1], "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), "requests")
