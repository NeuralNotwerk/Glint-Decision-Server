//! A Decider-4B request as tokens, token for token the release's
//! (`jev_runtime/schema.py`: `render`, `option_text`, `to_record`;
//! `jev_runtime/model.py`: `user_tokens`, `encode`; the request checks of
//! `vllm-fast-text/server.py`).
//!
//! There is no chat template. A request is packed as
//!
//! ```text
//! <|fim_prefix|> state
//! <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>     once per question
//! ```
//!
//! The answer is read at each question's `<|fim_suffix|>` (its "decide"
//! token) against the `<|box_end|>` that closes each option. Caller text can
//! never produce those five tokens: `<|name|>` in it is rewritten to
//! `<¦name¦>` before it is tokenized.
//!
//! Two releases use this layout with different rules around it ([`Rules`]):
//! Decider-4B's, above, and jaredpalmer/kev's (`kev/api.py`, `kev/model.py`,
//! `kev/serve.py`), from which Decider-4B's code was taken before kev changed
//! how a list of texts is rendered.
//!
//! The release runs one causal row per question, state + that question. Here
//! the request is one branched sequence: the state once, then every
//! question's branch continuing from the state's end (`Sequence::group`).

use crate::contract::{Question, Refusal};
use crate::family::Sequence;
use crate::pyjson::{is_non_finite, py_str};
use anyhow::{anyhow, Result};
use serde_json::Value;

/// state, question, option start, option end, decide
pub const SPECIAL: [&str; 5] = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"];
pub const MAX_OPTIONS: usize = 255;

/// Which release's request rules apply: what is refused, and how a list of texts is rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rules {
    /// `jev_runtime` and `vllm-fast-text/server.py`: unknown fields are refused, instructions are required,
    /// a score has at least two levels, and every list item loses its leading whitespace.
    Decider,
    /// `kev/api.py`: unknown fields are ignored, instructions may be left out, a score may have one level,
    /// nesting past 32 levels is refused, and a text in a list keeps its leading whitespace.
    Kev,
}

impl Rules {
    /// The name `arch.decider.request_rules` carries in a model file. Absent = Decider-4B's.
    pub fn named(name: Option<&str>) -> Result<Rules> {
        match name {
            None | Some("decider4b") => Ok(Rules::Decider),
            Some("kev") => Ok(Rules::Kev),
            Some(other) => Err(anyhow!("the model's request rules `{other}` are not known to this gds (it has: decider4b, kev)")),
        }
    }
    fn fewest_levels(self) -> usize {
        match self {
            Rules::Decider => 2,
            Rules::Kev => 1,
        }
    }
}

/// `kev/api.py` `MAX_DEPTH`: container levels inside one value (the state, instructions, a criterion).
pub const KEV_MAX_DEPTH: usize = 32;

/// Container levels nested inside one value: a scalar 0, `[]` 1, `{"a": [1]}` 2. The JSON parser bounds the recursion.
fn depth(v: &Value) -> usize {
    match v {
        Value::Array(a) => 1 + a.iter().map(depth).max().unwrap_or(0),
        Value::Object(o) => 1 + o.values().map(depth).max().unwrap_or(0),
        _ => 0,
    }
}

/// The release server's limits (`vllm-fast-text/server.py`; `kev/model.py` `SERVE_MAX_*`).
/// `usize::MAX` = the release has no such limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// State tokens, its leading delimiter included.
    pub state: usize,
    /// State + one question.
    pub row: usize,
    /// Sum over questions of state + question.
    pub expanded: usize,
    pub questions: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { state: 8192, row: 12288, expanded: 32768, questions: 16 }
    }
}

pub trait Encode {
    /// Token ids of `text`, with no special tokens added.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn token_id(&self, token: &str) -> Option<u32>;
}

/// Python's `str.lstrip()`: Unicode whitespace as `str.isspace` has it,
/// which is Rust's plus the four information separators.
fn lstrip(s: &str) -> &str {
    s.trim_start_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

impl Limits {
    /// What a model file that names these rules and no limits gets.
    pub fn of(rules: Rules) -> Limits {
        match rules {
            Rules::Decider => Limits::default(),
            Rules::Kev => Limits { state: 65536, row: 65536 + 8192, expanded: usize::MAX, questions: usize::MAX },
        }
    }
}

/// `schema.render`: a JSON value as the text the model reads. Field names are kept as labels.
pub fn render(v: &Value, indent: usize, rules: Rules) -> String {
    let pad = "  ".repeat(indent);
    match v {
        Value::Null => String::new(),
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) if rules == Rules::Kev => format!("{pad}- {s}"),
                _ => format!("{pad}- {}", lstrip(&render(x, indent + 1, rules))),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(o) => o
            .iter()
            .map(|(k, x)| if x.is_object() || x.is_array() { format!("{pad}{k}:\n{}", render(x, indent + 1, rules)) } else { format!("{pad}{k}: {}", render(x, 0, rules)) })
            .collect::<Vec<_>>()
            .join("\n"),
        // a float too large for 64 bits is Python's inf; Decider-4B's rules refuse it (`parse`)
        Value::Number(n) if is_non_finite(n) => if n.to_string().starts_with('-') { "-inf" } else { "inf" }.into(),
        scalar => py_str(scalar),
    }
}

/// Whether a value holds a number that Python reads as an infinity.
fn holds_infinity(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.iter().any(holds_infinity),
        Value::Object(o) => o.values().any(holds_infinity),
        Value::Number(n) => is_non_finite(n),
        _ => false,
    }
}

/// `schema.option_text`
fn option_text(name: &str, desc: Option<&Value>, rules: Rules) -> String {
    match desc {
        None | Some(Value::Null) => name.to_string(),
        Some(Value::String(s)) if s.is_empty() => name.to_string(),
        Some(d) => format!("{name}: {}", render(d, 0, rules)),
    }
}

/// `model._SPECIAL_RE.sub(r"<¦\1¦>", text)`: `<|name|>` with a name of letters, digits and `_`.
pub fn defuse(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut i, mut copied) = (0, 0);
    while i + 1 < b.len() {
        if b[i] == b'<' && b[i + 1] == b'|' {
            let mut j = i + 2;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 2 && j + 1 < b.len() && b[j] == b'|' && b[j + 1] == b'>' {
                out.push_str(&text[copied..i]);
                out.push_str("<¦");
                out.push_str(&text[i + 2..j]);
                out.push_str("¦>");
                i = j + 2;
                copied = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    out
}

/// One question as the model reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub name: String,
    /// What the answer is shaped from (`readout::answer`).
    pub question: Question,
    pub instructions: String,
    /// In the release's order: for a noul, "no" then "yes".
    pub options: Vec<String>,
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

/// A request body as the rendered state and questions, refusing what the release's server refuses.
pub fn parse(body: &Value, limits: &Limits, rules: Rules) -> Result<(String, Vec<Asked>), Refusal> {
    let Some(obj) = body.as_object() else {
        return invalid("the request body must be a JSON object with \"state\" and \"questions\"");
    };
    for key in obj.keys() {
        match key.as_str() {
            "model" | "state" | "questions" => {}
            "image" if obj[key].is_null() => {}
            "media" if obj[key].is_null() || obj[key].as_array().is_some_and(Vec::is_empty) => {}
            "image" | "media" => return invalid(format!("\"{key}\" is not served by gds: text states only")),
            _ if rules == Rules::Kev => {}
            other => return invalid(format!("unknown request field \"{other}\"")),
        }
    }
    if rules == Rules::Decider && holds_infinity(body) {
        return invalid("a number in the request is too large for a 64-bit float"); // json.dumps(request, allow_nan=False)
    }
    let Some(state) = obj.get("state") else {
        return invalid("\"state\" is required (it may be text, an object, a list, or null)");
    };
    let shallow = |v: &Value| rules != Rules::Kev || depth(v) <= KEV_MAX_DEPTH;
    if !shallow(state) {
        return invalid(format!("the state is nested deeper than {KEV_MAX_DEPTH} levels"));
    }
    let Some(questions) = obj.get("questions").and_then(Value::as_object).filter(|m| (1..=limits.questions).contains(&m.len())) else {
        return invalid(match limits.questions {
            usize::MAX => "\"questions\" must be an object of at least one question".to_string(),
            n => format!("\"questions\" must be an object of 1 to {n} questions"),
        });
    };
    let mut asked = Vec::with_capacity(questions.len());
    for (name, q) in questions {
        let bad = |msg: &str| -> Refusal { Refusal::Invalid(format!("questions.{name}: {msg}")) };
        let Some(o) = q.as_object() else {
            return Err(bad(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#));
        };
        if let Some(k) = o.keys().find(|k| rules == Rules::Decider && !matches!(k.as_str(), "type" | "instructions" | "criteria")) {
            return Err(bad(&format!("unknown question field \"{k}\"")));
        }
        let instructions = match o.get("instructions") {
            Some(i) => i,
            None if rules == Rules::Kev => &Value::Null,
            None => return Err(bad("\"instructions\" is required")),
        };
        let criteria = o.get("criteria");
        // each criterion is a value of its own: the list or object that holds them is not counted
        if !shallow(instructions) || criteria.is_some_and(|c| depth(c) > KEV_MAX_DEPTH + 1 && rules == Rules::Kev) {
            return Err(bad(&format!("instructions or a criterion nested deeper than {KEV_MAX_DEPTH} levels")));
        }
        let instr = render(instructions, 0, rules);
        let (question, options) = match o.get("type").and_then(Value::as_str) {
            Some("noul") => {
                let c = match criteria {
                    None | Some(Value::Null) => None,
                    Some(Value::Object(m)) => Some(m),
                    Some(_) => return Err(bad(r#"a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"}"#)),
                };
                if rules == Rules::Decider && c.is_some_and(|m| m.keys().any(|k| k != "false" && k != "true")) {
                    return Err(bad("a noul's \"criteria\" keys are \"false\" and/or \"true\""));
                }
                let options = vec![option_text("no", c.and_then(|m| m.get("false")), rules), option_text("yes", c.and_then(|m| m.get("true")), rules)];
                (Question::Noul { instructions: instr.clone(), criteria: c.cloned() }, options)
            }
            Some("choice") => {
                let Some(m) = criteria.and_then(Value::as_object).filter(|m| (1..=MAX_OPTIONS).contains(&m.len())) else {
                    return Err(bad(&format!("a choice's \"criteria\" names 1 to {MAX_OPTIONS} options: {{\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}}")));
                };
                let options = m.iter().map(|(k, v)| option_text(k, Some(v), rules)).collect();
                (Question::Choice { instructions: instr.clone(), criteria: m.keys().map(|k| (k.clone(), None)).collect() }, options)
            }
            Some("score") => {
                let Some(a) = criteria.and_then(Value::as_array).filter(|a| (rules.fewest_levels()..=MAX_OPTIONS).contains(&a.len())) else {
                    return Err(bad(&format!("a score's \"criteria\" lists {} to {MAX_OPTIONS} levels, lowest first: [\"Can wait\", \"Today\", \"Now\"]", rules.fewest_levels())));
                };
                let options: Vec<String> = a.iter().map(|x| render(x, 0, rules)).collect();
                (Question::Score { instructions: instr.clone(), criteria: options.clone() }, options)
            }
            _ => return Err(bad(&format!("\"type\" must be one of: {}", crate::contract::SERVED_TYPES))),
        };
        asked.push(Asked { name: name.clone(), question, instructions: instr, options });
    }
    Ok((render(state, 0, rules), asked))
}

pub struct Prompt<T: Encode> {
    pub tok: T,
    /// Ids of `SPECIAL`.
    ids: [u32; 5],
    pub limits: Limits,
    pub rules: Rules,
}

/// A packed request: the one branched sequence, and per question the
/// position of each option's closing token.
pub struct Packed {
    pub sequence: Sequence,
    pub options: Vec<Vec<u32>>,
    /// What the release's row-per-question run would process: per question, state + question.
    pub expanded: usize,
}

impl<T: Encode> Prompt<T> {
    pub fn new(tok: T, limits: Limits, rules: Rules) -> Result<Self> {
        let mut ids = [0u32; 5];
        for (slot, name) in ids.iter_mut().zip(SPECIAL) {
            *slot = tok.token_id(name).ok_or_else(|| anyhow!("the tokenizer has no `{name}` token"))?;
        }
        Ok(Prompt { tok, ids, limits, rules })
    }

    fn user(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        self.tok.encode(&defuse(text)).map_err(Refusal::Failed)
    }

    /// `model.encode(strict=True)` with the release server's limits.
    pub fn pack(&self, state: &str, asked: &[Asked]) -> Result<Packed, Refusal> {
        let [s_id, q_id, o_id, c_id, d_id] = self.ids;
        let state_tokens = self.user(state)?;
        if state_tokens.len() + 1 > self.limits.state {
            return Err(Refusal::TooLong { tokens: state_tokens.len() + 1, limit: self.limits.state });
        }
        let mut ids = Vec::with_capacity(state_tokens.len() + 1);
        ids.push(s_id);
        ids.extend(state_tokens);
        let state_len = ids.len();
        let mut group = vec![-1i32; state_len];
        let (mut ends, mut options) = (Vec::with_capacity(asked.len()), Vec::with_capacity(asked.len()));
        for (k, a) in asked.iter().enumerate() {
            let base = ids.len();
            ids.push(q_id);
            ids.extend(self.user(&a.instructions)?);
            let mut closes = Vec::with_capacity(a.options.len());
            for o in &a.options {
                ids.push(o_id);
                ids.extend(self.user(o)?);
                closes.push(ids.len() as u32);
                ids.push(c_id);
            }
            ends.push(ids.len());
            ids.push(d_id);
            let branch = ids.len() - base;
            if state_len + branch > self.limits.row {
                return Err(Refusal::TooLong { tokens: state_len + branch, limit: self.limits.row });
            }
            group.resize(ids.len(), k as i32 + 1);
            options.push(closes);
        }
        let expanded = state_len * asked.len() + (ids.len() - state_len);
        if expanded > self.limits.expanded {
            return Err(Refusal::TooLong { tokens: expanded, limit: self.limits.expanded });
        }
        Ok(Packed { sequence: Sequence { first: 0, ids, state_len, group, slots: ends.iter().map(|e| vec![*e]).collect(), ends }, options, expanded })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token per character; the delimiters are 1..=5.
    struct Chars;
    impl Encode for Chars {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32 + 100).collect())
        }
        fn token_id(&self, token: &str) -> Option<u32> {
            SPECIAL.iter().position(|s| *s == token).map(|i| i as u32 + 1)
        }
    }

    #[test]
    fn render_is_the_releases() {
        // each expectation is schema.render's output under CPython
        assert_eq!(render(&json!(null), 0, Rules::Decider), "");
        assert_eq!(render(&json!("  kept as is "), 0, Rules::Decider), "  kept as is ");
        assert_eq!(render(&json!(true), 0, Rules::Decider), "True");
        assert_eq!(render(&json!(3), 0, Rules::Decider), "3");
        assert_eq!(render(&json!(2.50), 0, Rules::Decider), "2.5");
        assert_eq!(render(&json!(1.0), 0, Rules::Decider), "1.0");
        assert_eq!(render(&json!({"a": "x", "b": null, "c": false}), 0, Rules::Decider), "a: x\nb: \nc: False");
        assert_eq!(render(&json!(["x", "  y", 2]), 0, Rules::Decider), "- x\n- y\n- 2");
        assert_eq!(render(&json!({"k": {"n": 1, "m": ["p", {"q": "r", "s": [1]}]}, "z": []}), 0, Rules::Decider), "k:\n  n: 1\n  m:\n    - p\n    - q: r\n      s:\n        - 1\nz:\n");
        assert_eq!(render(&json!([["a", "b"], []]), 0, Rules::Decider), "- - a\n  - b\n- ");
        assert_eq!(render(&json!(["\u{1f}\u{a0}x"]), 0, Rules::Decider), "- x");
    }

    #[test]
    fn caller_text_cannot_forge_a_delimiter() {
        assert_eq!(defuse("a <|fim_suffix|> b"), "a <¦fim_suffix¦> b");
        assert_eq!(defuse("<|a|><|b_2|>"), "<¦a¦><¦b_2¦>");
        assert_eq!(defuse("<|<|a|>|>"), "<|<¦a¦>|>");
        assert_eq!(defuse("<||> <|a b|> <|a|"), "<||> <|a b|> <|a|");
        assert_eq!(defuse("é<|x|>日"), "é<¦x¦>日");
        assert_eq!(defuse(""), "");
    }

    #[test]
    fn options_and_order() {
        let body = json!({"state": {"t": "x"}, "questions": {
            "a": {"type": "noul", "instructions": "A?"},
            "b": {"type": "noul", "instructions": "B?", "criteria": {"true": "it is", "false": ""}},
            "c": {"type": "choice", "instructions": "C?", "criteria": {"one": null, "two": "second", "three": 3}},
            "d": {"type": "score", "instructions": null, "criteria": ["low", 5]},
        }});
        let (state, asked) = parse(&body, &Limits::default(), Rules::Decider).unwrap();
        assert_eq!(state, "t: x");
        assert_eq!(asked[0].options, ["no", "yes"]);
        assert_eq!(asked[1].options, ["no", "yes: it is"]);
        assert_eq!(asked[2].options, ["one", "two: second", "three: 3"]);
        assert_eq!((asked[3].instructions.as_str(), &asked[3].options), ("", &vec!["low".to_string(), "5".to_string()]));
        assert_eq!(asked[2].question.cardinality(), 3);
    }

    #[test]
    fn refuses_what_the_release_refuses() {
        let l = Limits::default();
        let q = json!({"q": {"type": "noul", "instructions": "x"}});
        let refused = |body: Value| matches!(parse(&body, &l, Rules::Decider), Err(Refusal::Invalid(_)));
        assert!(parse(&json!({"model": "m", "state": null, "questions": q}), &l, Rules::Decider).is_ok());
        assert!(refused(json!({"questions": q})), "no state");
        assert!(refused(json!({"state": "s", "questions": {}})));
        assert!(refused(json!({"state": "s", "questions": q, "extra": 1})));
        assert!(refused(json!({"state": "s", "questions": q, "image": "data:"})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x", "multiple": false}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "noul"}}})), "no instructions");
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x", "criteria": {"yes": "y"}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": "x", "criteria": {}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "score", "instructions": "x", "criteria": ["only"]}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "text", "instructions": "x"}}})));
        let many: serde_json::Map<String, Value> = (0..17).map(|i| (format!("q{i}"), q["q"].clone())).collect();
        assert!(refused(json!({"state": "s", "questions": many})));
    }

    #[test]
    fn packs_one_state_and_a_branch_per_question() {
        let p = Prompt::new(Chars, Limits::default(), Rules::Decider).unwrap();
        let (state, asked) = parse(
            &json!({"state": "ab", "questions": {"x": {"type": "noul", "instructions": "q"}, "y": {"type": "choice", "instructions": "", "criteria": {"u": null}}}}),
            &p.limits,
            p.rules,
        )
        .unwrap();
        let packed = p.pack(&state, &asked).unwrap();
        let c = |ch: char| ch as u32 + 100;
        let s = &packed.sequence;
        #[rustfmt::skip]
        assert_eq!(s.ids, [1, c('a'), c('b'),
                           2, c('q'), 3, c('n'), c('o'), 4, 3, c('y'), c('e'), c('s'), 4, 5,
                           2, 3, c('u'), 4, 5]);
        assert_eq!(s.state_len, 3);
        assert_eq!(s.group, [-1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(s.ends, [14, 19]);
        assert_eq!(packed.options, [vec![8, 13], vec![18]]);
        assert_eq!(packed.expanded, 3 + 12 + 3 + 5);
    }

    #[test]
    fn limits_are_the_release_servers() {
        let l = Limits { state: 4, row: 12, expanded: 20, questions: 16 };
        let p = Prompt::new(Chars, l, Rules::Decider).unwrap();
        let ask = |state: &str, n: usize, instr: &str| {
            let qs: serde_json::Map<String, Value> = (0..n).map(|i| (format!("q{i}"), json!({"type": "noul", "instructions": instr}))).collect();
            let (s, a) = parse(&json!({"state": state, "questions": qs}), &l, Rules::Decider).unwrap();
            p.pack(&s, &a).map(|x| x.sequence.ids.len())
        };
        // a branch with an empty instruction is 11 tokens: q, (o n o c), (o y e s c), d
        assert_eq!(ask("", 1, "").unwrap(), 12);
        assert!(matches!(ask("abc", 1, ""), Err(Refusal::TooLong { tokens: 15, limit: 12 })), "state + question over the row limit");
        assert!(matches!(ask("abcd", 1, ""), Err(Refusal::TooLong { tokens: 5, limit: 4 })), "state with its delimiter over the state limit");
        assert!(matches!(ask("", 2, ""), Err(Refusal::TooLong { tokens: 24, limit: 20 })), "the expanded total");
    }

    #[test]
    fn kev_rules() {
        // each expectation is kev/api.py's under CPython
        let k = Rules::Kev;
        assert_eq!(render(&json!(["x", "  y", "\tz", ""]), 0, k), "- x\n-   y\n- \tz\n- ");
        assert_eq!(render(&json!({"a": ["  p", ["  q", {"b": "  r"}]]}), 0, k), "a:\n  -   p\n  - -   q\n    - b:   r");
        let l = Limits::of(k);
        let refused = |body: Value| matches!(parse(&body, &l, k), Err(Refusal::Invalid(_)));
        let q = json!({"q": {"type": "noul", "instructions": "x"}});
        // taken: unknown fields, no instructions, other noul keys, one level, more than 16 questions
        let (_, asked) = parse(
            &json!({"state": "s", "extra": 1, "questions": {
                "a": {"type": "noul", "multiple": false, "criteria": {"yes": "ignored", "true": "it is"}},
                "b": {"type": "score", "criteria": ["only"]},
            }}),
            &l,
            k,
        )
        .unwrap();
        assert_eq!((asked[0].instructions.as_str(), &asked[0].options), ("", &vec!["no".to_string(), "yes: it is".to_string()]));
        assert_eq!(asked[1].options, ["only"]);
        let many: serde_json::Map<String, Value> = (0..40).map(|i| (format!("q{i}"), q["q"].clone())).collect();
        assert!(!refused(json!({"state": "s", "questions": many})));
        // refused: no state, no questions, a picture, too deep
        assert!(refused(json!({"questions": q})));
        assert!(refused(json!({"state": "s", "questions": {}})));
        assert!(refused(json!({"state": "s", "questions": q, "image": "data:"})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "score", "criteria": []}}})));
        let nest = |n: usize| (0..n).fold(json!("x"), |v, _| json!([v]));
        assert!(!refused(json!({"state": nest(32), "questions": q})));
        assert!(refused(json!({"state": nest(33), "questions": q})));
        assert!(!refused(json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": nest(32), "criteria": {"a": nest(32)}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "criteria": {"a": nest(33)}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": nest(33)}}})));
        assert_eq!(Rules::named(None).unwrap(), Rules::Decider);
        assert_eq!(Rules::named(Some("kev")).unwrap(), k);
        assert!(Rules::named(Some("other")).is_err());
    }
}
