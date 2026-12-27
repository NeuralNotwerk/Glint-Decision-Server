//! An Intern-Decision request as tokens, token for token the release's
//! (`inference.py`: `validate_request`, `compile_row`, `HFBackend.encode`,
//! and the checkpoint's `chat_template.jinja` for the three messages it is
//! ever given).
//!
//! The whole request is one causal chain in the Qwen chat layout:
//!
//! ```text
//! system     a fixed instruction
//! user       the state as indented JSON, then every question with its options
//!            as `    A = value: description`
//! assistant  an empty think block, then a JSON object with one `<decision>`
//!            for each question
//! ```
//!
//! Question k is answered at the token before the k-th `<decision>`, by the
//! logits of its options' symbols (A-Z, a-z, 0-9). Later questions see the
//! earlier ones (never their answers), so an answer depends on which other
//! questions are asked with it, as in the release.
//!
//! The release does not escape caller text: `<|im_end|>` in a state is that
//! token. Only `<decision>` is refused.

use crate::contract::{Question, Refusal};
use crate::family::qwen35::tokenizer::Encode;
use crate::family::Sequence;
use crate::pyjson::{dumps_compact, dumps_indent2};
use crate::pyrepr::py_str;
use anyhow::{anyhow, bail, Result};
use serde_json::Value;

pub const DECISION: &str = "<decision>";
pub const SYMBOLS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const SYSTEM: &str = "You are a careful decision assistant. Use the state and decision schema in the user message to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object mapping each field name to its chosen symbol. Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text.";
const YES: &str = "The answer is yes (affirmative, or align with the claim).";
const NO: &str = "The answer is no (negative, or disagree with the claim).";

/// The most pictures of a request.
pub const PICTURES: usize = 8;

/// The release's limits (`DecisionEngine`, `validate_request`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The whole input. The release's default; its caller may raise it.
    pub tokens: usize,
    pub questions: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { tokens: 8192, questions: 16 }
    }
}

/// One question as the model reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub name: String,
    /// What the answer is shaped from (`readout::answer`).
    pub question: Question,
    pub instructions: String,
    /// (value, description) in symbol order: for a noul, "no" then "yes".
    pub options: Vec<(String, String)>,
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

/// What Python's `str.strip()` removes: Rust's white space and the four
/// information separators.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `bool(value)`
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A request body as its state and questions, refusing what the release
/// refuses, and what a caller of `gds` could only mean as something this
/// family does not answer: video, `multiple`, and a score's levels as an
/// object of numbers (the answer has nowhere to put such keys). Other
/// unknown fields are ignored, as the release ignores them.
pub fn parse<'a>(body: &'a Value, limits: &Limits) -> Result<(&'a Value, Vec<Asked>), Refusal> {
    let Some(obj) = body.as_object() else {
        return invalid("the request body must be a JSON object with \"state\" and \"questions\"");
    };
    let Some(state) = obj.get("state") else {
        return invalid("\"state\" is required (it may be text, an object, a list, or null)");
    };
    if let Some(k) = ["image", "video", "videos", "audio"].iter().find(|k| obj.get(**k).is_some_and(truthy)) {
        return invalid(format!("\"{k}\" is not taken by this model: it reads a text state and the pictures in \"images\" or \"media\""));
    }
    let Some(questions) = obj.get("questions").and_then(Value::as_object).filter(|m| (1..=limits.questions).contains(&m.len())) else {
        return invalid(format!("\"questions\" must be an object of 1 to {} questions", limits.questions));
    };
    let most = SYMBOLS.len();
    let mut asked = Vec::with_capacity(questions.len());
    for (name, q) in questions {
        let bad = |msg: String| -> Refusal { Refusal::Invalid(format!("questions.{name}: {msg}")) };
        if name.is_empty() {
            return invalid("a question needs a non-empty name");
        }
        let Some(o) = q.as_object() else {
            return Err(bad(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#.into()));
        };
        if o.get("multiple").is_some_and(truthy) {
            return Err(bad("\"multiple\" (multiple choice) is not served for this model".into()));
        }
        let instructions = o.get("instructions").map(py_str).unwrap_or_default();
        let criteria = o.get("criteria");
        let (question, options) = match o.get("type").and_then(Value::as_str) {
            Some("noul") => {
                // criteria that are not an object are ignored by the release
                let c = criteria.and_then(Value::as_object);
                let named = |names: [&str; 3], default: &str| {
                    c.and_then(|m| m.iter().find(|(k, _)| names.contains(&k.to_lowercase().as_str()))).map_or(default.to_string(), |(_, v)| py_str(v))
                };
                let options = vec![("no".to_string(), named(["no", "false", "0"], NO)), ("yes".to_string(), named(["yes", "true", "1"], YES))];
                (Question::Noul { instructions: instructions.clone(), criteria: c.cloned() }, options)
            }
            Some("choice") => {
                let Some(m) = criteria.and_then(Value::as_object).filter(|m| (1..=most).contains(&m.len())) else {
                    return Err(bad(format!("a choice's \"criteria\" names 1 to {most} options: {{\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}}")));
                };
                let options = m.iter().map(|(k, v)| (k.clone(), py_str(v))).collect();
                (Question::Choice { instructions: instructions.clone(), criteria: m.keys().map(|k| (k.clone(), None)).collect() }, options)
            }
            Some("score") => {
                let Some(a) = criteria.and_then(Value::as_array).filter(|a| (1..=most).contains(&a.len())) else {
                    return Err(bad(format!("a score's \"criteria\" lists 1 to {most} levels, lowest first: [\"Can wait\", \"Today\", \"Now\"]")));
                };
                let levels: Vec<String> = a.iter().map(py_str).collect();
                let options = levels.iter().enumerate().map(|(i, l)| (i.to_string(), l.clone())).collect();
                (Question::Score { instructions: instructions.clone(), criteria: levels }, options)
            }
            _ => return Err(bad(format!("\"type\" must be one of: {}", crate::contract::SERVED_TYPES))),
        };
        asked.push(Asked { name: name.clone(), question, instructions, options });
    }
    Ok((state, asked))
}

/// The text the release tokenizes, `compile_row` through the chat template, in two parts: pictures go between them.
pub fn render(state: &Value, asked: &[Asked]) -> Result<[String; 2], Refusal> {
    let mut user = String::from("Return one answer for every field using the supplied answer symbols.\n\n## State\n");
    user.push_str(&dumps_indent2(state));
    user.push_str("\n## Decision schema\n");
    for (i, a) in asked.iter().enumerate() {
        if i > 0 {
            user.push('\n');
        }
        user.push_str(&format!("{}: {}", a.name, a.instructions));
        for (symbol, (value, description)) in SYMBOLS.chars().zip(&a.options) {
            user.push_str(&format!("\n    {symbol} = {value}: {description}"));
        }
    }
    if user.contains(DECISION) {
        return invalid(format!("the text {DECISION} is this model's answer marker and may not appear in a request"));
    }
    // json.dumps(dict.fromkeys(fields, "<decision>"), ensure_ascii=False, indent=4)
    let fields: Vec<String> = asked.iter().map(|a| format!("    {}: \"{DECISION}\"", dumps_compact(&Value::String(a.name.clone())))).collect();
    let skeleton = format!("{{\n{}\n}}", fields.join(",\n"));
    // the template takes a `</think>` in the assistant's text (here: in a question's name) as the end of its reasoning
    let (mut reasoning, mut content) = ("", skeleton.as_str());
    if let Some(at) = skeleton.find("</think>") {
        let before = skeleton[..at].trim_end_matches('\n');
        reasoning = before.rsplit("<think>").next().unwrap_or(before).trim_matches(py_space);
        content = skeleton.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n');
    }
    let head = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n");
    let rest = format!(
        "{}<|im_end|>\n<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n",
        user.trim_matches(py_space)
    );
    Ok([head, rest])
}

pub struct Prompt<T: Encode> {
    pub tok: T,
    marker: u32,
    /// The token of each symbol, in `SYMBOLS` order.
    pub symbols: Vec<u32>,
    pub limits: Limits,
}

impl<T: Encode> Prompt<T> {
    pub fn new(tok: T, limits: Limits) -> Result<Self> {
        let marker = tok.token_id(DECISION).ok_or_else(|| anyhow!("the tokenizer has no `{DECISION}` token: not a decision-tuned checkpoint"))?;
        let mut symbols = Vec::with_capacity(SYMBOLS.len());
        for c in SYMBOLS.chars() {
            match tok.encode(c.encode_utf8(&mut [0; 4]))?.as_slice() {
                [id] => symbols.push(*id),
                ids => bail!("the answer symbol {c} is {} tokens, not one", ids.len()),
            }
        }
        Ok(Prompt { tok, marker, symbols, limits })
    }

    /// The request as one chain. Every question's answer position is the
    /// token before its `<decision>`. `shown`: the pictures' tokens.
    pub fn pack(&self, shown: &[u32], state: &Value, asked: &[Asked]) -> Result<Sequence, Refusal> {
        let [head, rest] = render(state, asked)?;
        let ids = if shown.is_empty() {
            self.tok.encode(&(head + &rest)).map_err(Refusal::Failed)?
        } else {
            let mut ids = self.tok.encode(&head).map_err(Refusal::Failed)?;
            ids.extend(shown);
            ids.extend(self.tok.encode(&rest).map_err(Refusal::Failed)?);
            ids
        };
        if ids.len() > self.limits.tokens {
            return Err(Refusal::TooLong { tokens: ids.len(), limit: self.limits.tokens });
        }
        let ends: Vec<usize> = (1..ids.len()).filter(|i| ids[*i] == self.marker).map(|i| i - 1).collect();
        if ends.len() != asked.len() {
            // reachable only through a question's name that the chat template cuts at `</think>`
            return invalid("a question's name breaks the answer template (it holds a think delimiter)");
        }
        // one chain that all questions share: no row belongs to one of them
        Ok(Sequence { first: 0, state_len: ids.len(), group: vec![-1; ids.len()], slots: ends.iter().map(|e| vec![*e]).collect(), ends, ids })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token per character, `<decision>` one token.
    struct Chars;
    impl Encode for Chars {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.replace(DECISION, "\u{1}").chars().map(|c| c as u32).collect())
        }
        fn token_id(&self, token: &str) -> Option<u32> {
            (token == DECISION).then_some(1)
        }
    }

    fn text(body: Value) -> Result<String, Refusal> {
        let (state, asked) = parse(&body, &Limits::default())?;
        render(state, &asked).map(|t| t.concat())
    }

    #[test]
    fn renders_the_releases_text() {
        let t = text(json!({"state": {"a": 1}, "questions": {
            "team": {"type": "choice", "instructions": "Which?", "criteria": {"billing": "Payments", "x": null}},
            "urg": {"type": "score", "instructions": "Rate.", "criteria": ["Low", 2]},
            "r": {"type": "noul", "criteria": {"True": ["ok"], "no": "n "}},
            "p": {"type": "noul", "instructions": "Plain? ", "criteria": ["ignored"]},
        }}))
        .unwrap();
        // the user and assistant turns as the release's compile_row and chat template give them
        let want = "<|im_start|>user\nReturn one answer for every field using the supplied answer symbols.\n\n## State\n{\n  \"a\": 1\n}\n## Decision schema\n\
team: Which?\n    A = billing: Payments\n    B = x: None\n\
urg: Rate.\n    A = 0: Low\n    B = 1: 2\n\
r: \n    A = no: n \n    B = yes: ['ok']\n\
p: Plain? \n    A = no: The answer is no (negative, or disagree with the claim).\n    B = yes: The answer is yes (affirmative, or align with the claim).<|im_end|>\n\
<|im_start|>assistant\n<think>\n\n</think>\n\n{\n    \"team\": \"<decision>\",\n    \"urg\": \"<decision>\",\n    \"r\": \"<decision>\",\n    \"p\": \"<decision>\"\n}<|im_end|>\n";
        assert!(t.starts_with(&format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n")));
        assert_eq!(&t[t.find("<|im_start|>user").unwrap()..], want);
    }

    #[test]
    fn the_end_of_the_schema_is_trimmed() {
        let t = text(json!({"state": "s", "questions": {"q": {"type": "choice", "instructions": "", "criteria": {"a": "x \u{1f}\n\u{a0}"}}}})).unwrap();
        assert!(t.contains("    A = a: x<|im_end|>\n"));
    }

    #[test]
    fn a_think_delimiter_in_a_name_moves_the_reasoning() {
        let t = text(json!({"state": "s", "questions": {"a": {"type": "noul"}, "b</think>c": {"type": "noul"}}})).unwrap();
        assert!(t.ends_with("<|im_start|>assistant\n<think>\n{\n    \"a\": \"<decision>\",\n    \"b\n</think>\n\nc\": \"<decision>\"\n}<|im_end|>\n"));
        let p = Prompt::new(Chars, Limits::default()).unwrap();
        let pack = |body: Value| parse(&body, &p.limits).and_then(|(s, a)| p.pack(&[], s, &a));
        assert_eq!(pack(json!({"state": "s", "questions": {"a": {"type": "noul"}, "b</think>c": {"type": "noul"}}})).unwrap().ends.len(), 2);
        assert!(matches!(pack(json!({"state": "s", "questions": {"a": {"type": "noul"}, "b<think></think>c": {"type": "noul"}}})), Err(Refusal::Invalid(_))));
    }

    #[test]
    fn answers_are_read_before_each_marker() {
        let p = Prompt::new(Chars, Limits { tokens: 2000, questions: 16 }).unwrap();
        let body = json!({"state": "s", "questions": {"a": {"type": "noul"}, "b": {"type": "noul"}}});
        let (state, asked) = parse(&body, &p.limits).unwrap();
        let s = p.pack(&[], state, &asked).unwrap();
        assert_eq!(s.ends.len(), 2);
        for e in &s.ends {
            assert_eq!((s.ids[*e], s.ids[e + 1]), ('"' as u32, 1));
        }
        assert_eq!((s.state_len, s.group.len()), (s.ids.len(), s.ids.len()));
        assert_eq!(p.symbols.len(), 62);
        let n = s.ids.len();
        for (tokens, fits) in [(n, true), (n - 1, false)] {
            let p = Prompt::new(Chars, Limits { tokens, questions: 16 }).unwrap();
            assert_eq!(p.pack(&[], state, &asked).is_ok(), fits, "a limit of {tokens} for {n} tokens");
        }
    }

    #[test]
    fn refuses_what_the_release_refuses() {
        let q = json!({"q": {"type": "noul", "instructions": "x"}});
        let refused = |body: Value| matches!(text(body), Err(Refusal::Invalid(_)));
        assert!(!refused(json!({"model": "m", "state": null, "questions": q, "extra": 1, "images": []})));
        assert!(refused(json!({"questions": q})), "no state");
        assert!(refused(json!({"state": "s", "questions": {}})));
        assert!(refused(json!({"state": "s", "questions": {"": q["q"]}})));
        assert!(refused(json!({"state": "a <decision> b", "questions": q})));
        assert!(refused(json!({"state": "s", "questions": {"<decision>": q["q"]}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "text"}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "criteria": {}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "criteria": ["a"]}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "score", "criteria": []}}})));
        assert!(!refused(json!({"state": "s", "questions": {"q": {"type": "score", "criteria": ["one"]}}})));
        let options = |n: usize| (0..n).map(|i| (format!("o{i}"), json!(null))).collect::<serde_json::Map<_, _>>();
        assert!(!refused(json!({"state": "s", "questions": {"q": {"type": "choice", "criteria": options(62)}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "criteria": options(63)}}})));
        let many = |n: usize| (0..n).map(|i| (format!("q{i}"), q["q"].clone())).collect::<serde_json::Map<_, _>>();
        assert!(!refused(json!({"state": "s", "questions": many(16)})));
        assert!(refused(json!({"state": "s", "questions": many(17)})));
        // and what gds cannot answer in its own terms
        assert!(refused(json!({"state": "s", "questions": q, "videos": ["a.mp4"]})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "choice", "multiple": true, "criteria": {"a": null}}}})));
        assert!(refused(json!({"state": "s", "questions": {"q": {"type": "score", "criteria": {"1": "a", "5": "b"}}}})));
    }
}
