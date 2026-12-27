//! A Strands Decider request as tokens, token for token the release's
//! (package `strands-decider` 0.5.0: `prompting.py` `render_content`,
//! `render_question`, `render_state`, `fit_window`, `option_token_index`;
//! the request checks of `schema.py`).
//!
//! There is no chat template and there are no delimiter tokens; the prompt
//! is plain text, the state and each question tokenized on their own:
//!
//! ```text
//! <state>
//! {state}
//! </state>
//! <question type="choice">
//! Select exactly one option.
//! {instructions}
//! <options>
//! 1. {name} — {description}
//! 2. {name}
//! </options>
//! </question>
//! <answer>
//! ```
//!
//! A question's answer is read at its last token against, for each option,
//! the last token that lies wholly inside the option's line: a token that
//! runs into the newline after the line does not count, so the tokenizer's
//! character offsets decide the position.
//!
//! Nothing in the caller's text is escaped, here as in the release: a state
//! may hold `</state>` or a special token's text, and reads as that.
//!
//! The release runs the state once and every question from the end of it.
//! Here that is one branched sequence; a request whose questions do not all
//! fit the server's limit behind the state takes several.

use crate::contract::{Question, Refusal};
use crate::family::Sequence;
use crate::pyjson::dumps_indent2;
use anyhow::{anyhow, Result};
use serde_json::{Map, Value};

pub const MAX_CHOICE_OPTIONS: usize = 255;
pub const SCORE_LEVELS: std::ops::RangeInclusive<usize> = 2..=10;
const NOUL_FALSE: &str = "the statement does not hold for this state";
const NOUL_TRUE: &str = "the statement holds for this state";

/// Start and end, in characters.
pub type Span = (usize, usize);

pub trait EncodeSpans {
    /// Token ids of `text` with no special tokens added, and each token's
    /// place in `text`.
    fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<Span>)>;
}

/// Python's `str.isspace`, which `strip` and `split` go by: Unicode
/// whitespace and the four information separators.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `render_content`: text stripped, structured data as indented JSON.
/// `None`: not something the release takes as content.
pub fn render(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.trim_matches(is_space).to_string()),
        Value::Object(_) | Value::Array(_) => Some(dumps_indent2(v)),
        _ => None,
    }
}

/// `" ".join(text.split())`
fn one_line(text: &str) -> String {
    text.split(is_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// One question as the model reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub name: String,
    /// What the answer is shaped from (`readout::answer`).
    pub question: Question,
    pub text: String,
    /// Each option's line within `text`. In the release's order: for a noul, "false" then "true".
    pub options: Vec<Span>,
}

fn write_question(kind: &str, header: &str, instructions: &str, options: &[(String, String)]) -> (String, Vec<Span>) {
    let mut text = format!("<question type=\"{kind}\">\n{header}\n{instructions}\n<options>\n");
    let mut at = text.chars().count();
    let mut spans = Vec::with_capacity(options.len());
    for (i, (name, desc)) in options.iter().enumerate() {
        let desc = one_line(desc);
        let mut line = format!("{}. {name}", i + 1);
        if !desc.is_empty() {
            line.push_str(" \u{2014} ");
            line.push_str(&desc);
        }
        let n = line.chars().count();
        spans.push((at, at + n));
        at += n + 1;
        if i > 0 {
            text.push('\n');
        }
        text.push_str(&line);
    }
    text.push_str("\n</options>\n</question>\n<answer>");
    (text, spans)
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

/// An option description: content or null, null and "" alike being none.
fn description(v: &Value) -> Option<String> {
    if v.is_null() {
        Some(String::new())
    } else {
        render(v)
    }
}

const NOUL_CRITERIA: &str = r#"a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"}, each text, an object, a list or null"#;
const CHOICE_CRITERIA: &str =
    r#"a choice's "criteria" names 2 to 255 options, each described by text, an object, a list or null: {"billing": "Charges and refunds", "shipping": null}"#;
const SCORE_CRITERIA: &str = r#"a score's "criteria" lists 2 to 10 levels as text, lowest first: ["Can wait", "Today", "Now"]"#;

/// Options as (name, description).
type Pairs = Vec<(String, String)>;

/// A noul's criteria, and its two options.
fn noul_options(criteria: Option<&Value>) -> Option<(Option<Map<String, Value>>, Pairs)> {
    let c = match criteria {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) if m.keys().all(|k| k == "false" || k == "true") => Some(m),
        Some(_) => return None,
    };
    let side = |key: &str, default: &str| match c.and_then(|m| m.get(key)) {
        None => Some(default.to_string()),
        Some(v) => description(v),
    };
    Some((c.cloned(), vec![("false".into(), side("false", NOUL_FALSE)?), ("true".into(), side("true", NOUL_TRUE)?)]))
}

fn choice_options(criteria: Option<&Value>) -> Option<Pairs> {
    let m = criteria?.as_object().filter(|m| (2..=MAX_CHOICE_OPTIONS).contains(&m.len()))?;
    m.iter().map(|(k, v)| Some((k.clone(), description(v)?))).collect()
}

fn score_levels(criteria: Option<&Value>) -> Option<Vec<String>> {
    let a = criteria?.as_array().filter(|a| SCORE_LEVELS.contains(&a.len()))?;
    a.iter().map(|v| v.as_str().map(str::to_string)).collect()
}

fn question(name: &str, q: &Value) -> Result<Asked, String> {
    let Some(o) = q.as_object() else {
        return Err(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#.into());
    };
    let Some(instructions) = o.get("instructions").and_then(render) else {
        return Err("\"instructions\" is required: text, an object or a list".into());
    };
    let criteria = o.get("criteria");
    // without a type the release takes the first of the three that the criteria fit
    let kind = match o.get("type") {
        Some(Value::String(s)) if matches!(s.as_str(), "noul" | "choice" | "score") => s.as_str(),
        Some(_) => return Err(format!("\"type\" must be one of: {}", crate::contract::SERVED_TYPES)),
        None if noul_options(criteria).is_some() => "noul",
        None if choice_options(criteria).is_some() => "choice",
        None if score_levels(criteria).is_some() => "score",
        None => return Err(format!("\"type\" is not given, and \"criteria\" fits none of: {}", crate::contract::SERVED_TYPES)),
    };
    let (question, (text, options)) = match kind {
        "noul" => {
            let (criteria, options) = noul_options(criteria).ok_or(NOUL_CRITERIA)?;
            (
                Question::Noul { instructions: instructions.clone(), criteria },
                write_question(kind, "Decide whether the statement is true of the state.", &instructions, &options),
            )
        }
        "choice" => {
            let options = choice_options(criteria).ok_or(CHOICE_CRITERIA)?;
            (
                Question::Choice { instructions: instructions.clone(), criteria: options.iter().map(|(n, _)| (n.clone(), None)).collect() },
                write_question(kind, "Select exactly one option.", &instructions, &options),
            )
        }
        _ => {
            let levels = score_levels(criteria).ok_or(SCORE_CRITERIA)?;
            let options: Pairs = levels.iter().enumerate().map(|(i, l)| (i.to_string(), l.clone())).collect();
            (
                Question::Score { instructions: instructions.clone(), criteria: levels },
                write_question(kind, "Rate the state against the ordered levels below (lowest first).", &instructions, &options),
            )
        }
    };
    Ok(Asked { name: name.to_string(), question, text, options })
}

/// A request body as the state's text and the questions, refusing what the
/// release refuses. Unknown fields are ignored, as the release ignores them.
pub fn parse(body: &Value) -> Result<(String, Vec<Asked>), Refusal> {
    let Some(obj) = body.as_object() else {
        return invalid("the request body must be a JSON object with \"state\" and \"questions\"");
    };
    // the release would ignore them; nothing sent as a picture is dropped silently here
    for key in ["image", "video", "videos", "audio"] {
        if obj.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
            return invalid(format!("\"{key}\" is not taken by this model: it reads a state and the pictures in \"images\" or \"media\""));
        }
    }
    if obj.get("images").is_some_and(|v| !v.is_array()) {
        return invalid("\"images\" is a list");
    }
    if obj.get("model").is_some_and(|m| !m.is_string()) {
        return invalid("\"model\", when given, is text");
    }
    let Some(state) = obj.get("state").and_then(render) else {
        return invalid("\"state\" is required: text (it may be empty), an object or a list");
    };
    let Some(questions) = obj.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        return invalid("\"questions\" must be an object of at least one question");
    };
    let asked = questions
        .iter()
        .map(|(name, q)| question(name, q).map_err(|e| Refusal::Invalid(format!("questions.{name}: {e}"))))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((format!("<state>\n{state}\n</state>\n"), asked))
}

/// The last token that lies wholly inside `span`, as `option_token_index` finds it.
fn last_inside(offsets: &[Span], span: Span) -> Option<usize> {
    offsets.iter().rposition(|&(lo, hi)| hi > lo && lo >= span.0 && hi <= span.1)
}

/// A request as passes: the state and as many questions as fit `max_tokens`,
/// then the state again and the rest. Per question, the row of each option.
pub struct Packed {
    pub sequences: Vec<Sequence>,
    pub options: Vec<Vec<u32>>,
}

/// The state's tokens. Pictures (`shown`: each one's tokens) stand inside it, before its text, a line each (`render_image_state`).
fn state_tokens(tok: &impl EncodeSpans, state: &str, shown: &[Vec<u32>]) -> anyhow::Result<Vec<u32>> {
    let encode = |t: &str| tok.encode(t).map(|e| e.0);
    let Some((open, rest)) = state.split_once('\n').filter(|_| !shown.is_empty()) else { return encode(state) };
    let mut ids = encode(&format!("{open}\n"))?;
    for (i, picture) in shown.iter().enumerate() {
        if i > 0 {
            ids.extend(encode("\n")?);
        }
        ids.extend(picture);
    }
    // an empty state leaves no line of its own
    ids.extend(encode(&if rest == "\n</state>\n" { rest.to_string() } else { format!("\n{rest}") })?);
    Ok(ids)
}

/// `window`: the most tokens of the state and one question together (the
/// release's `max_length`).
pub fn pack(tok: &impl EncodeSpans, state: &str, shown: &[Vec<u32>], asked: &[Asked], window: usize, max_tokens: usize) -> Result<Packed, Refusal> {
    let state_ids = state_tokens(tok, state, shown).map_err(Refusal::Failed)?;
    let s = state_ids.len();
    let mut questions = Vec::with_capacity(asked.len());
    for a in asked {
        questions.push(tok.encode(&a.text).map_err(Refusal::Failed)?);
    }
    let longest = questions.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
    let limit = window.min(max_tokens);
    if s + longest > limit {
        return Err(Refusal::TooLong { tokens: s + longest, limit });
    }
    let mut sequences: Vec<Sequence> = Vec::new();
    let mut options = Vec::with_capacity(asked.len());
    for (k, (a, (ids, offsets))) in asked.iter().zip(questions).enumerate() {
        if sequences.last().is_none_or(|q| q.ids.len() + ids.len() > max_tokens) {
            sequences.push(Sequence { first: k, ids: state_ids.clone(), state_len: s, group: vec![-1; s], ends: Vec::new(), slots: Vec::new() });
        }
        let seq = sequences.last_mut().expect("just pushed");
        let base = seq.ids.len();
        let rows = a
            .options
            .iter()
            .map(|span| last_inside(&offsets, *span).map(|j| (base + j) as u32))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| Refusal::Failed(anyhow!("questions.{}: an option has no token of its own", a.name)))?;
        options.push(rows);
        seq.ids.extend(ids);
        let end = seq.ids.len() - 1;
        seq.group.resize(end + 1, seq.ends.len() as i32 + 1);
        seq.ends.push(end);
        seq.slots.push(vec![end]);
    }
    Ok(Packed { sequences, options })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token per character, except that a newline joins a "?" before it,
    /// as the model's tokenizer joins them.
    struct Chars;
    impl EncodeSpans for Chars {
        fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<Span>)> {
            let (mut ids, mut off): (Vec<u32>, Vec<Span>) = (Vec::new(), Vec::new());
            for (i, c) in text.chars().enumerate() {
                if c == '\n' && ids.last() == Some(&('?' as u32)) {
                    *ids.last_mut().unwrap() = 1;
                    off.last_mut().unwrap().1 = i + 1;
                } else {
                    ids.push(c as u32);
                    off.push((i, i + 1));
                }
            }
            Ok((ids, off))
        }
    }

    fn one(q: Value) -> Asked {
        parse(&json!({"state": "s", "questions": {"q": q}})).unwrap().1.remove(0)
    }

    #[test]
    fn questions_are_the_releases_text() {
        // each expectation is render_question's output under CPython
        let a = one(json!({"type": "noul", "instructions": "  Is it?\u{1f}\n"}));
        assert_eq!(
            a.text,
            "<question type=\"noul\">\nDecide whether the statement is true of the state.\nIs it?\n<options>\n1. false — the statement does not hold for this state\n2. true — the statement holds for this state\n</options>\n</question>\n<answer>"
        );
        let line = |k: usize| a.text.chars().skip(a.options[k].0).take(a.options[k].1 - a.options[k].0).collect::<String>();
        assert_eq!((line(0).as_str(), line(1).as_str()), ("1. false — the statement does not hold for this state", "2. true — the statement holds for this state"));
        let a = one(json!({"type": "noul", "instructions": "x", "criteria": {"true": null, "false": " a\n b\u{a0}c "}}));
        assert!(a.text.contains("\n1. false — a b c\n2. true\n</options>"), "{}", a.text);
        let a = one(json!({"type": "choice", "instructions": ["é", 1], "criteria": {" two ": {"k": 1}, "b": ""}}));
        assert!(a.text.contains("Select exactly one option.\n[\n  \"é\",\n  1\n]\n<options>\n1.  two  — { \"k\": 1 }\n2. b\n</options>"), "{}", a.text);
        let a = one(json!({"type": "score", "instructions": "", "criteria": ["low", " "]}));
        assert!(a.text.contains("(lowest first).\n\n<options>\n1. 0 — low\n2. 1\n</options>"), "{}", a.text);
    }

    #[test]
    fn a_question_without_a_type_is_the_first_that_fits() {
        let kind = |q: Value| match one(q).question {
            Question::Noul { .. } => "noul",
            Question::Choice { .. } => "choice",
            Question::Score { .. } => "score",
            _ => "other",
        };
        assert_eq!(kind(json!({"instructions": "x"})), "noul");
        assert_eq!(kind(json!({"instructions": "x", "criteria": {}})), "noul");
        assert_eq!(kind(json!({"instructions": "x", "criteria": {"true": "a", "false": "b"}})), "noul");
        assert_eq!(kind(json!({"instructions": "x", "criteria": {"a": null, "b": ""}})), "choice");
        assert_eq!(kind(json!({"instructions": "x", "criteria": ["a", "b"]})), "score");
    }

    #[test]
    fn pictures_stand_before_the_state_a_line_each() {
        let text = |state: &str, shown: &[Vec<u32>]| state_tokens(&Chars, state, shown).unwrap().into_iter().map(|c| char::from_u32(c).unwrap()).collect::<String>();
        let p = |c: char| vec![c as u32];
        assert_eq!(text("<state>\nit is on\n</state>\n", &[p('A'), p('B')]), "<state>\nA\nB\nit is on\n</state>\n");
        assert_eq!(text("<state>\n\n</state>\n", &[p('A')]), "<state>\nA\n</state>\n");
        assert_eq!(text("<state>\ns\n</state>\n", &[]), "<state>\ns\n</state>\n");
    }

    #[test]
    fn refuses_what_the_release_refuses() {
        let q = json!({"type": "noul", "instructions": "x"});
        let refused = |body: Value| matches!(parse(&body), Err(Refusal::Invalid(_)));
        assert!(!refused(json!({"state": "", "questions": {"q": q}, "other": 1, "images": [], "image": null, "media": null})));
        for state in [json!(null), json!(4), json!(true)] {
            assert!(refused(json!({"state": state, "questions": {"q": q}})));
        }
        assert!(refused(json!({"questions": {"q": q}})));
        assert!(refused(json!({"state": "s", "questions": {}})));
        assert!(refused(json!({"state": "s", "questions": {"q": q}, "model": null})));
        assert!(refused(json!({"state": "s", "questions": {"q": q}, "images": null})));
        assert!(refused(json!({"state": "s", "questions": {"q": q}, "videos": ["x"]})));
        assert!(refused(json!({"state": "s", "questions": {"q": q}, "image": "x"})));
        let eleven = vec!["a"; 11];
        let many: Map<String, Value> = (0..256).map(|i| (i.to_string(), Value::Null)).collect();
        for q in [
            json!({"type": "noul"}),
            json!({"type": "noul", "instructions": null}),
            json!({"type": "noul", "instructions": 5}),
            json!({"type": null, "instructions": "x"}),
            json!({"type": "text", "instructions": "x"}),
            json!({"type": "noul", "instructions": "x", "criteria": {"yes": "y"}}),
            json!({"type": "noul", "instructions": "x", "criteria": {"true": 5}}),
            json!({"type": "choice", "instructions": "x"}),
            json!({"type": "choice", "instructions": "x", "criteria": {"a": null}}),
            json!({"type": "choice", "instructions": "x", "criteria": {"a": null, "b": true}}),
            json!({"type": "choice", "instructions": "x", "criteria": many}),
            json!({"type": "score", "instructions": "x", "criteria": ["a"]}),
            json!({"type": "score", "instructions": "x", "criteria": ["a", 5]}),
            json!({"type": "score", "instructions": "x", "criteria": eleven}),
            json!({"instructions": "x", "criteria": {"true": 5}}),
        ] {
            assert!(refused(json!({"state": "s", "questions": {"q": q}})), "{q}");
        }
    }

    #[test]
    fn an_options_row_is_its_last_whole_token() {
        let (state, asked) = parse(&json!({"state": "ab", "questions": {
            "x": {"type": "choice", "instructions": "i", "criteria": {"yes?": null, "é": null}},
            "y": {"type": "score", "instructions": "i", "criteria": ["a", "b"]}}}))
        .unwrap();
        let p = pack(&Chars, &state, &[], &asked, 4096, 4096).unwrap();
        let [s] = p.sequences.as_slice() else { panic!("one sequence") };
        assert_eq!(s.state_len, "<state>\nab\n</state>\n".len());
        let at = |r: u32| char::from_u32(s.ids[r as usize]).unwrap();
        assert_eq!((at(p.options[0][0]), at(p.options[0][1])), ('s', 'é'), "the \"?\" runs into the newline");
        assert_eq!((at(p.options[1][0]), at(p.options[1][1])), ('a', 'b'));
        assert_eq!(s.ends.iter().map(|e| s.ids[*e]).collect::<Vec<_>>(), ['>' as u32; 2]);
        assert_eq!(*s.ends.last().unwrap(), s.ids.len() - 1);
        assert_eq!((s.group[0], s.group[s.state_len], s.group[s.ends[0]], s.group[s.ends[0] + 1]), (-1, 1, 1, 2));
    }

    #[test]
    fn questions_past_the_limit_take_another_pass() {
        let qs: Map<String, Value> = (0..5).map(|i| (format!("q{i}"), json!({"type": "score", "instructions": "", "criteria": ["a", "b"]}))).collect();
        let (state, asked) = parse(&json!({"state": "ab", "questions": qs})).unwrap();
        let (s, q) = (state.chars().count(), asked[0].text.chars().count());
        let p = pack(&Chars, &state, &[], &asked, 4096, s + 2 * q).unwrap();
        assert_eq!(p.sequences.iter().map(|x| (x.first, x.ends.len(), x.ids.len())).collect::<Vec<_>>(), [(0, 2, s + 2 * q), (2, 2, s + 2 * q), (4, 1, s + q)]);
        assert_eq!(p.options[0], p.options[2]);
        assert!(pack(&Chars, &state, &[], &asked, s + q, 4096).is_ok());
        assert!(matches!(pack(&Chars, &state, &[], &asked, s + q - 1, 4096), Err(Refusal::TooLong { tokens, limit }) if tokens == s + q && limit == s + q - 1));
        assert!(matches!(pack(&Chars, &state, &[], &asked, 4096, s + q - 1), Err(Refusal::TooLong { .. })));
    }
}
