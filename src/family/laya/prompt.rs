//! A laya request as tokens, token for token the release's (`rl_common.py`:
//! `render_options`, `serialize_state`, `build_sequence`; `rl_agent_api.py`:
//! `system_one`).
//!
//! There is no chat template. Every question is a sequence of its own:
//!
//! ```text
//! [CLS] <type> question: <instructions> [SEP] ([MASK] option)* [SEP] state [SEP]
//! ```
//!
//! and the answer is read at the `[MASK]` in front of each option. The
//! question stands before the state and every token sees every other, so two
//! questions over one state share nothing. Their sequences may still ride in
//! one pass, one after another and blind to each other (`Sequence::group`
//! 1..N, `state_len` 0).
//!
//! The release cuts to its limits silently: an option to 48 tokens (fewer
//! when many options crowd the head), the instructions to what the options
//! leave, and the state to what the question leaves of `max_len`. That is
//! what it was trained and measured with, so it is done here too. Caller
//! text loses the mask token's text (a space takes its place); the text of
//! the other special tokens in it becomes those tokens, as in the release.

use crate::contract::{self, Question, Refusal};
use crate::family::Sequence;
use crate::pyjson;
use anyhow::{anyhow, Result};
use serde_json::{Map, Value};

/// The most rows of one pass that carries several questions; a request with
/// more takes several passes. `calib/laya/lq.py` packs the same way.
pub const PACK: usize = 8192;

pub trait Encode {
    /// Token ids of `text`, with no special tokens added.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn token_id(&self, token: &str) -> Option<u32>;
}

/// The tokenizer's special tokens (`tokenizer_config.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Specials {
    pub cls: String,
    pub sep: String,
    pub mask: String,
}

/// `rl_agent_config.json`'s sequence limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// One question's whole sequence.
    pub sequence: usize,
    /// Its instructions and options.
    pub head: usize,
}

/// The model's name of a question's type, and its row of the type table.
pub fn kind(q: &Question) -> Result<(&'static str, i32)> {
    match q {
        Question::Choice { .. } => Ok(("choice", 0)),
        Question::Score { .. } => Ok(("score", 1)),
        Question::Noul { .. } => Ok(("noul", 2)),
        other => Err(anyhow!("laya reads no {other:?}")),
    }
}

/// `x or default` for a noul's criterion, which the release then joins to text.
fn or_default<'a>(v: Option<&'a Value>, default: &'a str) -> Result<&'a str, Refusal> {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(default),
        Some(Value::String(s)) => Ok(if s.is_empty() { default } else { s }),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => Ok(default),
        Some(Value::Array(a)) if a.is_empty() => Ok(default),
        Some(Value::Object(o)) if o.is_empty() => Ok(default),
        Some(_) => Err(Refusal::Invalid("a noul's \"true\" and \"false\" criteria are text".into())),
    }
}

/// `render_options`: the options' texts, a noul's as false then true.
fn options(q: &Question) -> Result<Vec<String>, Refusal> {
    Ok(match q {
        Question::Choice { criteria, .. } => criteria
            .iter()
            .map(|(k, v)| match v.as_deref() {
                None | Some("") => k.clone(),
                Some(v) => format!("{k}: {v}"),
            })
            .collect(),
        Question::Score { criteria, .. } => criteria.iter().enumerate().map(|(i, c)| format!("level {i}: {c}")).collect(),
        Question::Noul { criteria, .. } => {
            let get = |k: &str| criteria.as_ref().and_then(|c| c.get(k));
            vec![
                format!("false: {}", or_default(get("false"), "no, the statement does not hold")?),
                format!("true: {}", or_default(get("true"), "yes, the statement holds")?),
            ]
        }
        other => return Err(Refusal::Failed(anyhow!("laya reads no {other:?}"))),
    })
}

/// A request body's state, as the text the model reads, and its questions.
/// The shared contract, plus the release's list of names for a choice.
pub fn parse(body: &Value) -> Result<(String, contract::Named), Refusal> {
    let obj = contract::body_object(body)?;
    let is_list = |q: &Value| q["type"] == "choice" && q["criteria"].is_array();
    let questions = match obj.get("questions").and_then(Value::as_object) {
        Some(qs) if qs.values().any(is_list) => {
            let mut qs = qs.clone();
            for q in qs.values_mut().filter(|q| is_list(q)) {
                let names: Option<Map<String, Value>> = q["criteria"].as_array().and_then(|a| a.iter().map(|v| Some((v.as_str()?.to_string(), Value::Null))).collect());
                if let Some(names) = names {
                    q["criteria"] = Value::Object(names);
                }
            }
            Some(Value::Object(qs))
        }
        _ => None,
    };
    let (state, questions) = match questions {
        None => contract::parse_body(body)?,
        Some(qs) => {
            let mut rewritten = Map::new();
            for (k, v) in obj.iter().filter(|(k, _)| k.as_str() != "questions" && k.as_str() != "state") {
                rewritten.insert(k.clone(), v.clone());
            }
            rewritten.insert("questions".into(), qs);
            let (_, named) = contract::parse_body(&Value::Object(rewritten))?;
            (obj.get("state").unwrap_or(&Value::Null), named)
        }
    };
    let state = match state {
        Value::String(s) => s.clone(),
        other => pyjson::dumps(other),
    };
    Ok((state, questions))
}

/// One question's sequence and the rows of its options' markers.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
}

/// A request's passes; per question, its options' rows in its pass.
pub struct Packed {
    pub sequences: Vec<Sequence>,
    pub options: Vec<Vec<u32>>,
}

pub struct Prompt<T: Encode> {
    pub tok: T,
    mask_text: String,
    cls: u32,
    sep: u32,
    mask: u32,
    pub limits: Limits,
}

impl<T: Encode> Prompt<T> {
    pub fn new(tok: T, names: &Specials, limits: Limits) -> Result<Self> {
        let id = |name: &str| tok.token_id(name).ok_or_else(|| anyhow!("the tokenizer has no `{name}` token"));
        let (cls, sep, mask) = (id(&names.cls)?, id(&names.sep)?, id(&names.mask)?);
        Ok(Prompt { tok, mask_text: names.mask.clone(), cls, sep, mask, limits })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        self.tok.encode(text).map_err(Refusal::Failed)
    }

    /// The state's tokens, of which a sequence takes the first that fit.
    pub fn state(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        self.encode(&text.replace(&self.mask_text, " "))
    }

    /// `build_sequence`
    pub fn row(&self, q: &Question, state: &[u32]) -> Result<Row, Refusal> {
        let (name, _) = kind(q).map_err(Refusal::Failed)?;
        let (Question::Noul { instructions, .. } | Question::Choice { instructions, .. } | Question::Score { instructions, .. }) = q else {
            return Err(Refusal::Failed(anyhow!("laya reads no {q:?}")));
        };
        let mut head = self.encode(&format!("{name} question: {}", instructions.replace(&self.mask_text, " ")))?;
        let mut opts = Vec::new();
        for o in options(q)? {
            let mut ids = vec![self.mask];
            ids.extend(self.encode(&format!(" {}", o.replace(&self.mask_text, " ")))?.into_iter().take(48));
            opts.push(ids);
        }
        let left = |opts: &[Vec<u32>]| self.limits.head as i64 - opts.iter().map(Vec::len).sum::<usize>() as i64;
        let mut budget = left(&opts);
        if budget < 16 {
            // too many or too long options: every one is cut to the same length
            let per = (self.limits.head.saturating_sub(16) / opts.len().max(1)).max(4);
            opts.iter_mut().for_each(|o| o.truncate(per));
            budget = left(&opts);
        }
        head.truncate(budget.max(8) as usize);
        let mut ids = vec![self.cls];
        ids.extend(head);
        ids.push(self.sep);
        let mut markers = Vec::with_capacity(opts.len());
        for o in &opts {
            markers.push(ids.len());
            ids.extend(o);
        }
        ids.push(self.sep);
        let room = self.limits.sequence.saturating_sub(ids.len() + 1);
        ids.extend(state.iter().take(room));
        ids.push(self.sep);
        ids.truncate(self.limits.sequence);
        if markers.last().is_some_and(|m| *m >= ids.len()) {
            return Err(Refusal::Invalid(format!("{} options do not fit this model's {} tokens for one question", markers.len(), self.limits.sequence)));
        }
        Ok(Row { ids, markers })
    }

    /// Every question's sequence, as many to a pass as `limit` rows hold.
    pub fn pack(&self, state: &str, questions: &[(String, Question)], limit: usize) -> Result<Packed, Refusal> {
        let state = self.state(state)?;
        let mut out = Packed { sequences: Vec::new(), options: Vec::with_capacity(questions.len()) };
        for (i, (name, q)) in questions.iter().enumerate() {
            let row = self.row(q, &state).map_err(|e| match e {
                Refusal::Invalid(m) => Refusal::Invalid(format!("questions.{name}: {m}")),
                e => e,
            })?;
            if row.ids.len() > limit {
                return Err(Refusal::TooLong { tokens: row.ids.len(), limit });
            }
            if out.sequences.last().is_none_or(|s| s.ids.len() + row.ids.len() > limit.min(PACK)) {
                out.sequences.push(Sequence { first: i, ids: Vec::new(), state_len: 0, group: Vec::new(), ends: Vec::new(), slots: Vec::new() });
            }
            let s = out.sequences.last_mut().expect("just pushed");
            let at = s.ids.len();
            s.ids.extend(&row.ids);
            s.group.resize(s.ids.len(), s.ends.len() as i32 + 1);
            s.ends.push(s.ids.len() - 1);
            s.slots.push(vec![s.ids.len() - 1]);
            out.options.push(row.markers.iter().map(|m| (at + m) as u32).collect());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token per character; the specials are 1, 2, 3.
    struct Chars;
    impl Encode for Chars {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32 + 100).collect())
        }
        fn token_id(&self, token: &str) -> Option<u32> {
            ["[CLS]", "[SEP]", "[MASK]"].iter().position(|s| *s == token).map(|i| i as u32 + 1)
        }
    }

    fn prompt(sequence: usize, head: usize) -> Prompt<Chars> {
        Prompt::new(Chars, &Specials { cls: "[CLS]".into(), sep: "[SEP]".into(), mask: "[MASK]".into() }, Limits { sequence, head }).unwrap()
    }

    fn text(ids: &[u32]) -> String {
        ids.iter().map(|i| match i { 1 => '<', 2 => '|', 3 => '#', c => char::from_u32(c - 100).unwrap() }).collect()
    }

    fn rows(p: &Prompt<Chars>, body: Value) -> Result<Vec<String>, Refusal> {
        let (state, qs) = parse(&body)?;
        let state = p.state(&state)?;
        qs.iter().map(|(_, q)| Ok(text(&p.row(q, &state)?.ids))).collect()
    }

    #[test]
    fn a_question_is_one_sequence_with_the_state_last() {
        let body = json!({"state": {"a": [1, null]}, "questions": {
            "n": {"type": "noul", "instructions": "ok[MASK]?", "criteria": {"true": "it is", "false": ""}},
            "c": {"type": "choice", "instructions": "C", "criteria": {"x": "ex", "y": null, "z": ""}},
            "l": {"type": "choice", "instructions": "L", "criteria": ["x", "y", "x"]},
            "s": {"type": "score", "instructions": "S", "criteria": ["lo", "hi"]},
        }});
        let got = rows(&prompt(512, 192), body).unwrap();
        assert_eq!(got[0], "<noul question: ok ?|# false: no, the statement does not hold# true: it is|{\"a\": [1, null]}|");
        assert_eq!(got[1], "<choice question: C|# x: ex# y# z|{\"a\": [1, null]}|");
        assert_eq!(got[2], "<choice question: L|# x# y|{\"a\": [1, null]}|");
        assert_eq!(got[3], "<score question: S|# level 0: lo# level 1: hi|{\"a\": [1, null]}|");
    }

    #[test]
    fn cuts_where_the_release_cuts() {
        let q = |body: Value, p: &Prompt<Chars>| rows(p, body).map(|r| r[0].clone());
        // the state to what is left of the sequence, its [SEP] kept: 24 tokens, 5 of the state, 1
        let got = q(json!({"state": "abcdefghij", "questions": {"q": {"type": "choice", "instructions": "C", "criteria": {"x": null}}}}), &prompt(30, 192)).unwrap();
        assert_eq!(got, "<choice question: C|# x|abcde|");
        // an option to 48 tokens after its marker
        let got = q(json!({"state": "", "questions": {"q": {"type": "choice", "instructions": "C", "criteria": {"y".repeat(60): null}}}}), &prompt(512, 192)).unwrap();
        assert_eq!(got.matches('y').count(), 47);
        // options over the head's budget: all to (40 - 16) / 2, the question to the 16 they leave
        let got = q(json!({"state": "", "questions": {"q": {"type": "choice", "instructions": "C", "criteria": {"y".repeat(20): null, "z".repeat(20): null}}}}), &prompt(512, 40)).unwrap();
        assert_eq!(got, format!("<choice question:|# {}# {}||", "y".repeat(10), "z".repeat(10)));
    }

    #[test]
    fn refuses_options_that_do_not_fit_and_criteria_that_are_no_text() {
        let many: Map<String, Value> = (0..200).map(|i| (format!("o{i}"), Value::Null)).collect();
        let refused = |q: Value| matches!(rows(&prompt(512, 192), json!({"state": "s", "questions": {"q": q}})), Err(Refusal::Invalid(_)));
        assert!(refused(json!({"type": "choice", "instructions": "C", "criteria": many})));
        assert!(refused(json!({"type": "choice", "instructions": "C", "criteria": ["a", 1]})));
        assert!(refused(json!({"type": "choice", "instructions": "C", "criteria": []})));
        assert!(refused(json!({"type": "noul", "instructions": "C", "criteria": {"true": 1}})));
        assert!(!refused(json!({"type": "noul", "instructions": "C", "criteria": {"true": 0, "false": false}})));
    }

    #[test]
    fn packs_questions_until_a_pass_is_full() {
        let p = prompt(512, 192);
        let (_, qs) = parse(&json!({"questions": {"a": {"type": "choice", "instructions": "A", "criteria": ["x"]}, "b": {"type": "choice", "instructions": "B", "criteria": ["x", "y"]}}})).unwrap();
        // "<choice question: A|# x||" is 25 tokens, B's 28
        let one = p.pack("", &qs, 53).unwrap();
        assert_eq!(one.sequences.len(), 1);
        let s = &one.sequences[0];
        assert_eq!((s.first, s.state_len, s.ends.as_slice(), s.group[24], s.group[25]), (0, 0, &[24usize, 52][..], 1, 2));
        assert_eq!(one.options, [vec![20], vec![45, 48]]);
        let two = p.pack("", &qs, 52).unwrap();
        assert_eq!(two.sequences.iter().map(|s| (s.first, s.ids.len(), s.group[0])).collect::<Vec<_>>(), [(0, 25, 1), (1, 28, 1)]);
        assert_eq!(two.options, [vec![20], vec![20, 23]]);
        assert!(matches!(p.pack("", &qs, 27), Err(Refusal::TooLong { tokens: 28, limit: 27 })));
    }
}
