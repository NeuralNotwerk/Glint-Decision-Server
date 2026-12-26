//! The prompt, the packed question set and the answer tokens, token for token
//! as the model's release builds them (`prompt.py`, `attention.pack_set`,
//! `runner.SlotReader._sequences`).
//!
//! Served question types: `noul`, `choice` (single), `score`. The typed
//! answers (text / number / date / box / boxes, multiple choice) and media are
//! refused.

use crate::pyjson;
use aho_corasick::{AhoCorasick, MatchKind};
use crate::contract::Question;
use crate::family::Sequence;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
/// A zero-width space after a special token's first character: it reads the
/// same and is no longer the token.
pub const BREAK: char = '\u{200b}';
const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

/// Text to token ids, with no special tokens added.
pub trait Encode: Send + Sync {
    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>>;
}

pub struct Prompt<E: Encode> {
    pub enc: E,
    specials: Option<AhoCorasick>,
    pub bos: String,
    pub lead: String,
    pub codes_scheme: u32,
    pub set_size: usize,
    #[allow(clippy::type_complexity)]
    alias_cache: Mutex<HashMap<Vec<String>, Vec<(String, u32)>>>,
    ids_cache: Mutex<HashMap<String, Option<u32>>>,
}

/// Option codes: the labels when they already are single letters, else A..Z,
/// else the scheme's codes: 00.. (1) or A..Z, AA, AB.. (2).
pub fn option_codes(labels: &[&str], scheme: u32) -> Vec<String> {
    let labs: Vec<&str> = labels.iter().map(|l| l.trim()).collect();
    let letter = |s: &str| {
        let mut c = s.chars();
        matches!((c.next(), c.next()), (Some(ch), None) if ch.is_alphabetic())
    };
    if !labs.is_empty() && labs.iter().all(|l| letter(l)) {
        return labs.iter().map(|s| s.to_string()).collect();
    }
    let letters: Vec<String> = ('A'..='Z').map(String::from).collect();
    if labs.len() <= 26 {
        return letters[..labs.len()].to_vec();
    }
    if scheme == 2 {
        let mut all = letters.clone();
        for a in 'A'..='Z' {
            for b in 'A'..='Z' {
                all.push(format!("{a}{b}"));
            }
        }
        all.truncate(labs.len());
        return all;
    }
    (0..labs.len()).map(|i| format!("{i:02}")).collect()
}

fn fallback_pool() -> Vec<String> {
    let mut pool: Vec<String> = ('A'..='Z').map(String::from).collect();
    pool.extend((0..100).map(|i| format!("{i:02}")));
    pool.extend(('a'..='z').map(String::from));
    pool.extend((0..200).map(|i| format!("#{i}")));
    for a in 'A'..='Z' {
        for b in 'A'..='Z' {
            pool.push(format!("{a}{b}"));
        }
    }
    pool
}

fn option_line(code: &str, label: &str, desc: Option<&str>) -> String {
    // option style "desc": the description, else the name with its underscores as spaces
    let text = match desc {
        Some(d) if !d.is_empty() => d.to_string(),
        _ => label.replace('_', " "),
    };
    format!("{code} {text}")
}

impl<E: Encode> Prompt<E> {
    /// `special_tokens`: every special token's text; the caller's text never
    /// encodes to one (`plain`).
    pub fn new(enc: E, special_tokens: &[String], bos: &str, lead: &str, codes_scheme: u32, set_size: usize) -> anyhow::Result<Self> {
        let names: Vec<&String> = special_tokens.iter().filter(|n| n.chars().count() > 1 && !n.contains(BREAK)).collect();
        let specials = if names.is_empty() {
            None
        } else {
            Some(AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(names)?)
        };
        Ok(Prompt {
            enc,
            specials,
            bos: bos.to_string(),
            lead: lead.to_string(),
            codes_scheme,
            set_size: set_size.max(1),
            alias_cache: Mutex::new(HashMap::new()),
            ids_cache: Mutex::new(HashMap::new()),
        })
    }

    /// `text` as the caller's text: every special token in it broken by a
    /// zero-width space after its first character, again until none is left.
    pub fn plain(&self, text: &str) -> String {
        let Some(ac) = &self.specials else { return text.to_string() };
        let mut text = text.to_string();
        loop {
            let mut out = String::with_capacity(text.len() + 8);
            let mut last = 0;
            let mut n = 0;
            for m in ac.find_iter(&text) {
                let first = text[m.start()..].chars().next().map_or(0, char::len_utf8);
                out.push_str(&text[last..m.start() + first]);
                out.push(BREAK);
                out.push_str(&text[m.start() + first..m.end()]);
                last = m.end();
                n += 1;
            }
            if n == 0 {
                return text;
            }
            out.push_str(&text[last..]);
            text = out;
        }
    }

    /// The token of `text` when it is exactly one.
    fn single(&self, text: &str) -> anyhow::Result<Option<u32>> {
        if let Some(hit) = self.ids_cache.lock().unwrap().get(text) {
            return Ok(*hit);
        }
        let ids = self.enc.encode(text)?;
        let one = if ids.len() == 1 { Some(ids[0]) } else { None };
        self.ids_cache.lock().unwrap().insert(text.to_string(), one);
        Ok(one)
    }

    /// The distinct single tokens among `texts`, in order.
    fn single_ids(&self, texts: &[&str]) -> anyhow::Result<Vec<u32>> {
        let mut out = Vec::new();
        for t in texts {
            if let Some(id) = self.single(t)? {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Every label's distinct single-token code: (code, token).
    pub fn aliases(&self, labels: &[&str]) -> anyhow::Result<Vec<(String, u32)>> {
        let codes = option_codes(labels, self.codes_scheme);
        if let Some(hit) = self.alias_cache.lock().unwrap().get(&codes) {
            return Ok(hit.clone());
        }
        let mut used: Vec<u32> = Vec::new();
        let mut out: Vec<(String, u32)> = Vec::new();
        let pool = fallback_pool();
        for code in &codes {
            let take = |raw: &str, used: &mut Vec<u32>, out: &mut Vec<(String, u32)>| -> anyhow::Result<bool> {
                match self.single(raw)? {
                    Some(id) if !used.contains(&id) => {
                        used.push(id);
                        out.push((raw.to_string(), id));
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            };
            if take(code, &mut used, &mut out)? {
                continue;
            }
            let mut found = false;
            for raw in &pool {
                if take(raw, &mut used, &mut out)? {
                    found = true;
                    break;
                }
            }
            if !found {
                anyhow::bail!("no single-token alias left for {} options", codes.len());
            }
        }
        self.alias_cache.lock().unwrap().insert(codes, out.clone());
        Ok(out)
    }

    /// The question as the prompt writes it, before `plain`.
    pub fn question_block(&self, q: &Question) -> anyhow::Result<String> {
        Ok(match q {
            Question::Noul { instructions, criteria } => {
                let extra = match criteria {
                    Some(c) if !c.is_empty() => {
                        let side = |k: &str| c.get(k).map_or("None".to_string(), pyjson::py_str);
                        format!("\nYes: {}\nNo: {}", side("true"), side("false"))
                    }
                    _ => String::new(),
                };
                format!("{instructions}{extra}\n\nReply with yes or no only.")
            }
            Question::Choice { instructions, criteria } => {
                let labels: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                let lines: Vec<String> = self
                    .aliases(&labels)?
                    .iter()
                    .zip(criteria)
                    .map(|((code, _), (label, desc))| option_line(code, label, desc.as_deref()))
                    .collect();
                format!("{instructions}\n\nOptions:\n{}\n\nReply with the option code only.", lines.join("\n"))
            }
            Question::Score { instructions, criteria } => {
                let legend: Vec<String> = criteria.iter().enumerate().map(|(i, name)| format!("{i} {name}")).collect();
                format!("{instructions}\n\n{}\n\nReply with a single digit 0-{} only.", legend.join("\n"), criteria.len() - 1)
            }
        })
    }

    /// Token ids to score, one group per option; an option scores its best form.
    pub fn readout_groups(&self, q: &Question) -> anyhow::Result<Vec<Vec<u32>>> {
        match q {
            Question::Noul { .. } => {
                let (yes, no) = (self.single_ids(&YES_FORMS)?, self.single_ids(&NO_FORMS)?);
                if yes.is_empty() || no.is_empty() {
                    anyhow::bail!("tokenizer has no single-token yes/no");
                }
                Ok(vec![yes, no])
            }
            Question::Score { criteria, .. } => (0..criteria.len())
                .map(|i| {
                    let g = self.single_ids(&[&i.to_string()])?;
                    if g.is_empty() {
                        anyhow::bail!("score with {} levels needs single-token digits", criteria.len());
                    }
                    Ok(g)
                })
                .collect(),
            Question::Choice { criteria, .. } => {
                let labels: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                let mut groups = Vec::new();
                for (code, tid) in self.aliases(&labels)? {
                    let mut g = vec![tid];
                    if let Some(extra) = self.single(&format!(" {code}"))? {
                        if extra != tid {
                            g.push(extra);
                        }
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
        }
    }

    /// The state as the block before `QUESTION:` (style `json_only`): text as
    /// it is, anything else as `json.dumps(state, ensure_ascii=False, indent=2)`.
    pub fn state_block(state: &Value) -> String {
        match state {
            Value::String(s) => format!("{s}\n\n"),
            other => format!("{}\n\n", pyjson::dumps_indent2(other)),
        }
    }

    /// What opens each question after a state.
    fn header(state: &Value) -> &'static str {
        if state.is_null() {
            ""
        } else {
            "QUESTION:\n"
        }
    }

    /// Everything before the first question (no system turn): the media's
    /// markup at the head of the user turn (`media`, written by the family's
    /// processor, not caller text), then the state. With no state (null) the
    /// question follows the media directly.
    pub fn prefix_text(&self, state: &Value, media: &str) -> String {
        let body = if state.is_null() {
            String::new()
        } else {
            format!("{}\n{}", self.plain(&Self::state_block(state)), Self::header(state))
        };
        format!("{}{IM_START}user\n{media}{body}", self.bos)
    }

    /// A question and the assistant header, up to the answer slot.
    pub fn suffix_text(&self, q: &Question) -> anyhow::Result<String> {
        Ok(format!("{}{IM_END}\n{IM_START}assistant\n{}", self.plain(&self.question_block(q)?), self.lead))
    }

    /// A request's sequences: up to `set_size` questions packed after their
    /// state, `[state][q1]..[qN]`, each ending at its own answer slot. The
    /// first question is tokenized with the state, as its lone prompt is;
    /// each further one on its own, behind the question header.
    pub fn sequences(&self, state: &Value, media: &str, questions: &[Question]) -> anyhow::Result<Vec<Sequence>> {
        let prefix = self.prefix_text(state, media);
        let header = Self::header(state);
        let suffixes: Vec<String> = questions.iter().map(|q| self.suffix_text(q)).collect::<anyhow::Result<_>>()?;
        let mut out = Vec::new();
        for (chunk, first) in suffixes.chunks(self.set_size).zip((0..).step_by(self.set_size)) {
            let mut ids = self.enc.encode(&format!("{prefix}{}", chunk[0]))?;
            let state_len = ids.len().saturating_sub(self.enc.encode(&chunk[0])?.len());
            let mut group = vec![-1i32; state_len];
            group.resize(ids.len(), 1);
            let mut ends = vec![ids.len() - 1];
            for (k, suffix) in chunk[1..].iter().enumerate() {
                let own = self.enc.encode(&format!("{header}{suffix}"))?;
                group.extend(std::iter::repeat_n(k as i32 + 2, own.len()));
                ids.extend(own);
                ends.push(ids.len() - 1);
            }
            out.push(Sequence { first, ids, state_len, group, ends });
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::contract::{parse_question, parse_questions};
    use serde_json::json;

    /// A toy tokenizer: a few known multi-character tokens, else one token per character.
    pub struct Toy;
    const WORDS: [&str; 12] = ["<|im_start|>", "<|im_end|>", "<s>", "<think></think>", "yes", "Yes", "YES", "no", "No", "NO", "QUESTION:", " A"];
    impl Encode for Toy {
        fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
            let mut out = Vec::new();
            let mut rest = text;
            'outer: while !rest.is_empty() {
                for (i, w) in WORDS.iter().enumerate() {
                    if rest.starts_with(w) {
                        out.push(1_000_000 + i as u32);
                        rest = &rest[w.len()..];
                        continue 'outer;
                    }
                }
                let c = rest.chars().next().unwrap();
                out.push(c as u32);
                rest = &rest[c.len_utf8()..];
            }
            Ok(out)
        }
    }

    pub fn toy(set_size: usize) -> Prompt<Toy> {
        let specials = vec!["<|im_start|>".to_string(), "<|im_end|>".to_string(), "<s>".to_string(), "<image>".to_string()];
        Prompt::new(Toy, &specials, "<s>", "<think></think>", 2, set_size).unwrap()
    }

    fn noul(text: &str) -> Question {
        Question::Noul { instructions: text.into(), criteria: None }
    }

    #[test]
    fn option_codes_follow_the_release() {
        assert_eq!(option_codes(&["billing", "shipping"], 2), ["A", "B"]);
        assert_eq!(option_codes(&["x", "y", "z"], 2), ["x", "y", "z"], "single letters are their own codes");
        assert_eq!(option_codes(&[" Q ", "R"], 2), ["Q", "R"], "labels are stripped first");
        assert_eq!(option_codes(&["x", "yy"], 2), ["A", "B"]);
        let many: Vec<String> = (0..30).map(|i| format!("opt{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        let two = option_codes(&many, 2);
        assert_eq!((two[25].as_str(), two[26].as_str(), two[29].as_str()), ("Z", "AA", "AD"));
        let one = option_codes(&many, 1);
        assert_eq!((one[0].as_str(), one[29].as_str()), ("00", "29"));
    }

    #[test]
    fn question_blocks() {
        let p = toy(16);
        assert_eq!(p.question_block(&noul("Is it urgent?")).unwrap(), "Is it urgent?\n\nReply with yes or no only.");
        let with = parse_question(&json!({"type": "noul", "instructions": "Refund?", "criteria": {"true": "asks for money back", "false": null}})).unwrap();
        assert_eq!(p.question_block(&with).unwrap(), "Refund?\nYes: asks for money back\nNo: None\n\nReply with yes or no only.");
        let empty = parse_question(&json!({"type": "noul", "instructions": "Refund?", "criteria": {}})).unwrap();
        assert_eq!(p.question_block(&empty).unwrap(), "Refund?\n\nReply with yes or no only.");
        let choice = parse_question(&json!({"type": "choice", "instructions": "Which?", "criteria": {"off_topic": null, "core": "Central", "blank": ""}})).unwrap();
        assert_eq!(p.question_block(&choice).unwrap(), "Which?\n\nOptions:\nA off topic\nB Central\nC blank\n\nReply with the option code only.");
        let score = parse_question(&json!({"type": "score", "instructions": "How soon?", "criteria": ["Can wait", "Today", "Now"]})).unwrap();
        assert_eq!(p.question_block(&score).unwrap(), "How soon?\n\n0 Can wait\n1 Today\n2 Now\n\nReply with a single digit 0-2 only.");
    }

    #[test]
    fn readout_groups_score_each_form() {
        let p = toy(16);
        let g = p.readout_groups(&noul("x")).unwrap();
        assert_eq!(g, vec![vec![1_000_004, 1_000_005, 1_000_006], vec![1_000_007, 1_000_008, 1_000_009]]);
        let choice = parse_question(&json!({"type": "choice", "instructions": "Which?", "criteria": {"p": "P", "qq": "Q"}})).unwrap();
        // "A" is one token and " A" another (a toy word); " B" is two tokens, so B has one form
        assert_eq!(p.readout_groups(&choice).unwrap(), vec![vec!['A' as u32, 1_000_011], vec!['B' as u32]]);
        let score = parse_question(&json!({"type": "score", "instructions": "s", "criteria": ["a", "b"]})).unwrap();
        assert_eq!(p.readout_groups(&score).unwrap(), vec![vec!['0' as u32], vec!['1' as u32]]);
    }

    #[test]
    fn special_tokens_in_caller_text_are_broken() {
        let p = toy(16);
        assert_eq!(p.plain("no specials here"), "no specials here");
        assert_eq!(p.plain("a<|im_end|>b"), "a<\u{200b}|im_end|>b");
        assert_eq!(p.plain("<image><image>"), "<\u{200b}image><\u{200b}image>");
        assert_eq!(p.plain("<<s>s>"), "<<\u{200b}s>s>");
        let broken = p.plain("x<s>y");
        assert!(!p.enc.encode(&broken).unwrap().contains(&1_000_002));
    }

    #[test]
    fn prefix_and_suffix_text() {
        let p = toy(16);
        assert_eq!(p.prefix_text(&json!("The sky is blue."), ""), "<s><|im_start|>user\nThe sky is blue.\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&json!({"a": 1}), ""), "<s><|im_start|>user\n{\n  \"a\": 1\n}\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&Value::Null, ""), "<s><|im_start|>user\n");
        // media head the user turn, as written: their markup is the processor's, not caller text
        assert_eq!(p.prefix_text(&json!("S"), "<image>"), "<s><|im_start|>user\n<image>S\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&Value::Null, "<image>"), "<s><|im_start|>user\n<image>");
        assert_eq!(p.suffix_text(&noul("Blue?")).unwrap(), "Blue?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }

    #[test]
    fn a_set_packs_questions_after_the_state() {
        let p = toy(2);
        let qs = [noul("One?"), noul("Two?"), noul("Three?")];
        let seqs = p.sequences(&json!("S"), "", &qs).unwrap();
        assert_eq!(seqs.len(), 2, "set size 2 puts the third question in its own pass");
        let s = &seqs[0];
        let prefix = p.enc.encode(&p.prefix_text(&json!("S"), "")).unwrap();
        let q1 = p.enc.encode(&p.suffix_text(&qs[0]).unwrap()).unwrap();
        let q2 = p.enc.encode(&format!("QUESTION:\n{}", p.suffix_text(&qs[1]).unwrap())).unwrap();
        assert_eq!(s.state_len, prefix.len());
        assert_eq!(s.ids, [prefix.clone(), q1.clone(), q2.clone()].concat());
        assert_eq!(s.ends, vec![prefix.len() + q1.len() - 1, prefix.len() + q1.len() + q2.len() - 1]);
        assert!(s.group[..s.state_len].iter().all(|g| *g == -1));
        assert!(s.group[s.state_len..s.state_len + q1.len()].iter().all(|g| *g == 1));
        assert!(s.group[s.state_len + q1.len()..].iter().all(|g| *g == 2));
        assert_eq!((seqs[1].first, seqs[1].ends.len()), (2, 1));
        assert_eq!(seqs[1].group.iter().filter(|g| **g == 1).count(), seqs[1].ids.len() - seqs[1].state_len);
    }

    #[test]
    fn requests_are_refused_with_what_to_change() {
        let bad = |v: Value| parse_questions(Some(&v)).unwrap_err().0;
        assert_eq!(bad(json!({})), "\"questions\" must be a non-empty object");
        assert_eq!(parse_questions(None).unwrap_err().0, "\"questions\" must be a non-empty object");
        assert!(bad(json!({"a": {"type": "bogus", "instructions": "q"}})).starts_with("questions.a: \"type\" must be one of"));
        assert!(bad(json!({"a": {"type": "text", "instructions": "q"}})).contains("not served"));
        assert!(bad(json!({"a": {"type": "noul", "instructions": "  "}})).contains("instructions"));
        assert!(bad(json!({"a": {"type": "choice", "instructions": "q", "criteria": ["x"]}})).contains("names the options"));
        assert!(bad(json!({"a": {"type": "choice", "instructions": "q", "criteria": {"x": "X"}, "multiple": true}})).contains("multiple"));
        assert!(bad(json!({"a": {"type": "score", "instructions": "q", "criteria": ["only"]}})).contains("2 to 10"));
        assert!(bad(json!({"a": {"type": "noul", "instructions": "q", "criteria": ["x"]}})).contains("criteria"));
        assert!(bad(json!({"a": {"instructions": "c", "criteria": {"k": null}}})).contains("\"type\" must be one of"), "the release refuses a question without a type");
        let ok = parse_questions(Some(&json!({"z": {"type": "noul", "instructions": "q"}, "a": {"type": "choice", "instructions": "c", "criteria": {"k": null}}}))).unwrap();
        assert_eq!((ok[0].0.as_str(), ok[1].0.as_str()), ("z", "a"), "questions keep the request's order");
    }
}
