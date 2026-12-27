//! A decider request as tokens, token for token the release's (`decider-ai`
//! 1.10.0: `decider/serve.py` `S1Req`, `prepare`, `check_size`;
//! `decider/systemone.py` `render_state`, `render_question`, `plan_rows`;
//! `decider/prompt_fast.py` `build_rows`; `decider/prompt.py` `label_table`).
//!
//! Plain text, no chat template and no delimiter tokens:
//!
//! ```text
//! Context:
//! <state>
//!
//! Question: <instructions>
//! Options:
//! (A) <option>
//! (B) <option>
//! Answer: (
//! ```
//!
//! and the answer is read at the final ` (` from the logits of the option
//! labels. Up to ten options the question is tokenized as one string, with
//! the letters A to J; from eleven on it is put together from tokens, one
//! label token an option (A to Z, then the two-letter strings that are one
//! token).
//!
//! Every question is read in a row of its own, context + question. A score
//! is by default judged level by level: each level is a yes/no row
//! ("Proposed answer: ... Does the proposed answer fit?") that shows neither
//! the level's number nor the other levels, and the P(yes) of its rows,
//! normalised, are its distribution. Here a request is one branched
//! sequence: the context once, then every row (`Sequence::group` is the row).

use crate::contract::{Question, Refusal};
use crate::family::qwen35::tokenizer::Encode;
use crate::family::Sequence;
use crate::pyjson::dumps;
use crate::pyrepr::py_str;
use anyhow::{anyhow, bail, Result};
use serde_json::{Map, Value};

/// Options up to this many are tokenized as one string.
const NARROW: usize = 10;
pub const MAX_OPTIONS: usize = 255;
const MAX_LEVELS: usize = 10;
/// Lists from this length on have each element's position written into it.
const ANNOTATE_MIN: usize = 8;
const NOUL_WITHOUT_INSTRUCTIONS: &str = "Which answer fits the context?";

/// The release server's limits (`decider/serve.py`, its defaults).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Context tokens; a longer context is cut there, not refused.
    pub state: usize,
    /// Rows of a request: questions, a score judged level by level counting once a level.
    pub rows: usize,
    /// Context + one row.
    pub row: usize,
    /// Sum over rows of context + row.
    pub expanded: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { state: 32768, rows: 1024, row: 32768 + 4096, expanded: 1 << 20 }
    }
}

/// Python's `str.isspace`, which is also `\s` in `re`: Unicode whitespace and the four information separators.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The zero of every run of ten decimal digits (Unicode 15 category Nd), which is what `\d` in `re` and `float()` read.
#[rustfmt::skip]
const ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6, 0xe50, 0xed0, 0xf20,
    0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900,
    0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
    0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0, 0x16b50, 0x1d7ce,
    0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
];

fn digit(c: char) -> Option<u32> {
    let c = c as u32;
    let zero = ZEROS[ZEROS.partition_point(|z| *z <= c).checked_sub(1)?];
    (c - zero < 10).then_some(c - zero)
}

/// Python's `float(text)`.
fn py_float(text: &str) -> Option<f64> {
    let s: String = text.trim_matches(is_space).chars().map(|c| digit(c).and_then(|d| char::from_digit(d, 10)).unwrap_or(c)).collect();
    // an underscore may stand between two digits
    let b = s.as_bytes();
    let digit_at = |i: Option<usize>| i.and_then(|i| b.get(i)).is_some_and(u8::is_ascii_digit);
    if (0..b.len()).any(|i| b[i] == b'_' && !(digit_at(i.checked_sub(1)) && digit_at(Some(i + 1)))) {
        return None;
    }
    s.replace('_', "").parse().ok()
}

/// `systemone.strip_level_number`: `re.sub(r"^\s*-?\d+\s*:\s*", "", text)`.
fn strip_level_number(text: &str) -> &str {
    let s = text.trim_start_matches(is_space);
    let s = s.strip_prefix('-').unwrap_or(s);
    let rest = s.trim_start_matches(|c| digit(c).is_some());
    if rest.len() == s.len() {
        return text;
    }
    match rest.trim_start_matches(is_space).strip_prefix(':') {
        Some(level) => level.trim_start_matches(is_space),
        None => text,
    }
}

/// Python's `bool(value)`.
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

/// A `bool` field as pydantic reads it.
fn lax_bool(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// `systemone._txt`: a string as it is, any other JSON value as `json.dumps` writes it.
fn txt(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => dumps(other),
    }
}

/// `None` and `""`, which a description may be to say nothing.
fn blank(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        _ => false,
    }
}

/// `name`, or `name: description`.
fn option_text(name: &str, description: Option<&Value>) -> String {
    match description {
        Some(d) if !blank(description) => format!("{name}: {}", txt(d)),
        _ => name.to_string(),
    }
}

/// `systemone.annotate_indices`: each element of a long list carries its position.
fn annotate(v: &Value) -> Value {
    match v {
        Value::Array(a) if a.len() >= ANNOTATE_MIN => a
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let mut o = Map::new();
                o.insert("_index".into(), i.into());
                match annotate(x) {
                    Value::Object(m) => o.extend(m),
                    other => {
                        o.insert("value".into(), other);
                    }
                }
                Value::Object(o)
            })
            .collect(),
        Value::Array(a) => a.iter().map(annotate).collect(),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), annotate(x))).collect()),
        other => other.clone(),
    }
}

/// `systemone.render_state`
pub fn render_state(state: &Value) -> String {
    match state {
        Value::String(s) => s.clone(),
        other => dumps(&annotate(other)),
    }
}

/// One row to score: a question's text and its options.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub text: String,
    pub options: Vec<String>,
}

/// One question and the rows it is read from.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub name: String,
    /// What the answer is shaped from (`readout::answer`).
    pub question: Question,
    /// One row holding every option (for a noul "no" then "yes"), or for a
    /// score judged level by level one no/yes row a level.
    pub rows: Vec<Row>,
}

impl Asked {
    /// A score read from one yes/no row a level.
    pub fn by_level(&self) -> bool {
        self.rows.len() > 1
    }
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

/// `systemone.render_question` and `plan_rows` for one question.
fn ask(name: &str, spec: &Value, isolated_levels: bool) -> Result<Asked, String> {
    let Some(o) = spec.as_object() else {
        return Err(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#.into());
    };
    let kind = match o.get("type") {
        None => "choice",
        Some(t) => t.as_str().unwrap_or(""),
    };
    let criteria = o.get("criteria").or_else(|| o.get("options")).filter(|c| !c.is_null());
    let raw = o.get("instructions").or_else(|| o.get("question"));
    let noul = matches!(kind, "noul" | "bool");
    let text = match raw {
        r if noul && blank(r) => {
            let described = criteria.and_then(Value::as_object).is_some_and(|m| !blank(m.get("true")) || !blank(m.get("false")));
            if !described && criteria.is_none_or(Value::is_object) {
                return Err("a noul without \"instructions\" must describe \"true\" or \"false\" in its \"criteria\"".into());
            }
            NOUL_WITHOUT_INSTRUCTIONS.to_string()
        }
        None => String::new(),
        Some(v) => txt(v),
    };
    if text.is_empty() {
        return Err("\"instructions\" is required".into());
    }
    let one = |options: Vec<String>| vec![Row { text: text.clone(), options }];
    let (question, rows) = match kind {
        "noul" | "bool" => {
            let c = match criteria {
                None => None,
                Some(Value::Object(m)) => Some(m),
                Some(_) => return Err(r#"a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"}"#.into()),
            };
            let options = vec![option_text("no", c.and_then(|m| m.get("false"))), option_text("yes", c.and_then(|m| m.get("true")))];
            (Question::Noul { instructions: text.clone(), criteria: c.cloned() }, one(options))
        }
        "choice" => {
            let mut named: Map<String, Value> = Map::new();
            match criteria {
                Some(Value::Object(m)) => named = m.clone(),
                // a plain list of names
                Some(Value::Array(a)) => {
                    for x in a {
                        let name = match x {
                            Value::Array(_) | Value::Object(_) => return Err("an option in a list of options is a name, not a list or an object".into()),
                            scalar => py_str(scalar),
                        };
                        named.insert(name, Value::Null);
                    }
                }
                _ => {}
            }
            if !(2..=MAX_OPTIONS).contains(&named.len()) {
                return Err(format!("a choice's \"criteria\" names 2 to {MAX_OPTIONS} options: {{\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}}"));
            }
            let options = named.iter().map(|(k, v)| option_text(k, Some(v))).collect();
            (Question::Choice { instructions: text.clone(), criteria: named.keys().map(|k| (k.clone(), None)).collect() }, one(options))
        }
        "score" => {
            let levels: Vec<&Value> = match criteria {
                Some(Value::Array(a)) => a.iter().collect(),
                // {"0": "...", "1": "..."}, in the order of the numbers
                Some(Value::Object(m)) => {
                    let mut keyed = Vec::with_capacity(m.len());
                    for (k, v) in m {
                        match py_float(k).filter(|f| !f.is_nan()) {
                            Some(f) => keyed.push((f, v)),
                            None => return Err(format!("a score's \"criteria\", when a map, has numbers for keys, not \"{k}\"")),
                        }
                    }
                    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("no NaN"));
                    keyed.into_iter().map(|(_, v)| v).collect()
                }
                _ => Vec::new(),
            };
            if !(2..=MAX_LEVELS).contains(&levels.len()) {
                return Err(format!("a score's \"criteria\" lists 2 to {MAX_LEVELS} levels, lowest first: [\"Can wait\", \"Today\", \"Now\"]"));
            }
            let legend: Vec<String> = levels.into_iter().map(txt).collect();
            let rows = if isolated_levels && o.get("isolated").is_none_or(truthy) {
                let judge = |l: &String| format!("{text}\nProposed answer: {}\nDoes the proposed answer fit?", strip_level_number(l));
                legend.iter().map(|l| Row { text: judge(l), options: vec!["no".into(), "yes".into()] }).collect()
            } else {
                one(legend.iter().enumerate().map(|(i, l)| format!("{i}: {l}")).collect())
            };
            (Question::Score { instructions: text.clone(), criteria: legend }, rows)
        }
        _ => return Err(format!("\"type\" must be one of: {}", crate::contract::SERVED_TYPES)),
    };
    Ok(Asked { name: name.to_string(), question, rows })
}

/// `images.place_images`: the assets (`{name: {"type": "image", "format": "png", "data_base64": ...}}`) a rendered
/// state names. Each place where a name stands reads "the image", or "image 1", "image 2" and so on when there are
/// several places, and takes a picture of its own; the longest name wins where names overlap.
fn place_assets(state: &str, assets: &Map<String, Value>, questions: &Map<String, Value>) -> Result<(String, Vec<Value>), Refusal> {
    for (name, a) in assets {
        let format = a.get("format").and_then(Value::as_str).unwrap_or("").to_lowercase();
        if name.is_empty() || !a.is_object() || a.get("type").is_some_and(|t| t != "image") || !["png", "jpg", "jpeg"].contains(&format.as_str()) {
            return invalid(format!("assets.{name}: an asset is {{\"type\": \"image\", \"format\": \"png\" or \"jpg\", \"data_base64\": ...}} under a name"));
        }
    }
    let mut hits: Vec<(usize, &str)> = Vec::new();
    let mut at = 0;
    while let Some(c) = state[at..].chars().next() {
        match assets.keys().filter(|n| state[at..].starts_with(n.as_str())).max_by_key(|n| n.chars().count()) {
            Some(n) => {
                hits.push((at, n));
                at += n.len();
            }
            None => at += c.len_utf8(),
        }
    }
    if let Some(n) = assets.keys().find(|n| !hits.iter().any(|h| h.1 == n.as_str())) {
        let asked = dumps(&Value::Object(questions.clone())).contains(n.as_str());
        return invalid(format!("assets.{n}: {}", if asked { "a picture can be named in the state only" } else { "the state does not name it" }));
    }
    let (mut text, mut last) = (String::new(), 0);
    for (k, (pos, name)) in hits.iter().enumerate() {
        text.push_str(&state[last..*pos]);
        text.push_str(&if hits.len() == 1 { "the image".to_string() } else { format!("image {}", k + 1) });
        last = pos + name.len();
    }
    text.push_str(&state[last..]);
    Ok((text, hits.iter().map(|(_, n)| assets[*n].clone()).collect()))
}

/// A request body as the rendered state, the pictures of its `assets` and its questions, refusing what the release's server refuses.
pub fn parse(body: &Value, isolated_levels: bool) -> Result<(String, Vec<Value>, Vec<Asked>), Refusal> {
    let Some(obj) = body.as_object() else {
        return invalid("the request body must be a JSON object with \"state\" and \"questions\"");
    };
    for key in ["model", "layout"] {
        if obj.get(key).is_some_and(|v| !v.is_null() && !v.is_string()) {
            return invalid(format!("\"{key}\", when given, is text"));
        }
    }
    if obj.get("assets").is_some_and(|v| !v.is_null() && !v.is_object()) {
        return invalid("\"assets\", when given, is an object");
    }
    // the release would ignore them; nothing sent as a picture is dropped silently here
    if let Some(key) = ["image", "video", "videos", "audio"].into_iter().find(|k| obj.get(*k).is_some_and(truthy)) {
        return invalid(format!("\"{key}\" is not taken by this model: it reads a state and the pictures in \"assets\", \"images\" or \"media\""));
    }
    match obj.get("independent").map(lax_bool) {
        None | Some(Some(true)) => {}
        Some(Some(false)) => return invalid("\"independent\": false is not served by gds: every question is read on its own"),
        Some(None) => return invalid("\"independent\", when given, is true"),
    }
    let Some(state) = obj.get("state") else {
        return invalid("\"state\" is required (it may be text, an object, a list, or null)");
    };
    let Some(questions) = obj.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        return invalid("\"questions\" must be an object of at least one question");
    };
    let asked = questions
        .iter()
        .map(|(name, q)| ask(name, q, isolated_levels).map_err(|msg| Refusal::Invalid(format!("questions.{name}: {msg}"))))
        .collect::<Result<Vec<_>, _>>()?;
    let state = render_state(state);
    match obj.get("assets").and_then(Value::as_object).filter(|a| !a.is_empty()) {
        Some(_) if crate::media::present(obj) => invalid("give pictures as \"assets\" or as \"images\" / \"media\", not both"),
        Some(assets) => place_assets(&state, assets, questions).map(|(state, pictures)| (state, pictures, asked)),
        None => Ok((state, Vec::new(), asked)),
    }
}

pub struct Prompt<T: Encode> {
    pub tok: T,
    pub limits: Limits,
    /// The label tokens, `MAX_OPTIONS` of them.
    pub labels: Vec<u32>,
    /// `"\n("`, in front of a label from eleven options on.
    open: Vec<u32>,
}

impl<T: Encode> Prompt<T> {
    pub fn new(tok: T, limits: Limits) -> Result<Self> {
        let letters: Vec<String> = ('A'..='Z').map(String::from).collect();
        let pairs = letters.iter().flat_map(|a| letters.iter().map(move |b| format!("{a}{b}")));
        let mut labels = Vec::with_capacity(MAX_OPTIONS);
        for (i, name) in letters.iter().cloned().chain(pairs).enumerate() {
            match tok.encode(&name)?.as_slice() {
                [id] => labels.push(*id),
                _ if i < letters.len() => bail!("the tokenizer has no single token for the label `{name}`"),
                _ => {}
            }
            if labels.len() == MAX_OPTIONS {
                break;
            }
        }
        if labels.len() < MAX_OPTIONS {
            return Err(anyhow!("the tokenizer has {} label tokens; {MAX_OPTIONS} are needed", labels.len()));
        }
        let open = tok.encode("\n(")?;
        Ok(Prompt { tok, limits, labels, open })
    }

    /// `prompt_fast.question_piece` for a row holding one question.
    fn row(&self, row: &Row) -> Result<Vec<u32>> {
        let head = format!("\n\nQuestion: {}\nOptions:", row.text);
        let tail = "\nAnswer: (";
        if row.options.len() <= NARROW {
            let options: String = row.options.iter().zip('A'..).map(|(o, letter)| format!("\n({letter}) {o}")).collect();
            return self.tok.encode(&format!("{head}{options}{tail}"));
        }
        let mut ids = self.tok.encode(&head)?;
        for (o, label) in row.options.iter().zip(&self.labels) {
            ids.extend(&self.open);
            ids.push(*label);
            ids.extend(self.tok.encode(&format!(") {o}"))?);
        }
        ids.extend(self.tok.encode(tail)?);
        Ok(ids)
    }

    /// The request as one branched sequence, within the release server's limits.
    /// `slots` holds each question's rows' answer positions. `shown`: the pictures' tokens, in front of everything and
    /// not part of what the state is cut to.
    pub fn pack(&self, shown: &[u32], state: &str, asked: &[Asked]) -> Result<Sequence, Refusal> {
        let rows: usize = asked.iter().map(|a| a.rows.len()).sum();
        if rows > self.limits.rows {
            return invalid(format!("the questions make {rows} rows to score (a score makes one a level); the limit is {}", self.limits.rows));
        }
        let mut ids = self.tok.encode(&format!("Context:\n{state}")).map_err(Refusal::Failed)?;
        ids.truncate(self.limits.state);
        let state_len = ids.len(); // without the pictures until the end
        let mut group = vec![-1i32; state_len];
        let (mut slots, mut longest, mut k) = (Vec::with_capacity(asked.len()), 0, 0);
        for a in asked {
            let mut at = Vec::with_capacity(a.rows.len());
            for r in &a.rows {
                let row = self.row(r).map_err(Refusal::Failed)?;
                longest = longest.max(shown.len() + state_len + row.len());
                ids.extend(row);
                k += 1;
                group.resize(ids.len(), k);
                at.push(ids.len() - 1);
            }
            slots.push(at);
        }
        if longest > self.limits.row {
            return Err(Refusal::TooLong { tokens: longest, limit: self.limits.row });
        }
        let expanded = (shown.len() + state_len) * rows + (ids.len() - state_len);
        if expanded > self.limits.expanded {
            return Err(Refusal::TooLong { tokens: expanded, limit: self.limits.expanded });
        }
        let ends = slots.iter().map(|s| *s.last().expect("a question has a row")).collect();
        let mut seq = Sequence { first: 0, ids, state_len, group, ends, slots };
        if !shown.is_empty() {
            seq.ids.splice(..0, shown.iter().copied());
            seq.group.splice(..0, vec![-1; shown.len()]);
            seq.state_len += shown.len();
            seq.ends.iter_mut().chain(seq.slots.iter_mut().flatten()).for_each(|at| *at += shown.len());
        }
        Ok(seq)
    }

    /// Per option of a question, the tokens read for it: its label, or for a
    /// score judged level by level the labels of "no" and "yes" in the level's row.
    pub fn readout(&self, a: &Asked) -> Vec<Vec<u32>> {
        match a.rows.as_slice() {
            [row] => self.labels[..row.options.len()].iter().map(|t| vec![*t]).collect(),
            rows => vec![self.labels[..2].to_vec(); rows.len()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token a character, except that short upper-case strings are one.
    struct Chars;
    impl Encode for Chars {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            if text.len() == 2 && text.bytes().all(|b| b.is_ascii_uppercase()) {
                let b = text.as_bytes();
                return Ok(vec![100_000 + b[0] as u32 * 100 + b[1] as u32]);
            }
            Ok(text.chars().map(|c| c as u32).collect())
        }
        fn token_id(&self, _: &str) -> Option<u32> {
            None
        }
    }

    fn one(q: Value) -> Result<Asked, Refusal> {
        parse(&json!({"state": "s", "questions": {"q": q}}), true).map(|(_, _, mut a)| a.remove(0))
    }

    #[test]
    fn pictures_stand_where_the_state_names_them_and_in_front_of_the_prompt() {
        let asset = |d: &str| json!({"type": "image", "format": "png", "data_base64": d});
        let body = |state: Value, assets: Value| parse(&json!({"state": state, "assets": assets, "questions": {"q": {"type": "noul", "instructions": "is cat there?"}}}), true);
        let (state, pictures, _) = body(json!({"photo": "img1"}), json!({"img1": asset("a")})).unwrap();
        assert_eq!((state.as_str(), pictures.len()), (r#"{"photo": "the image"}"#, 1));
        // the longest name wins; a name used twice is shown twice
        let (state, pictures, _) = body(json!("é img10, img1 img10"), json!({"img1": asset("a"), "img10": asset("b")})).unwrap();
        assert_eq!(state, "é image 1, image 2 image 3");
        assert_eq!(pictures.iter().map(|p| p["data_base64"].as_str().unwrap()).collect::<Vec<_>>(), ["b", "a", "b"]);
        for (state, assets) in [("x", json!({"cat": asset("a")})), ("cat", json!({"cat": {"type": "image", "data_base64": "a"}})), ("cat", json!({"cat": {"type": "video", "format": "png"}})), ("cat", json!({"": asset("a")}))] {
            assert!(body(json!(state), assets).is_err(), "{state}");
        }
        let p = Prompt::new(Chars, Limits::default()).unwrap();
        let (state, _, asked) = body(json!("s"), Value::Null).unwrap();
        let (plain, with) = (p.pack(&[], &state, &asked).unwrap(), p.pack(&[7, 7, 7], &state, &asked).unwrap());
        assert_eq!((with.state_len, with.ends[0], with.slots[0][0]), (plain.state_len + 3, plain.ends[0] + 3, plain.ends[0] + 3));
        assert_eq!((&with.ids[..3], &with.ids[3..], with.group.len()), (&[7, 7, 7][..], &plain.ids[..], with.ids.len()));
    }

    #[test]
    fn numbers_and_levels_as_python_reads_them() {
        for (text, want) in [("1_0", Some(10.0)), (" +1.5\n", Some(1.5)), ("\u{665}", Some(5.0)), ("1__0", None), ("_1", None), ("a", None), ("", None), ("1e1", Some(10.0)), ("-inf", Some(f64::NEG_INFINITY))] {
            assert_eq!(py_float(text), want, "{text:?}");
        }
        for (text, want) in [("2: mid", "mid"), (" -2 :\u{a0}x", "x"), ("4", "4"), ("5 6: no", "5 6: no"), (": x", ": x"), ("\u{663}: three", "three"), ("\u{b2}: x", "\u{b2}: x"), ("8:\n9: twice", "9: twice"), ("- 1: x", "- 1: x")] {
            assert_eq!(strip_level_number(text), want, "{text:?}");
        }
    }

    #[test]
    fn states_are_written_as_json_with_long_lists_indexed() {
        assert_eq!(render_state(&json!("as {it} is")), "as {it} is");
        assert_eq!(render_state(&Value::Null), "null");
        assert_eq!(render_state(&json!({"a": [1, 2], "b": "é"})), r#"{"a": [1, 2], "b": "é"}"#);
        let long = render_state(&json!([0, {"_index": "mine", "k": 1}, 2, 3, 4, 5, 6, [7]]));
        assert!(long.starts_with(r#"[{"_index": 0, "value": 0}, {"_index": "mine", "k": 1}, {"_index": 2, "value": 2}"#), "{long}");
        assert!(long.ends_with(r#"{"_index": 7, "value": [7]}]"#), "{long}");
    }

    #[test]
    fn questions_as_the_release_renders_them() {
        let a = one(json!({"type": "noul", "instructions": "Is it?", "criteria": {"true": "it is", "false": 0}})).unwrap();
        assert_eq!(a.rows, [Row { text: "Is it?".into(), options: vec!["no: 0".into(), "yes: it is".into()] }]);
        let a = one(json!({"type": "bool", "criteria": {"true": "it rains"}})).unwrap();
        assert_eq!(a.rows[0].text, NOUL_WITHOUT_INSTRUCTIONS);
        let a = one(json!({"question": "Which?", "options": ["a", 1, true, "a"]})).unwrap();
        assert_eq!(a.rows[0].options, ["a", "1", "True"]);
        assert_eq!(one(json!({"instructions": null, "criteria": ["a", "b"]})).unwrap().rows[0].text, "null");

        let s = json!({"type": "score", "instructions": "How?", "criteria": {"1": "1: high", "0": "low"}});
        let a = one(s.clone()).unwrap();
        assert!(a.by_level());
        assert_eq!(a.rows[1], Row { text: "How?\nProposed answer: high\nDoes the proposed answer fit?".into(), options: vec!["no".into(), "yes".into()] });
        assert_eq!(a.question, Question::Score { instructions: "How?".into(), criteria: vec!["low".into(), "1: high".into()] });
        // the levels in one row: when the question says so, or the model was not trained on single levels
        let mut listed = s.clone();
        listed["isolated"] = json!(0);
        for a in [one(listed).unwrap(), parse(&json!({"state": 1, "questions": {"q": s}}), false).unwrap().2.remove(0)] {
            assert_eq!(a.rows, [Row { text: "How?".into(), options: vec!["0: low".into(), "1: 1: high".into()] }]);
        }
    }

    #[test]
    fn refuses_what_it_does_not_serve() {
        let q = json!({"q": {"type": "noul", "instructions": "x"}});
        let refused = |body: Value| matches!(parse(&body, true), Err(Refusal::Invalid(_)));
        assert!(!refused(json!({"state": null, "questions": q, "independent": "yes", "assets": {}, "image": null, "more": 1})));
        for (k, v) in [("independent", json!(false)), ("independent", json!(null)), ("assets", json!({"a": {}})), ("image", json!("data:")), ("videos", json!([1])), ("model", json!(1))] {
            assert!(refused(json!({"state": "s", "questions": q, k: v})), "{k}: {v}");
        }
        for bad in [json!({"type": "choice", "instructions": "x", "criteria": ["a"]}), json!({"type": "choice", "instructions": "x", "criteria": ["a", ["b"]]}), json!({"type": "text", "instructions": "x"}), json!("x")] {
            assert!(refused(json!({"state": "s", "questions": {"q": bad}})), "{bad}");
        }
    }

    #[test]
    fn packs_the_context_once_and_a_branch_a_row() {
        let p = Prompt::new(Chars, Limits::default()).unwrap();
        assert_eq!((p.labels.len(), p.labels[0], p.labels[26]), (255, 65, 100_000 + 6565));
        let many: Vec<String> = (0..11).map(|i| format!("o{i}")).collect();
        let body = json!({"state": "ab", "questions": {
            "s": {"type": "score", "instructions": "h", "criteria": ["l", "m", "n"]}, "c": {"type": "choice", "instructions": "w", "criteria": many}}});
        let (state, _, asked) = parse(&body, true).unwrap();
        let s = p.pack(&[], &state, &asked).unwrap();
        let text = |a: usize, b: usize| s.ids[a..b].iter().map(|c| char::from_u32(*c).unwrap()).collect::<String>();
        assert_eq!(text(0, s.state_len), "Context:\nab");
        assert_eq!(s.slots.iter().map(Vec::len).collect::<Vec<_>>(), [3, 1]);
        assert_eq!(s.ends, [s.slots[0][2], s.slots[1][0]]);
        assert_eq!(*s.group.last().unwrap(), 4);
        assert_eq!(text(s.state_len, s.slots[0][0] + 1), "\n\nQuestion: h\nProposed answer: l\nDoes the proposed answer fit?\nOptions:\n(A) no\n(B) yes\nAnswer: (");
        assert!(text(s.slots[0][2] + 1, s.ids.len()).starts_with("\n\nQuestion: w\nOptions:\n(A) o0\n(B) o1"));
        assert_eq!(p.readout(&asked[0]), vec![vec![65, 66]; 3]);
        assert_eq!(p.readout(&asked[1]).len(), 11);
    }

    #[test]
    fn limits_are_the_release_servers() {
        let ask = |l: Limits, state: &str, n: usize| {
            let p = Prompt::new(Chars, l).unwrap();
            let qs: Map<String, Value> = (0..n).map(|i| (format!("q{i}"), json!({"type": "noul", "instructions": "x"}))).collect();
            let (s, _, a) = parse(&json!({"state": state, "questions": qs}), true).unwrap();
            p.pack(&[], &s, &a)
        };
        let row = "\n\nQuestion: x\nOptions:\n(A) no\n(B) yes\nAnswer: (".len();
        let l = Limits { state: 12, rows: 3, row: 12 + row, expanded: 2 * (12 + row) };
        assert_eq!(ask(l, "abcdefgh", 1).unwrap().state_len, 12, "a long context is cut");
        assert_eq!(ask(l, "abc", 2).unwrap().ids.len(), 12 + 2 * row);
        assert!(matches!(ask(l, "abc", 3), Err(Refusal::TooLong { .. })), "the total over the rows");
        assert!(matches!(ask(l, "abc", 4), Err(Refusal::Invalid(_))), "the rows");
        assert!(matches!(ask(Limits { row: 11 + row, ..l }, "abc", 1), Err(Refusal::TooLong { tokens, .. }) if tokens == 12 + row));
    }
}
