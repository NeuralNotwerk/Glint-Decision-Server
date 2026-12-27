//! An H2O-Lightning request as tokens, token for token the release's
//! (`h2o_lightning_shim.py`: `options_of`, `user_turn`, `chat_messages`,
//! `chat_text`, `truncate_state`, `reread_twice`, the request checks of
//! `decide_questions` and `request_mode`; `reserved_control_escape.py`).
//!
//! ```text
//! <|im_start|>system
//! {system}<|im_end|>
//! <|im_start|>user
//! {state}
//!
//! {instructions}
//!
//! A. {option}
//! B. {option}
//!
//! {ask}<|im_end|>
//! <|im_start|>assistant
//! <think>
//!
//! </think>
//!
//! ```
//!
//! and the answer is read at the last token, from the logits of the labels.
//! The text is tokenized in one piece. Caller text can never produce a
//! control token: the 33 control spellings are rewritten with `\u003c` and
//! `\u003e` before the template is put around it.
//!
//! The trunk reads two-way (a state token sees the question), so questions
//! cannot share a pass over the state: every question is a prompt of its own.

use super::settings::{Mode, Settings, HEADROOM, MODES};
use crate::contract::{Question, Refusal};
use crate::family::Sequence;
use crate::pyjson::{dumps, dumps_compact};
use crate::pyrepr::py_str;
use anyhow::Result;
use serde_json::{Map, Value};

/// `reserved_control_escape.CONTROL_SPELLINGS`, longest first (a longer
/// spelling wins over one it starts with, as in the release's pattern).
const CONTROLS: [&str; 33] = [
    "<tts_text_bos_single>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|vision_start|>",
    "</tool_response>",
    "<|audio_start|>",
    "<|endoftext|>",
    "<tool_response>",
    "<|fim_middle|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|box_start|>",
    "<|image_pad|>",
    "<|quad_start|>",
    "<|repo_name|>",
    "<|video_pad|>",
    "<|file_sep|>",
    "<|im_start|>",
    "</tool_call>",
    "<|box_end|>",
    "<|quad_end|>",
    "<|fim_pad|>",
    "<tool_call>",
    "<|im_end|>",
    "<tts_pad>",
    "</think>",
    "<think>",
];

/// The names `_positive_index` reads as yes when no option is named "true".
const POSITIVE: [&str; 9] = ["true", "yes", "valid", "accept", "correct", "supported", "entailed", "positive", "pass"];
/// `NOUL_DEFAULTS`
const HOLDS: [&str; 2] = ["the statement holds", "it does not"];
/// `IMAGE_KEYS`: the top-level fields a picture may come in.
const IMAGE_KEYS: [&str; 6] = ["images", "image", "image_url", "image_urls", "image_data", "image_base64"];
/// `_B64_HEADS`: how base64 of a PNG, JPEG, GIF and WebP begins.
const IMAGE_HEADS: [&str; 4] = ["iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR"];

pub trait Codec {
    /// Token ids of `text`, control tokens recognised, none added.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    /// The text of `ids`, control tokens written out.
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

/// `str.isspace` of one character: Unicode whitespace and the four information separators.
fn space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn strip(s: &str) -> &str {
    s.trim_matches(space)
}
fn rstrip(s: &str) -> &str {
    s.trim_end_matches(space)
}

/// `quote_controls`
pub fn quote_controls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        match CONTROLS.iter().find(|c| rest.starts_with(**c)) {
            Some(c) => {
                out.push_str(&c.replace('<', "\\u003c").replace('>', "\\u003e"));
                rest = &rest[c.len()..];
            }
            None => {
                out.push('<');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Python's truth of a JSON value.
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

/// `Contract.render`: a string as it is, anything else as compact JSON.
fn render_state(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => dumps_compact(other),
    }
}

/// `render_instructions`: nothing (or anything Python calls false) as "", other values as JSON.
fn render_instructions(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(v) if truthy(v) => dumps(v),
        _ => String::new(),
    }
}

/// null and "": an option without a text of its own.
fn blank(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        _ => false,
    }
}

/// `options_of` for a yes/no question: (name, text) in the order shown.
fn noul_options(criteria: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let empty = Map::new();
    let c = match criteria {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(m)) => m,
        Some(_) => return Err(r#"a noul's "criteria", when given, is an object such as {"true": "what yes means", "false": "what no means"}"#.into()),
    };
    if c.keys().any(|k| k.to_lowercase() == "true") {
        return Ok(c.iter().map(|(k, v)| (k.clone(), option_text(k, v))).collect());
    }
    if c.is_empty() {
        return Ok(vec![("true".into(), HOLDS[0].into()), ("false".into(), HOLDS[1].into())]);
    }
    if c.len() != 2 {
        return Err("a noul whose \"criteria\" have no \"true\" names exactly two options".into());
    }
    let own = |v: Option<&Value>, default: &str| if blank(v) { default.to_string() } else { py_str(v.unwrap_or(&Value::Null)) };
    let (yes, no) = (own(c.get("yes"), HOLDS[0]), own(c.get("false").or(c.get("no")), HOLDS[1]));
    Ok(c.iter()
        .map(|(k, v)| {
            let text = match k.to_lowercase().as_str() {
                _ if !blank(Some(v)) => py_str(v),
                "yes" => yes.clone(),
                "false" | "no" => no.clone(),
                _ => k.clone(),
            };
            (k.clone(), text)
        })
        .collect())
}

fn option_text(name: &str, v: &Value) -> String {
    if blank(Some(v)) {
        name.to_string()
    } else {
        py_str(v)
    }
}

/// `_positive_index`: the yes/no option the answer is the probability of.
fn positive_index(names: &[(String, String)]) -> usize {
    let low: Vec<String> = names.iter().map(|(n, _)| n.to_lowercase()).collect();
    low.iter().position(|n| n == "true").or_else(|| low.iter().position(|n| POSITIVE.contains(&n.as_str()))).unwrap_or(0)
}

/// One question as the model reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub name: String,
    pub question: Question,
    pub instructions: String,
    /// Texts, in the order they are labelled.
    pub options: Vec<String>,
    /// The option a yes/no answer is the probability of (0 for the other types).
    pub positive: usize,
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

fn ask(name: &str, q: &Value, labels: usize) -> Result<Asked, Refusal> {
    let bad = |msg: &str| -> Refusal { Refusal::Invalid(format!("questions.{name}: {msg}")) };
    let Some(o) = q.as_object() else {
        return Err(bad(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#));
    };
    let instructions = render_instructions(o.get("instructions"));
    let criteria = o.get("criteria");
    let mut positive = 0;
    let (question, options) = match o.get("type").map_or(Some("choice"), Value::as_str) {
        Some("noul") => {
            if ["threshold", "noul_threshold"].iter().any(|k| o.get(*k).is_some_and(|v| !v.is_null())) {
                return Err(bad("\"threshold\" is not served by gds: compare the answer's \"noul\" with it"));
            }
            let named = noul_options(criteria).map_err(|e| bad(&e))?;
            positive = positive_index(&named);
            (Question::Noul { instructions: instructions.clone(), criteria: criteria.and_then(Value::as_object).cloned() }, named.into_iter().map(|(_, t)| t).collect())
        }
        Some("choice") => {
            let Some(m) = criteria.and_then(Value::as_object).filter(|m| !m.is_empty()) else {
                return Err(bad(r#"a choice's "criteria" names the options: {"billing": "Charges and refunds", "shipping": "Delivery"}"#));
            };
            let named: Vec<(String, String)> = m.iter().map(|(k, v)| (k.clone(), option_text(k, v))).collect();
            let texts = named.iter().map(|(_, t)| t.clone()).collect();
            (Question::Choice { instructions: instructions.clone(), criteria: named.into_iter().map(|(k, t)| (k, Some(t))).collect() }, texts)
        }
        Some("score") => {
            let Some(a) = criteria.and_then(Value::as_array).filter(|a| !a.is_empty()) else {
                return Err(bad(r#"a score's "criteria" lists its levels, lowest first: ["Can wait", "Today", "Now"]"#));
            };
            let texts: Vec<String> = a.iter().enumerate().map(|(i, v)| option_text(&i.to_string(), v)).collect();
            (Question::Score { instructions: instructions.clone(), criteria: texts.clone() }, texts)
        }
        _ => return Err(bad(&format!("\"type\" must be one of: {}", crate::contract::SERVED_TYPES))),
    };
    if options.len() > labels {
        return Err(bad(&format!("{} options; at most {labels} are read", options.len())));
    }
    Ok(Asked { name: name.to_string(), question, instructions, options, positive })
}

/// `_b64_bytes(s)` and `sniff_image`, for text that begins as an image does:
/// one unbroken base64 token that decodes, holding a PNG, JPEG, GIF or WebP.
fn base64_picture(s: &str) -> bool {
    if s.len() < 64 || !IMAGE_HEADS.iter().any(|h| s.starts_with(h)) {
        return false;
    }
    let data = s.trim_end_matches('=');
    if data.len() % 4 == 1 || !data.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/') {
        return false;
    }
    // the first 12 bytes: 16 characters
    let six = |b: u8| match b {
        b'A'..=b'Z' => b - b'A',
        b'a'..=b'z' => b - b'a' + 26,
        b'0'..=b'9' => b - b'0' + 52,
        b'+' => 62,
        _ => 63,
    };
    let mut head = Vec::with_capacity(12);
    for c in data.as_bytes()[..16].chunks(4) {
        let v = c.iter().fold(0u32, |v, b| v << 6 | six(*b) as u32);
        head.extend_from_slice(&v.to_be_bytes()[1..]);
    }
    head.starts_with(b"\x89PNG\r\n\x1a\n") || head.starts_with(b"\xff\xd8\xff") || head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") || (head.starts_with(b"RIFF") && &head[8..12] == b"WEBP")
}

/// `_DATA_URI`: `data:image/<name>;base64,` at the start, in any case.
fn data_uri(s: &str) -> bool {
    let low: String = s.chars().take(200).collect::<String>().to_ascii_lowercase();
    let Some(rest) = low.strip_prefix("data:image/") else { return false };
    let name = rest.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-'))).unwrap_or(rest.len());
    name > 0 && rest[name..].starts_with(";base64,")
}

/// A picture as `media::parse` takes one: base64 on one line, in the standard alphabet and padded. The rest (a URL) is
/// left for it to refuse.
fn inline(s: &str) -> Value {
    let s = strip(s);
    let (label, body) = match s.split_once(',') {
        Some((_, body)) if data_uri(s) => ("data:image/png;base64,", body),
        _ if s.contains(':') => return s.into(),
        _ => ("", s),
    };
    let mut b: String = body.chars().filter(|c| !space(*c)).map(|c| match c { '-' => '+', '_' => '/', c => c }).collect();
    while b.len() % 4 != 0 {
        b.push('=');
    }
    format!("{label}{b}").into()
}

/// `explicit_image`: an entry of a top-level field, or a gds media item.
fn given(v: &Value) -> Value {
    let Some(o) = v.as_object() else { return v.as_str().map_or(v.clone(), inline) };
    let text = |k: &str| {
        let v = o.get(k)?;
        v.as_str().or_else(|| v.get("url").or(v.get("data")).and_then(Value::as_str))
    };
    let typed = o.get("type").and_then(Value::as_str).filter(|t| ["image_url", "image"].contains(t));
    match typed.into_iter().chain(["url", "image_url", "data", "image", "data_base64", "base64"]).find_map(text) {
        Some(s) if !o.contains_key("path") => inline(s),
        _ => v.clone(),
    }
}

/// `lift_images`: the state with each picture inside it replaced by `[image N]`, the pictures added to `found`.
fn lift(v: &Value, found: &mut Vec<Value>) -> Value {
    let text = |s: &str| data_uri(strip(s)) || base64_picture(strip(s));
    let mut take = |s: &str| -> Value {
        found.push(inline(s));
        format!("[image {}]", found.len()).into()
    };
    match v {
        Value::String(s) if text(s) => take(s),
        Value::Array(a) => a.iter().map(|x| lift(x, found)).collect(),
        Value::Object(o) => {
            let part = match o.get("type").and_then(Value::as_str) {
                Some("base64") => o.get("data").and_then(Value::as_str).filter(|_| match o.get("media_type") {
                    Some(m) if truthy(m) => data_uri(&format!("data:{};base64,", py_str(m))),
                    _ => true,
                }),
                Some(t @ ("image_url" | "image" | "input_image")) => {
                    let mut inner = if t == "input_image" { o.get("image_url").or(o.get("image")) } else { o.get(t) };
                    if let Some(Value::Object(i)) = inner {
                        inner = i.get("url").or(i.get("data"));
                    }
                    inner.and_then(Value::as_str).filter(|s| {
                        let low = strip(s).chars().take(8).collect::<String>().to_ascii_lowercase();
                        text(s) || low.starts_with("http://") || low.starts_with("https://")
                    })
                }
                _ => None,
            };
            match part {
                Some(s) => take(s),
                None => Value::Object(o.iter().map(|(k, x)| (k.clone(), lift(x, found))).collect()),
            }
        }
        other => other.clone(),
    }
}

/// `assets.bind`: pictures given under a name, `{"photo-1": {"type": "image", "data_base64": ...}}`. Wherever a string of
/// the state or of a question's instructions or criteria holds the name, it reads `[image N]`, and the picture joins the
/// request's `images` once, at its first use.
fn bind_assets(obj: &mut Map<String, Value>) -> Result<(), Refusal> {
    let Some(assets) = obj.remove("assets") else { return Ok(()) };
    let Some(assets) = assets.as_object() else { return invalid("\"assets\" maps names to pictures") };
    for (name, a) in assets {
        let bad = |what: &str| invalid(format!("assets.{name}: {what}"));
        if strip(name).is_empty() || a["type"] != "image" {
            return bad("an asset is {\"type\": \"image\", \"data_base64\": ...} under a name");
        }
        let Some(data) = a["data_base64"].as_str().filter(|d| !d.is_empty()) else { return bad("\"data_base64\" is required") };
        let png = data.trim_start().starts_with("iVBOR");
        match a.get("format").map(|f| f.as_str().unwrap_or("").to_lowercase()).as_deref() {
            None => {}
            Some("png") if png => {}
            Some("jpg" | "jpeg") if !png => {}
            _ => return bad("\"format\" is \"png\" or \"jpg\", and what the picture is"),
        }
    }
    let mut images = match obj.get("images") {
        Some(Value::Array(a)) => a.clone(),
        Some(s @ Value::String(_)) => vec![s.clone()],
        _ => Vec::new(),
    };
    let mut at: Vec<(&String, usize)> = Vec::new();
    let mut bind = |s: &str| -> String {
        let (mut out, mut i) = (String::new(), 0);
        while let Some(c) = s[i..].chars().next() {
            let Some(name) = assets.keys().filter(|n| s[i..].starts_with(n.as_str())).max_by_key(|n| n.chars().count()) else {
                out.push(c);
                i += c.len_utf8();
                continue;
            };
            let n = at.iter().find(|x| x.0 == name).map(|x| x.1).unwrap_or_else(|| {
                images.push(assets[name]["data_base64"].clone());
                at.push((name, images.len()));
                images.len()
            });
            out.push_str(&format!("[image {n}]"));
            i += name.len();
        }
        out
    };
    fn walk(v: &mut Value, f: &mut dyn FnMut(&str) -> String) {
        match v {
            Value::String(s) => *s = f(s),
            Value::Array(a) => a.iter_mut().for_each(|x| walk(x, f)),
            Value::Object(o) => o.values_mut().for_each(|x| walk(x, f)),
            _ => {}
        }
    }
    if let Some(state) = obj.get_mut("state") {
        walk(state, &mut bind);
    }
    for q in obj.get_mut("questions").and_then(Value::as_object_mut).into_iter().flat_map(|m| m.values_mut()) {
        for field in ["instructions", "criteria"] {
            if let Some(v) = q.get_mut(field) {
                walk(v, &mut bind);
            }
        }
    }
    if let Some(name) = assets.keys().find(|n| !at.iter().any(|x| x.0 == *n)) {
        return invalid(format!("assets.{name}: nothing in the request names it"));
    }
    if !images.is_empty() {
        obj.insert("images".into(), images.into());
    }
    Ok(())
}

/// Everything in a request beside the state and the questions. The fields
/// the release reads are taken when they ask for what is served here, and
/// refused, never ignored, when they ask for something else.
fn options_of_request(obj: &Map<String, Value>) -> Result<Mode, Refusal> {
    let null = Value::Null;
    let field = |k: &str| obj.get(k).unwrap_or(&null);
    if let Some(k) = ["video", "videos", "audio"].iter().find(|k| truthy(field(k))) {
        return invalid(format!("\"{k}\" is not taken by this model: it reads a state and pictures"));
    }
    let kwargs = field("kwargs");
    let both = |k: &str| -> Result<Value, Refusal> {
        let (top, sub) = (field(k), kwargs.get(k).unwrap_or(&null));
        if !top.is_null() && !sub.is_null() && top != sub {
            return invalid(format!("\"{k}\" and \"kwargs.{k}\" differ: set one"));
        }
        Ok(if top.is_null() { sub.clone() } else { top.clone() })
    };
    // `attention_mode` may differ in spelling between the two places as long as both mean the same
    for v in [field("attention_mode"), kwargs.get("attention_mode").unwrap_or(&null)] {
        match v.as_str().map(|s| strip(s).to_lowercase()).as_deref() {
            None if v.is_null() => {}
            Some("bidirectional" | "two-way") => {}
            Some("causal" | "one-way") => return invalid("\"attention_mode\" one-way is not served by gds: this model is read two-way"),
            _ => return invalid("\"attention_mode\" is \"two-way\""),
        }
    }
    let tier = match field("effort") {
        Value::Null => "fast",
        Value::String(s) => s.as_str(),
        Value::Object(o) => match o.get("tier") {
            None | Some(Value::Null) => "fast",
            Some(t) => t.as_str().unwrap_or(""),
        },
        _ => "",
    };
    if !matches!(tier, "fast" | "balanced" | "thorough") {
        return invalid("\"effort\" is \"fast\", \"balanced\" or \"thorough\" (every tier is one read, plus a second one where the mode asks for it)");
    }
    if !matches!(field("reason"), Value::Null | Value::Bool(false)) && field("reason") != "off" {
        return invalid("\"reason\" is not served: this model has no thinking pass");
    }
    let orders = &kwargs["readout"]["orders"];
    if !orders.is_null() && orders.as_f64() != Some(1.0) {
        return invalid("\"kwargs.readout.orders\" other than 1 is not served by gds");
    }
    if !matches!(&kwargs["calibrator"], Value::Null) && kwargs["calibrator"] != "residual" || kwargs["calhead"] == Value::Bool(false) {
        return invalid("\"kwargs.calibrator\" other than \"residual\" is not served by gds: the calibration head is always applied");
    }
    let mode = both("mode")?;
    match mode.as_str().map(|s| strip(s).to_lowercase()).as_deref() {
        None if mode.is_null() => Ok(Mode::Aa),
        Some("auto") => Ok(Mode::Aa),
        Some(m) if MODES.iter().any(|x| x.name() == m) => Ok(*MODES.iter().find(|x| x.name() == m).unwrap()),
        _ => invalid(format!("\"mode\" is one of: auto, {}", MODES.map(|m| m.name()).join(", "))),
    }
}

/// A request body, checked: its mode, its state as text, its pictures, its questions.
pub fn parse(body: &Value, labels: usize) -> Result<(Mode, String, Vec<Value>, Vec<Asked>), Refusal> {
    let Some(obj) = body.as_object() else {
        return invalid("the request body must be a JSON object with \"state\" and \"questions\"");
    };
    let mode = options_of_request(obj)?;
    let mut bound = obj.clone();
    if let Some(items) = bound.remove("media").filter(truthy) {
        if IMAGE_KEYS.iter().any(|k| obj.get(*k).is_some_and(truthy)) {
            return invalid("give pictures in \"media\" or in the model's own fields, not both");
        }
        if !items.is_array() {
            return invalid("\"media\" is a list");
        }
        bound.insert("images".into(), items);
    }
    bind_assets(&mut bound)?;
    let obj = &bound;
    let Some(state) = obj.get("state") else {
        return invalid("\"state\" is required (it may be text, an object, a list, or null)");
    };
    let Some(questions) = obj.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        return invalid("\"questions\" must be a non-empty object");
    };
    let mut pictures: Vec<Value> = Vec::new();
    for v in IMAGE_KEYS.iter().filter_map(|k| obj.get(*k)) {
        match v {
            Value::Null => {}
            Value::Array(a) => pictures.extend(a.iter().map(given)),
            v => pictures.push(given(v)),
        }
    }
    let state = lift(state, &mut pictures);
    let asked = questions.iter().map(|(name, q)| ask(name, q, labels)).collect::<Result<Vec<_>, _>>()?;
    Ok((mode, render_state(&state), pictures, asked))
}

/// The length of the longest prefix several sequences share; 0 for one alone.
pub fn common_prefix(seqs: &[Vec<u32>]) -> usize {
    let Some((first, rest)) = seqs.split_first().filter(|(_, r)| !r.is_empty()) else { return 0 };
    let n = seqs.iter().map(Vec::len).min().unwrap_or(0);
    (0..n).find(|i| rest.iter().any(|s| s[*i] != first[*i])).unwrap_or(n)
}

/// A request's prompts: one a question, then the second reads the mode may ask for.
pub struct Packed {
    pub sequences: Vec<Sequence>,
    /// The request's tokens as the release counts them: every prompt, the head they share once.
    pub input_tokens: usize,
}

fn sequence(question: usize, ids: Vec<u32>) -> Sequence {
    let t = ids.len();
    Sequence { first: question, state_len: t, group: vec![-1; t], ends: vec![t - 1], slots: vec![vec![t - 1]], ids }
}

/// `truncate_state`: a state over the mode's cap keeps its two ends around a "..." line.
fn cut_state(tok: &impl Codec, text: String, cap: usize) -> Result<String, Refusal> {
    if text.len() <= cap {
        return Ok(text); // never more tokens than bytes
    }
    let ids = tok.encode(&text).map_err(Refusal::Failed)?;
    if ids.len() <= cap {
        return Ok(text);
    }
    let half = cap / 2;
    let part = |ids: &[u32]| tok.decode(ids).map_err(Refusal::Failed);
    Ok(format!("{}\n...\n{}", part(&ids[..half])?, part(&ids[ids.len() - half..])?))
}

/// The tokens of a request's pictures as the first read shows them, and as the second one does (larger; None when they
/// cannot be shown so).
#[derive(Default)]
pub struct Shown {
    pub count: usize,
    pub first: Vec<u32>,
    pub again: Option<Vec<u32>>,
}

/// The prompts of a request. `limit` is the longest one taken. Pictures stand at the head of every user turn.
pub fn pack(tok: &impl Codec, set: &Settings, mode: Mode, state: String, shown: &Shown, asked: &[Asked], limit: usize) -> Result<Packed, Refusal> {
    let rules = mode.rules();
    let room = (set.context - HEADROOM).saturating_sub(shown.count * set.pictures.as_ref().map_or(0, |p| p.tokens()));
    if room == 0 {
        return invalid(format!("{} pictures leave no room in the model's context", shown.count));
    }
    let state = cut_state(tok, state, rules.state_cap.min(room))?;
    let head = format!("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n", strip(&set.system));
    let chat = |pictures: &[u32], user: &str| -> Result<Vec<u32>, Refusal> {
        let turn = format!("{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        if pictures.is_empty() {
            return tok.encode(&(head.clone() + &turn)).map_err(Refusal::Failed);
        }
        let mut ids = tok.encode(&head).map_err(Refusal::Failed)?;
        ids.extend(pictures);
        ids.extend(tok.encode(&turn).map_err(Refusal::Failed)?);
        Ok(ids)
    };
    let user = |a: &Asked| -> String {
        let mut s = format!("{}\n\n{}\n", rstrip(&state), rstrip(&a.instructions));
        for (label, text) in set.labels.iter().zip(&a.options) {
            s.push_str(&format!("\n{}. {text}", label.0));
        }
        s.push_str("\n\n");
        s.push_str(&set.ask);
        quote_controls(strip(&s))
    };
    let users: Vec<String> = asked.iter().map(user).collect();
    let limit = limit.min(set.context - 1);
    let mut first = Vec::with_capacity(asked.len());
    for u in &users {
        let ids = chat(&shown.first, u)?;
        if ids.len() > limit {
            return Err(Refusal::TooLong { tokens: ids.len(), limit });
        }
        first.push(ids);
    }
    let input_tokens = first.iter().map(Vec::len).sum::<usize>() - common_prefix(&first) * (first.len() - 1);
    let mut again = Vec::new();
    if shown.count > 0 {
        for (k, (a, u)) in asked.iter().zip(&users).enumerate() {
            let Some(pictures) = shown.again.as_ref().filter(|_| a.options.len() > 1) else { continue };
            let ids = chat(pictures, u)?;
            if ids.len() <= limit {
                again.push(sequence(k, ids));
            }
        }
    } else if rules.reread_below > 0.0 && input_tokens <= rules.reread_max_tokens {
        for (k, (a, u)) in asked.iter().zip(&users).enumerate() {
            if matches!(a.question, Question::Score { .. }) || a.options.len() < 2 {
                continue; // a score is read once, and one option is never in doubt
            }
            let ids = chat(&[], &format!("{u}{}{u}", super::settings::READ_AGAIN))?;
            if ids.len() <= limit {
                again.push(sequence(k, ids)); // else the first read stands, as when the release's second read fails
            }
        }
    }
    let sequences = first.into_iter().enumerate().map(|(k, ids)| sequence(k, ids)).chain(again).collect();
    Ok(Packed { sequences, input_tokens })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One token per character.
    struct Chars;
    impl Codec for Chars {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32).collect())
        }
        fn decode(&self, ids: &[u32]) -> Result<String> {
            Ok(ids.iter().filter_map(|i| char::from_u32(*i)).collect())
        }
    }
    fn text(s: &Sequence) -> String {
        Chars.decode(&s.ids).unwrap()
    }

    #[test]
    fn the_prompt_is_the_releases() {
        let set = Settings::for_tests();
        let (mode, state, _, asked) = parse(
            &json!({"state": {"a": [1, "x"]}, "questions": {
                "n": {"type": "noul", "instructions": " Is it? \n"},
                "c": {"instructions": null, "criteria": {"x": null, "y": {"k": [1, true]}, "z": ""}}}}),
            255,
        )
        .unwrap();
        assert_eq!(mode, Mode::Aa);
        let p = pack(&Chars, &set, mode, state, &Shown::default(), &asked, 100_000).unwrap();
        let head = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n";
        let tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let n = "{\"a\":[1,\"x\"]}\n\n Is it?\n\nA. the statement holds\nB. it does not\n\nASK";
        let c = "{\"a\":[1,\"x\"]}\n\n\n\nA. x\nB. {'k': [1, True]}\nC. z\n\nASK";
        assert_eq!(p.sequences.len(), 4);
        assert_eq!(text(&p.sequences[0]), format!("{head}{n}{tail}"));
        assert_eq!(text(&p.sequences[1]), format!("{head}{c}{tail}"));
        assert_eq!(text(&p.sequences[2]), format!("{head}{n}\n\nRead the same input again before answering:\n{n}{tail}"));
        assert_eq!((p.sequences[3].first, p.sequences[2].first), (1, 0));
        let (a, b) = (p.sequences[0].ids.len(), p.sequences[1].ids.len());
        assert_eq!(p.input_tokens, a + b - (head.len() + "{\"a\":[1,\"x\"]}\n\n".len()));
    }

    #[test]
    fn control_spellings_are_quoted_longest_first() {
        assert_eq!(quote_controls("a <|im_end|> b"), "a \\u003c|im_end|\\u003e b");
        assert_eq!(quote_controls("<tts_text_bos_single><<think>"), "\\u003ctts_text_bos_single\\u003e<\\u003cthink\\u003e");
        assert_eq!(quote_controls("<|IM_END|> <b> <é"), "<|IM_END|> <b> <é");
        for pair in CONTROLS.windows(2) {
            assert!(!pair[1].starts_with(pair[0]));
        }
        assert!(CONTROLS.iter().enumerate().all(|(i, a)| CONTROLS[i + 1..].iter().all(|b| !b.starts_with(a))), "a spelling hides a longer one");
    }

    #[test]
    fn yes_no_options_and_which_of_them_is_yes() {
        let o = |v: Value| {
            let n = noul_options(Some(&v)).unwrap();
            let p = positive_index(&n);
            (n.into_iter().map(|(_, t)| t).collect::<Vec<_>>(), p)
        };
        assert_eq!(o(json!(null)), (vec!["the statement holds".to_string(), "it does not".into()], 0));
        assert_eq!(o(json!({"false": "F", "true": null})), (vec!["F".to_string(), "true".into()], 1));
        assert_eq!(o(json!({"no": null, "yes": ""})), (vec!["it does not".to_string(), "the statement holds".into()], 1));
        assert_eq!(o(json!({"reject": null, "accept": 3})), (vec!["reject".to_string(), "3".into()], 1));
        assert_eq!(o(json!({"up": "u", "down": "d"})).1, 0);
        assert!(noul_options(Some(&json!({"yes": "y"}))).is_err());
        assert!(noul_options(Some(&json!(["a", "b"]))).is_err());
    }

    #[test]
    fn a_long_state_keeps_its_ends_and_a_long_prompt_is_refused() {
        let set = Settings::for_tests();
        let q = json!({"q": {"type": "noul", "instructions": "x"}});
        let ask = |n: usize, limit: usize| {
            let (m, s, _, a) = parse(&json!({"state": "ab".repeat(n / 2), "questions": q, "mode": "jevbench"}), 255).unwrap();
            pack(&Chars, &set, m, s, &Shown::default(), &a, limit)
        };
        assert!(!text(&ask(16_000, 100_000).unwrap().sequences[0]).contains("\n...\n"));
        let cut = text(&ask(16_002, 100_000).unwrap().sequences[0]);
        assert!(cut.contains(&format!("b\n...\na")) && cut.contains(&"ab".repeat(4000)) && !cut.contains(&"ab".repeat(4001)));
        assert_eq!(ask(100, 100_000).unwrap().sequences.len(), 1, "this mode reads once");
        assert!(matches!(ask(16_000, 16_000), Err(Refusal::TooLong { limit: 16_000, .. })), "a request over the server's own limit is refused, never cut");
    }

    #[test]
    fn pictures_are_lifted_out_of_the_state_and_text_like_them_is_not() {
        let holds_picture = |v: &Value| {
            let mut found = Vec::new();
            lift(v, &mut found);
            !found.is_empty()
        };
        let png = "iVBORw0KGgo".to_string() + &"A".repeat(80);
        for v in [json!("data:image/png;base64,AA"), json!(" DATA:image/PNG;base64,"), json!([{"a": png}]), json!({"type": "image", "image": {"url": "HTTPS://x"}}), json!({"type": "base64", "data": "x"})] {
            assert!(holds_picture(&v), "{v}");
        }
        for v in [json!("see data:image/png;base64,AA"), json!(&png[..50]), json!(png.clone() + " "), json!({"type": "image", "image": "a sunset"}), json!({"url": "https://x"}), json!("data:image/;base64,x"), json!(7)] {
            let spaced = v.as_str().is_some_and(|s| s.ends_with(' '));
            assert_eq!(holds_picture(&v), spaced, "{v}"); // surrounding space is stripped first, as the release does
        }
    }

    #[test]
    fn pictures_are_numbered_and_stand_before_the_text() {
        let png = "iVBORw0KGgo".to_string() + &"A".repeat(81);
        let asset = json!({"type": "image", "format": "png", "data_base64": "iVBORw0K"});
        let (mode, state, pictures, asked) = parse(
            &json!({"state": {"a": "see ref-1 and ref-1", "b": [png], "c": {"type": "image_url", "image_url": {"url": "data:image/png;base64,-_A"}}}, "image_url": "AAAA",
                "assets": {"ref-1": asset, "ref-12": asset}, "questions": {"q": {"type": "choice", "instructions": "is it ref-12?", "criteria": {"ref-1": "ref-1", "y": null}}}}),
            255,
        )
        .unwrap();
        // the assets join `images`, which come first; then the other fields, then those inside the state
        assert_eq!(state, r#"{"a":"see [image 1] and [image 1]","b":["[image 4]"],"c":"[image 5]"}"#);
        assert_eq!(asked[0].instructions, "is it [image 2]?");
        assert_eq!(asked[0].options, ["[image 1]", "y"]);
        assert_eq!(pictures[2..], [json!("AAAA"), json!(png), json!("data:image/png;base64,+/A=")]);
        let set = Settings::for_tests();
        let shown = Shown { count: 5, first: vec![1, 2], again: Some(vec![1, 2, 2]) };
        let p = pack(&Chars, &set, mode, state.clone(), &shown, &asked, 100_000).unwrap();
        let plain = pack(&Chars, &set, Mode::Jevbench, state, &Shown::default(), &asked, 100_000).unwrap();
        let head = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n".len();
        for (seq, pictures) in p.sequences.iter().zip([&[1, 2][..], &[1, 2, 2]]) {
            assert_eq!(&seq.ids[head..head + pictures.len()], pictures);
            assert_eq!([&seq.ids[..head], &seq.ids[head + pictures.len()..]].concat(), plain.sequences[0].ids);
        }
        assert_eq!((p.sequences.len(), p.sequences[1].first), (2, 0));
        for bad in [json!({"media": [{"path": "x"}], "images": ["AAAA"]}), json!({"media": 3})] {
            let mut body = json!({"state": "s", "questions": {"q": {"type": "noul"}}});
            body.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
            assert!(matches!(parse(&body, 255), Err(Refusal::Invalid(_))), "{bad}");
        }
    }

    #[test]
    fn what_the_release_offers_and_gds_does_not_is_refused() {
        let body = |extra: Value| {
            let mut b = json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}});
            b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            parse(&b, 255).map(|p| p.0)
        };
        assert_eq!(body(json!({"mode": " Decision_Index"})).unwrap(), Mode::DecisionIndex);
        assert_eq!(body(json!({"kwargs": {"mode": "jevbench"}, "effort": {}, "reason": false, "attention_mode": "two-way"})).unwrap(), Mode::Jevbench);
        for v in [
            json!({"mode": "x"}),
            json!({"mode": 1}),
            json!({"mode": "aa", "kwargs": {"mode": "auto"}}),
            json!({"attention_mode": "causal"}),
            json!({"reason": "on"}),
            json!({"effort": "max"}),
            json!({"videos": ["x"]}),
            json!({"assets": null}),
            json!({"assets": {"a": {"type": "image", "data_base64": "AAAA"}}}),
            json!({"kwargs": {"readout": {"orders": 2}}}),
            json!({"kwargs": {"calibrator": "temperature"}}),
            json!({"kwargs": {"calhead": false}}),
            json!({"questions": {}}),
            json!({"questions": {"q": {"type": "box"}}}),
            json!({"questions": {"q": {"type": "noul", "threshold": 0.7}}}),
        ] {
            assert!(matches!(body(v.clone()), Err(Refusal::Invalid(_))), "{v}");
        }
    }
}
