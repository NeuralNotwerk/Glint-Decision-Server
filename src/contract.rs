//! The `/v1/systemone` contract, the same for every model family: the
//! questions a caller may ask, and how a request is refused.
//!
//! Served question types: `noul`, `choice` (single), `score`. The typed
//! answers (text / number / date / box / boxes, multiple choice), spoken
//! questions and media are refused unless a family names them (`Types`).

use serde_json::{json, Map, Value};

pub const SERVED_TYPES: &str = "noul, choice, score";

/// A request the caller has to change (HTTP 400).
#[derive(Debug, Clone, PartialEq)]
pub struct Invalid(pub String);

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Invalid {}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Invalid> {
    Err(Invalid(msg.into()))
}

#[derive(Debug, Clone, PartialEq)]
pub enum Question {
    /// Yes or no; `criteria` may say what each means.
    Noul { instructions: String, criteria: Option<Map<String, Value>> },
    /// One of the named options (name, description).
    Choice { instructions: String, criteria: Vec<(String, Option<String>)> },
    /// An ordinal level, lowest first.
    Score { instructions: String, criteria: Vec<String> },
    /// Any of the named options: a yes or no for each.
    Multiple { instructions: String, criteria: Vec<(String, Option<String>)> },
    /// A number estimated on a grid over a declared range.
    Estimate { instructions: String, low: f64, high: f64, step: Option<f64>, unit: Option<String> },
    /// Where something is in the request's one picture: four edges, or nothing.
    Box { instructions: String },
    /// Every instance of something in the request's one picture; `max` blocks are read.
    Boxes { instructions: String, max: Option<usize> },
    /// The same as `Box` in the form of a release that answers with corners (SenseNova's `bbox`).
    Bbox { instructions: String },
    /// When something happens in the request's one video, `duration` seconds long: its start and end.
    Span { instructions: String, duration: f64 },
}

/// Python's `round(x)` of a float: halves to the even neighbour.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// Python's `math.isclose(a, b, rel_tol=1e-9, abs_tol=abs_tol)`.
pub fn is_close(a: f64, b: f64, abs_tol: f64) -> bool {
    a == b || (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(abs_tol)
}

impl Question {
    pub fn cardinality(&self) -> usize {
        match self {
            Question::Noul { .. } => 2,
            Question::Choice { criteria, .. } | Question::Multiple { criteria, .. } => criteria.len(),
            Question::Score { criteria, .. } => criteria.len(),
            Question::Estimate { .. } => self.grid().map_or(0, |g| g.2),
            Question::Box { .. } | Question::Boxes { .. } | Question::Bbox { .. } | Question::Span { .. } => 0,
        }
    }

    /// A typed answer: read at its own slots, without the temperature, and
    /// answered in its own shape.
    pub fn typed(&self) -> bool {
        matches!(self, Question::Multiple { .. } | Question::Estimate { .. } | Question::Box { .. } | Question::Boxes { .. } | Question::Bbox { .. } | Question::Span { .. })
    }

    /// An estimate's grid (low, high, size): `step` apart, 128 values at most.
    pub fn grid(&self) -> Option<(f64, f64, usize)> {
        match self {
            Question::Estimate { low, high, step, .. } => {
                let size = match step {
                    None => 128,
                    Some(s) => 128.min(round_half_even((high - low) / s) as usize + 1),
                };
                Some((*low, *high, size))
            }
            _ => None,
        }
    }
}

/// Which question types a model family reads beyond noul, choice and score.
#[derive(Debug, Clone, Copy, Default)]
pub struct Types {
    /// Multiple choice and ranged number estimates.
    pub slots: bool,
    /// `box` and `boxes`; the most blocks a `boxes` question's `max` may ask.
    pub boxes: Option<usize>,
    /// Spoken questions: `instructions` as an audio item.
    pub spoken: bool,
}

/// Stands in a question's `instructions` for a clip the family reads itself:
/// a private-use character no written question is taken for.
pub const SPOKEN: &str = "\u{e000}";

impl Types {
    pub fn served(&self) -> String {
        let mut s = SERVED_TYPES.to_string();
        if self.slots {
            s.push_str(", choice with \"multiple\", number with a \"range\"");
        }
        if self.boxes.is_some() {
            s.push_str(", box, boxes");
        }
        s
    }
}

/// A caller's question in the API's JSON, or what to change: noul, choice
/// and score only.
pub fn parse_question(q: &Value) -> Result<Question, Invalid> {
    parse_question_of(q, &Types::default())
}

/// A caller's question, with the further types `types` names.
pub fn parse_question_of(q: &Value, types: &Types) -> Result<Question, Invalid> {
    let Some(o) = q.as_object() else {
        return invalid(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#);
    };
    let served = types.served();
    let kind = match o.get("type") {
        Some(Value::String(s)) => s.as_str(),
        _ => return invalid(format!("\"type\" must be one of: {served}")),
    };
    let estimate = kind == "number" && o.contains_key("range");
    match kind {
        "noul" | "choice" | "score" => {}
        "box" | "boxes" if types.boxes.is_some() => {}
        "number" if estimate && types.slots => {}
        "number" if types.slots => {
            return invalid("a \"number\" read from the state is not served by gds; a number estimated on a range is: {\"type\": \"number\", \"range\": [low, high]}")
        }
        "text" | "number" | "date" | "box" | "boxes" => return invalid(format!("\"type\" {kind:?} is not served by gds; it serves: {served}")),
        _ => return invalid(format!("\"type\" must be one of: {served}")),
    }
    let instructions = match o.get("instructions") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::Object(_)) if types.spoken => SPOKEN.to_string(),
        Some(Value::Object(_)) => return invalid("spoken \"instructions\" (media) are not served for this model; send the question as text"),
        _ => return invalid("\"instructions\" must be the question as non-empty text"),
    };
    let multiple = match o.get("multiple") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) if kind != "choice" => {
            return invalid(r#""multiple" belongs to a choice: {"type": "choice", "multiple": true, "criteria": {...}}"#)
        }
        Some(Value::Bool(true)) if types.slots => true,
        Some(Value::Bool(true)) => return invalid("\"multiple\" (multiple choice) is not served by gds"),
        Some(_) => return invalid("\"multiple\" is true or false"),
    };
    if o.contains_key("max") {
        let most = types.boxes.unwrap_or(0);
        if !(kind == "boxes" && o["max"].as_u64().is_some_and(|m| m >= 1 && m as usize <= most)) {
            return invalid(format!(
                "\"max\" belongs to boxes, a whole number from 1 to {most}: {{\"type\": \"boxes\", \"instructions\": \"Every cup.\", \"max\": 4}}"
            ));
        }
    }
    if o.contains_key("step") && !o.contains_key("range") {
        return invalid(r#""step" needs a "range": {"type": "number", "range": [0, 10], "step": 1}"#);
    }
    if o.contains_key("range") {
        let bounds: Option<Vec<f64>> = o["range"].as_array().filter(|a| a.len() == 2).and_then(|a| a.iter().map(Value::as_f64).collect());
        let (Some(b), true) = (bounds, kind == "number") else {
            return invalid(r#"an estimate is {"type": "number", "range": [low, high]}, with an optional "step""#);
        };
        let step = match o.get("step") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(s) => Some(s),
                None => return invalid("an estimate's \"step\" is a number"),
            },
        };
        let (low, high) = (b[0], b[1]);
        let whole = |s: f64| s > 0.0 && is_close((high - low) / s, round_half_even((high - low) / s), 0.0);
        if !(low < high) || step.is_some_and(|s| !whole(s)) {
            return invalid("an estimate's range runs low to high and its step, above 0, divides it");
        }
        let unit = match o.get("unit") {
            None | Some(Value::Null) => None,
            Some(Value::String(u)) => Some(u.clone()),
            Some(_) => return invalid("\"unit\" is text"),
        };
        return Ok(Question::Estimate { instructions, low, high, step, unit });
    }
    let criteria = o.get("criteria").filter(|c| !c.is_null());
    match kind {
        "box" => Ok(Question::Box { instructions }),
        "boxes" => Ok(Question::Boxes { instructions, max: o.get("max").and_then(Value::as_u64).map(|m| m as usize) }),
        "noul" => match criteria {
            None => Ok(Question::Noul { instructions, criteria: None }),
            Some(Value::Object(m)) => Ok(Question::Noul { instructions, criteria: Some(m.clone()) }),
            Some(_) => invalid(r#"a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"}"#),
        },
        "score" => {
            let levels: Option<Vec<String>> =
                criteria.and_then(Value::as_array).and_then(|a| a.iter().map(|v| v.as_str().map(str::to_string)).collect());
            match levels {
                Some(l) if (2..=10).contains(&l.len()) => Ok(Question::Score { instructions, criteria: l }),
                _ => invalid(r#"a score's "criteria" lists 2 to 10 levels, lowest first: ["Can wait", "Today", "Now"]"#),
            }
        }
        _ => {
            let Some(m) = criteria.and_then(Value::as_object).filter(|m| !m.is_empty()) else {
                return invalid(r#"a choice's "criteria" names the options: {"billing": "Charges and refunds", "shipping": "Delivery"}"#);
            };
            let mut options = Vec::with_capacity(m.len());
            for (name, desc) in m {
                match desc {
                    Value::Null => options.push((name.clone(), None)),
                    Value::String(s) => options.push((name.clone(), Some(s.clone()))),
                    _ => return invalid(format!("a choice option's description is text or null (option {name:?})")),
                }
            }
            if multiple {
                Ok(Question::Multiple { instructions, criteria: options })
            } else {
                Ok(Question::Choice { instructions, criteria: options })
            }
        }
    }
}

/// A request's named questions, in the order given.
pub fn parse_questions(v: Option<&Value>) -> Result<Vec<(String, Question)>, Invalid> {
    parse_questions_of(v, &Types::default())
}

/// A request's named questions, with the further types `types` names.
pub fn parse_questions_of(v: Option<&Value>, types: &Types) -> Result<Vec<(String, Question)>, Invalid> {
    let Some(m) = v.and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        return invalid("\"questions\" must be a non-empty object");
    };
    m.iter()
        .map(|(name, q)| parse_question_of(q, types).map(|q| (name.clone(), q)).map_err(|e| Invalid(format!("questions.{name}: {}", e.0))))
        .collect()
}

/// Why a request was not answered.
#[derive(Debug)]
pub enum Refusal {
    /// The request has to change (HTTP 400, `invalid_request_error`).
    Invalid(String),
    /// The input is longer than the server takes (HTTP 400, `exceed_context_size_error`).
    TooLong { tokens: usize, limit: usize },
    /// The caller went away before the answer was ready.
    Cancelled,
    /// The server failed (HTTP 500).
    Failed(anyhow::Error),
}

impl From<Invalid> for Refusal {
    fn from(e: Invalid) -> Self {
        Refusal::Invalid(e.0)
    }
}

impl Refusal {
    pub fn status(&self) -> u16 {
        match self {
            Refusal::Invalid(_) | Refusal::TooLong { .. } => 400,
            Refusal::Cancelled => 499,
            Refusal::Failed(_) => 500,
        }
    }

    /// The error body, in the shape the llama.cpp server gives.
    pub fn body(&self) -> Value {
        match self {
            Refusal::Invalid(m) => json!({"error": {"code": 400, "message": m, "type": "invalid_request_error"}}),
            Refusal::TooLong { tokens, limit } => json!({"error": {
                "code": 400,
                "message": format!("the request exceeds the available context size ({tokens} tokens, limit {limit})"),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": tokens,
                "n_ctx": limit,
            }}),
            Refusal::Cancelled => json!({"error": {"code": 499, "message": "request cancelled", "type": "cancelled"}}),
            Refusal::Failed(e) => json!({"error": {"code": 500, "message": format!("{e:#}"), "type": "server_error"}}),
        }
    }
}

/// A request's questions, by name, in the order asked.
pub type Named = Vec<(String, Question)>;

/// A request body as an object, or the refusal.
pub fn body_object(body: &Value) -> Result<&Map<String, Value>, Refusal> {
    body.as_object().ok_or_else(|| Refusal::Invalid("the request body must be a JSON object with \"state\" and \"questions\"".into()))
}

/// The parts of a request body every family reads the same way: the state
/// and the questions. For a family that reads text only: media is refused.
pub fn parse_body(body: &Value) -> Result<(&Value, Named), Refusal> {
    let obj = body_object(body)?;
    if crate::media::present(obj) {
        return Err(Refusal::Invalid("media (pictures, video, audio) is not served for this model: text states only".into()));
    }
    let questions = parse_questions(obj.get("questions"))?;
    Ok((obj.get("state").unwrap_or(&Value::Null), questions))
}
