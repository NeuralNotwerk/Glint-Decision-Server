//! The `/v1/systemone` contract, the same for every model family: the
//! questions a caller may ask, and how a request is refused.
//!
//! Served question types: `noul`, `choice` (single), `score`. The typed
//! answers (text / number / date / box / boxes, multiple choice) and media are
//! refused.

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
    /// One of the named options (name, description). A family may use JSON
    /// descriptions; the existing text-only families store strings.
    Choice { instructions: String, criteria: Vec<(String, Option<Value>)> },
    /// An ordinal level, lowest first. Values are JSON so a family can retain
    /// structured legends; the existing text-only families store strings.
    Score { instructions: String, criteria: Vec<Value> },
}

impl Question {
    pub fn cardinality(&self) -> usize {
        match self {
            Question::Noul { .. } => 2,
            Question::Choice { criteria, .. } => criteria.len(),
            Question::Score { criteria, .. } => criteria.len(),
        }
    }
}

/// A caller's question in the API's JSON, or what to change.
pub fn parse_question(q: &Value) -> Result<Question, Invalid> {
    let Some(o) = q.as_object() else {
        return invalid(r#"a question is an object such as {"type": "noul", "instructions": "Is it urgent?"}"#);
    };
    let kind = match o.get("type") {
        Some(Value::String(s)) => s.as_str(),
        _ => return invalid(format!("\"type\" must be one of: {SERVED_TYPES}")),
    };
    match kind {
        "noul" | "choice" | "score" => {}
        "text" | "number" | "date" | "box" | "boxes" => {
            return invalid(format!("\"type\" {kind:?} is not served by gds; it serves: {SERVED_TYPES}"))
        }
        _ => return invalid(format!("\"type\" must be one of: {SERVED_TYPES}")),
    }
    let instructions = match o.get("instructions") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::Object(_)) => return invalid("spoken \"instructions\" (media) are not served by gds; send the question as text"),
        _ => return invalid("\"instructions\" must be the question as non-empty text"),
    };
    if o.get("multiple").is_some_and(|m| m.as_bool() != Some(false)) {
        return invalid("\"multiple\" (multiple choice) is not served by gds");
    }
    let criteria = o.get("criteria").filter(|c| !c.is_null());
    match kind {
        "noul" => match criteria {
            None => Ok(Question::Noul { instructions, criteria: None }),
            Some(Value::Object(m)) => Ok(Question::Noul { instructions, criteria: Some(m.clone()) }),
            Some(_) => invalid(r#"a noul's "criteria", when given, is {"true": "what yes means", "false": "what no means"}"#),
        },
        "score" => {
            let levels: Option<Vec<Value>> =
                criteria.and_then(Value::as_array).and_then(|a| a.iter().map(|v| v.as_str().map(|s| Value::String(s.to_string()))).collect());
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
                    Value::String(s) => options.push((name.clone(), Some(Value::String(s.clone())))),
                    _ => return invalid(format!("a choice option's description is text or null (option {name:?})")),
                }
            }
            Ok(Question::Choice { instructions, criteria: options })
        }
    }
}

/// A request's named questions, in the order given.
pub fn parse_questions(v: Option<&Value>) -> Result<Vec<(String, Question)>, Invalid> {
    let Some(m) = v.and_then(Value::as_object).filter(|m| !m.is_empty()) else {
        return invalid("\"questions\" must be a non-empty object");
    };
    m.iter()
        .map(|(name, q)| parse_question(q).map(|q| (name.clone(), q)).map_err(|e| Invalid(format!("questions.{name}: {}", e.0))))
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

/// The parts of a request body every family reads the same way: the state
/// and the questions. Media is not served.
pub fn parse_body(body: &Value) -> Result<(&Value, Named), Refusal> {
    let Some(obj) = body.as_object() else {
        return Err(Refusal::Invalid("the request body must be a JSON object with \"state\" and \"questions\"".into()));
    };
    match obj.get("media") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) if a.is_empty() => {}
        Some(_) => return Err(Refusal::Invalid("\"media\" is not served by gds: text states only".into())),
    }
    let questions = parse_questions(obj.get("questions"))?;
    Ok((obj.get("state").unwrap_or(&Value::Null), questions))
}
