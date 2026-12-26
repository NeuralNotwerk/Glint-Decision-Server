//! From the logits at an answer slot to the answer the API returns
//! (`prompt.readouts`, `calibration.py`, `api.answer` in the release).

use crate::contract::Question;
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

/// The release's `calibration.json`: a temperature for option scores, by
/// question bucket, with a default.
#[derive(Debug, Clone)]
pub struct Calibration {
    pub default: f64,
    pub temperatures: HashMap<String, f64>,
}

impl Default for Calibration {
    fn default() -> Self {
        Calibration { default: 1.0, temperatures: HashMap::new() }
    }
}

/// The bucket a question's temperature is filed under.
pub fn bucket(q: &Question) -> String {
    let k = q.cardinality();
    match q {
        Question::Noul { .. } => "noul".into(),
        Question::Score { .. } => format!("score:{k}"),
        Question::Choice { .. } if k <= 3 => "choice:small".into(),
        Question::Choice { .. } if k <= 8 => "choice:mid".into(),
        Question::Choice { .. } if k <= 26 => "choice:large".into(),
        Question::Choice { .. } => "choice:inventory".into(),
    }
}

impl Calibration {
    pub fn load(path: &Path) -> Result<Calibration> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&serde_json::from_str(&text).with_context(|| path.display().to_string())?)
    }

    pub fn from_json(v: &Value) -> Result<Calibration> {
        let mut temperatures = HashMap::new();
        if let Some(m) = v["temperatures"].as_object() {
            for (k, t) in m {
                temperatures.insert(k.clone(), t.as_f64().with_context(|| format!("temperature {k} is not a number"))?);
            }
        }
        Ok(Calibration { default: v["default"].as_f64().unwrap_or(1.0), temperatures })
    }

    pub fn temperature(&self, q: &Question) -> f64 {
        self.temperatures.get(&bucket(q)).copied().unwrap_or(self.default)
    }
}

/// Option probabilities: each option's best form, divided by the
/// temperature, through a softmax over the options and nothing else.
///
/// The release takes log-probabilities over the whole vocabulary first; that
/// subtracts one constant from every option, which the softmax removes, so
/// the raw logits give the same numbers.
pub fn probabilities(groups: &[Vec<u32>], logit: impl Fn(u32) -> f32, temperature: f64) -> Vec<f64> {
    let scores: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().map(|t| logit(*t) as f64).fold(f64::NEG_INFINITY, f64::max) / temperature)
        .collect();
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

/// The first index holding the largest value (Python's `max(range(n), key=...)`).
fn argmax(p: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in p.iter().enumerate() {
        if *v > p[best] {
            best = i;
        }
    }
    best
}

/// A score's median level: the first whose cumulative probability reaches one half.
fn median_level(p: &[f64]) -> usize {
    let total: f64 = p.iter().sum();
    let total = if total == 0.0 { 1.0 } else { total };
    let mut mass = 0.0;
    for (i, v) in p.iter().enumerate() {
        mass += v / total;
        if mass >= 0.5 {
            return i;
        }
    }
    p.len() - 1
}

/// One question's answer object. Key order is the serving API's.
pub fn answer(q: &Question, p: &[f64]) -> Value {
    match q {
        Question::Noul { .. } => json!({"type": "noul", "noul": p[0]}),
        Question::Choice { criteria, .. } => {
            let best = argmax(p);
            let mut probs = Map::new();
            for ((name, _), v) in criteria.iter().zip(p) {
                probs.insert(name.clone(), json!(v));
            }
            json!({"type": "choice", "choice": criteria[best].0, "probabilities": probs, "confidence": p[best]})
        }
        Question::Score { criteria, .. } => {
            let mut probs = Map::new();
            let mut legend = Map::new();
            for (i, (text, v)) in criteria.iter().zip(p).enumerate() {
                probs.insert(i.to_string(), json!(v));
                legend.insert(i.to_string(), text.clone());
            }
            json!({"type": "score", "score": median_level(p) as f64, "legend": legend, "probabilities": probs, "confidence": p[argmax(p)]})
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noul() -> Question {
        Question::Noul { instructions: "q".into(), criteria: None }
    }
    fn choice(n: usize) -> Question {
        Question::Choice { instructions: "q".into(), criteria: (0..n).map(|i| (format!("o{i}"), None)).collect() }
    }

    #[test]
    fn buckets() {
        assert_eq!(bucket(&noul()), "noul");
        assert_eq!(bucket(&choice(3)), "choice:small");
        assert_eq!(bucket(&choice(4)), "choice:mid");
        assert_eq!(bucket(&choice(8)), "choice:mid");
        assert_eq!(bucket(&choice(9)), "choice:large");
        assert_eq!(bucket(&choice(27)), "choice:inventory");
        let s = Question::Score { instructions: "q".into(), criteria: vec!["a".into(), "b".into(), "c".into()] };
        assert_eq!(bucket(&s), "score:3");
    }

    #[test]
    fn temperature_by_bucket_with_default() {
        let c = Calibration::from_json(&json!({"default": 1.3, "temperatures": {"noul": 2.0}, "tables": {}})).unwrap();
        assert_eq!(c.temperature(&noul()), 2.0);
        assert_eq!(c.temperature(&choice(5)), 1.3);
        assert_eq!(Calibration::default().temperature(&noul()), 1.0);
    }

    #[test]
    fn best_form_then_temperature_then_softmax() {
        let logits = |t: u32| [2.0f32, 5.0, 1.0, 3.0][t as usize];
        // option 0 scores max(2, 5) = 5, option 1 max(1, 3) = 3
        let p = probabilities(&[vec![0, 1], vec![2, 3]], logits, 2.0);
        let want = 1.0 / (1.0 + (-1.0f64).exp()); // sigmoid((5 - 3) / 2)
        assert!((p[0] - want).abs() < 1e-12 && (p[0] + p[1] - 1.0).abs() < 1e-12);
        // a constant added to every logit (the vocabulary's log-sum-exp) changes nothing
        let shifted = probabilities(&[vec![0, 1], vec![2, 3]], |t| logits(t) - 7.5, 2.0);
        assert!((shifted[0] - p[0]).abs() < 1e-12);
    }

    #[test]
    fn answers_have_the_served_shape() {
        assert_eq!(answer(&noul(), &[0.25, 0.75]).to_string(), r#"{"type":"noul","noul":0.25}"#);
        let a = answer(&choice(3), &[0.2, 0.4, 0.4]);
        assert_eq!(a.to_string(), r#"{"type":"choice","choice":"o1","probabilities":{"o0":0.2,"o1":0.4,"o2":0.4},"confidence":0.4}"#);
        let s = Question::Score { instructions: "q".into(), criteria: vec!["low".into(), "mid".into(), "high".into()] };
        let a = answer(&s, &[0.3, 0.3, 0.4]);
        assert_eq!(
            a.to_string(),
            r#"{"type":"score","score":1.0,"legend":{"0":"low","1":"mid","2":"high"},"probabilities":{"0":0.3,"1":0.3,"2":0.4},"confidence":0.4}"#
        );
    }
}
