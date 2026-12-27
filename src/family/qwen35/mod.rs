//! The Qwen3.5 text trunk, and what every family built on it shares.
//!
//! This is not a family: a family of this trunk brings its prompt, its
//! settings and how an answer follows from the logits, and says how it uses
//! the trunk in one [`graph::Use`]. The layer graph, the loading of a d1q
//! container, the three ways of driving a backend and the refusals are here,
//! once. `docs/qwen35.md` has the table of the families and what differs.

pub mod graph;
pub mod media;
pub mod tokenizer;
pub mod tower;

use anyhow::{bail, Result};

/// A question's option probabilities: the softmax of its logits over the
/// temperature. A logit that is not finite is an error, not an answer.
pub fn softmax(logits: &[f32], temperature: f64) -> Result<Vec<f64>> {
    if let Some(bad) = logits.iter().find(|v| !v.is_finite()) {
        bail!("the model gave a value that is not finite ({bad})");
    }
    let scores: Vec<f64> = logits.iter().map(|v| *v as f64 / temperature).collect();
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let total: f64 = e.iter().sum();
    Ok(e.iter().map(|v| v / total).collect())
}

#[cfg(test)]
mod tests {
    use super::softmax;

    #[test]
    fn softmax_over_a_temperature() {
        let p = softmax(&[1.0, 3.0], 2.0).unwrap();
        let yes = 1.0 / (1.0 + (-1.0f64).exp());
        assert!((p[1] - yes).abs() < 1e-12 && (p[0] + p[1] - 1.0).abs() < 1e-12);
        // a cold temperature neither overflows nor divides by nothing
        assert_eq!(softmax(&[-30.0, 30.0], 0.05).unwrap(), [0.0, 1.0]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(softmax(&[0.0, bad], 1.0).unwrap_err().to_string().contains("not finite"));
        }
    }
}
