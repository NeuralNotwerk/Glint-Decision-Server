//! SenseNova-Decision-4B: structured text requests, a Qwen3.5 trunk with
//! non-causal full attention and causal gated-delta-net recurrence, and a
//! separate 255-row classification head.

pub mod graph;
pub mod prompt;

use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, Result};
use graph::{Model, Spec};
use prompt::{Encode, Prompt};
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;

pub struct SenseNova;

fn release_config(src: &Source) -> Result<Value> {
    if let Some(a) = src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        return Ok(a);
    }
    src.read("sensenova_decision/config.json")
}

impl Family for SenseNova {
    fn name(&self) -> &'static str { "sensenova" }
    fn architectures(&self) -> &'static [&'static str] { &["sensenova_decision"] }

    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(SenseNovaText::load(src, max_tokens)?))
    }

    /// Two correct runs of the 8-bit file (any two of the CPU backend and the six
    /// backend and card pairs, 106 held-out requests) sit up to mean 0.014, 99th
    /// percentile 0.096, largest 0.16 apart, with up to 3.0% of decisions changed,
    /// whatever their float width; each is about 0.010 from the float32 model.
    /// The holds are twice that distance (`docs/sensenova.md`, "Results").
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.03, p99: 0.19, max: 0.32, flips: 0.07 }
    }

    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let config = release_config(src)?;
        let spec = Spec::from_config(&config)?;
        Ok(Box::new(SenseNovaModel { model: Model::load(dev, file, spec, level)? }))
    }

}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn token_id(&self, token: &str) -> Option<u32> { self.0.token_to_id(token) }
}

pub struct SenseNovaText {
    pub prompt: Prompt<HfTokenizer>,
    pub max_tokens: usize,
}

impl SenseNovaText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<SenseNovaText> {
        let config = release_config(src)?;
        let path = [src.release.join("native/tokenizer.json"), src.release.join("tokenizer.json")]
            .into_iter().find(|p| p.is_file())
            .ok_or_else(|| anyhow!("no native/tokenizer.json or tokenizer.json in the release"))?;
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        // The release's processor adds these after loading the native tokenizer.
        let audio = ["<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"];
        for token in audio {
            tok.add_special_tokens(&[tokenizers::AddedToken::from(token, true)]);
        }
        for token in prompt::MARKERS {
            tok.add_special_tokens(&[tokenizers::AddedToken::from(token, true)]);
        }
        let ids = config["head"]["source_choice_ids"].as_array().ok_or_else(|| anyhow!("release config has no source_choice_ids"))?
            .iter().map(|v| v.as_u64().map(|x| x as u32).ok_or_else(|| anyhow!("invalid source choice id"))).collect::<Result<Vec<_>>>()?;
        let codes = config["codes"].as_array().ok_or_else(|| anyhow!("release config has no codes"))?;
        if codes.len() != ids.len() || ids.iter().collect::<std::collections::HashSet<_>>().len() != ids.len() {
            return Err(anyhow!("the release codebook and source_choice_ids must have the same unique length"));
        }
        for (code, id) in codes.iter().zip(&ids) {
            let code = code.as_str().ok_or_else(|| anyhow!("invalid release code"))?;
            if tok.token_to_id(code) != Some(*id) || tok.encode(code, false).map_err(|e| anyhow!("tokenizer: {e}"))?.get_ids() != &[*id] {
                return Err(anyhow!("release codebook does not match the tokenizer at {code:?}"));
            }
        }
        let prompt = Prompt::new(HfTokenizer(tok), &ids, max_tokens)?;
        Ok(SenseNovaText { prompt, max_tokens })
    }
}

impl Text for SenseNovaText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let asked = prompt::parse(body)?;
        let state = body.get("state").unwrap_or(&Value::Null);
        let packed = self.prompt.pack(state, &asked)?;
        let n = asked.len();
        let questions = asked.into_iter().map(|a| (a.name, a.question)).collect();
        Ok(Prepared {
            questions,
            sequences: packed.sequences,
            readouts: packed.readouts,
            slot_readouts: Vec::new(),
            temperatures: vec![1.0; n],
            input_tokens: packed.input_tokens,
            visuals: Vec::new(),
        })
    }
    fn max_tokens(&self) -> usize { self.max_tokens }
    fn limit_tokens(&mut self, n: usize) { self.max_tokens = self.max_tokens.min(n); }
    fn answer(&self, q: &Question, p: &[f64]) -> Value {
        let n = p.len();
        let mut best = 0;
        for i in 1..n {
            if p[i] > p[best] { best = i; }
        }
        match q {
            Question::Noul { .. } => {
                let true_index = match q {
                    Question::Noul { criteria: Some(c), .. } => c.keys().position(|k| k == "true").unwrap_or(1),
                    _ => 1,
                };
                json!({"type": "noul", "noul": p[true_index]})
            }
            Question::Choice { criteria, .. } => {
                let confidence = if n == 1 { 1.0 } else { ((n as f64 * p[best] - 1.0) / (n as f64 - 1.0)).max(0.0) };
                let mut probabilities = Map::new();
                for ((name, _), probability) in criteria.iter().zip(p) {
                    probabilities.insert(name.clone(), json!(probability));
                }
                json!({"type": "choice", "choice": criteria[best].0, "probabilities": probabilities, "confidence": confidence})
            }
            Question::Score { criteria, .. } => {
                let score: f64 = crate::readout::fsum(p.iter().enumerate().map(|(i, probability)| i as f64 * probability));
                let center = best as f64;
                let distance: f64 = crate::readout::fsum(p.iter().enumerate().map(|(i, probability)| probability * (i as f64 - center).abs()));
                let midpoint = (n - 1) as f64 / 2.0;
                let uniform: f64 = crate::readout::fsum((0..n).map(|i| (i as f64 - midpoint).abs())) / n as f64;
                let confidence = if n == 1 { 1.0 } else { (1.0 - distance / uniform).max(0.0) };
                let mut probabilities = Map::new();
                let mut legend = Map::new();
                for (i, (level, probability)) in criteria.iter().zip(p).enumerate() {
                    probabilities.insert(i.to_string(), json!(probability));
                    let value = serde_json::from_str(level).unwrap_or_else(|_| Value::String(level.clone()));
                    legend.insert(i.to_string(), value);
                }
                json!({"type": "score", "score": score, "legend": legend, "probabilities": probabilities, "confidence": confidence})
            }
            _ => crate::readout::answer(q, p),
        }
    }
}

pub struct SenseNovaModel { pub model: Model }

impl Loaded for SenseNovaModel {
    fn level(&self) -> Level { self.model.level() }
    fn device(&self) -> &Device { self.model.device() }
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> { self.model.linear(name) }
    fn linear_names(&self) -> Vec<String> { self.model.linear_names() }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        for (k, seq) in prep.sequences.iter().enumerate() {
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let slots = [seq.ends[0] as i32];
            let tokens: Vec<i32> = prep.readouts[k].iter().flatten().map(|id| *id as i32).collect();
            let reborrow: Option<Trace> = match trace.as_mut() { Some(t) => Some(&mut **t), None => None };
            let logits = self.model.forward(&ids, &slots, &tokens, cancel, reborrow)?;
            out.push(probabilities_of(&logits, &prep.readouts[k])?);
        }
        Ok(out)
    }
}

/// The release slices the head logits to the question's options, refuses
/// non-finite values ("Non-finite classification logits"), then takes the
/// softmax. `logits[i]` belongs to the i-th head row of the flattened groups.
fn probabilities_of(logits: &[f32], groups: &[Vec<u32>]) -> Result<Vec<f64>> {
    let n: usize = groups.iter().map(Vec::len).sum();
    if logits.len() < n { return Err(anyhow!("the head returned {} logits for {n} options", logits.len())); }
    if logits[..n].iter().any(|v| !v.is_finite()) { return Err(anyhow!("non-finite classification logits")); }
    let mut at = 0;
    let selected: Vec<f64> = groups.iter().map(|group| {
        let best = logits[at..at + group.len()].iter().map(|v| *v as f64).fold(f64::NEG_INFINITY, f64::max);
        at += group.len();
        best
    }).collect();
    let max = selected.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = selected.iter().map(|v| (v - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    Ok(exps.iter().map(|v| v / total).collect())
}

#[cfg(test)]
mod tests {
    use super::probabilities_of;

    #[test]
    fn softmax_over_the_options_and_no_non_finite_logits() {
        let p = probabilities_of(&[0.0, 0.0, 9.0], &[vec![0], vec![1]]).unwrap();
        assert_eq!(p, vec![0.5, 0.5]);
        let p = probabilities_of(&[1.0, 2.0, 3.0], &[vec![0], vec![1], vec![2]]).unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12 && p[2] > p[1] && p[1] > p[0]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = probabilities_of(&[0.0, bad], &[vec![0], vec![1]]).unwrap_err();
            assert!(e.to_string().contains("non-finite"), "{e}");
        }
        // a non-finite value beyond the options asked for is not read, as in the release
        assert!(probabilities_of(&[0.0, 1.0, f32::NAN], &[vec![0], vec![1]]).is_ok());
        assert!(probabilities_of(&[0.0], &[vec![0], vec![1]]).is_err());
    }
}
