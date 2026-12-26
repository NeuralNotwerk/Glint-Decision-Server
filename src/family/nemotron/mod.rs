//! The nemotron family: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
//! (OpenMDW-1.1), a decision model on a Ministral-3 trunk read both ways.
//!
//! - prompt: `prompt.rs`, token for token the release's. One sequence per
//!   question, the state repeated in front of each.
//! - graph: `graph.rs`. 34 pre-norm layers of attention without Q/K norms or
//!   a gate, where every token sees every token, and a SwiGLU feed-forward;
//!   rotary positions from a YaRN frequency table, queries scaled up with
//!   the position beyond token 16,384.
//! - read-out: the vocabulary head's logits of the options' codes ("A", "B",
//!   ...) at the last token, a softmax over the options.
//!
//! The release's other two attention layouts, which put every question of a
//! request in one pass (`state_sees_no_questions`, `state_sees_all_questions`),
//! change the answers and are refused; `docs/nemotron.md` says what they
//! would need.
//!
//! The release folder holds `tokenizer.json`, `tokenizer_config.json`,
//! `config.json`, `decision.json` and `decision_template.jinja`. A model file
//! carries the last three in its manifest (`arch`, `arch.decision`).

pub mod graph;
pub mod prompt;

use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use graph::{Model, Spec};
use prompt::{Encode, Prompt, Settings, TEMPLATE};
use serde_json::Value;
use std::sync::atomic::AtomicBool;
use tokenizers::{Model as _, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer as _};

pub struct Nemotron;

/// The decision settings: the manifest's `arch.decision`, else the release's `decision.json` and template.
fn settings(src: &Source, arch: &Value) -> Result<Settings> {
    let (d, template) = if arch["decision"].is_object() {
        (arch["decision"].clone(), arch["decision"]["template"].as_str().unwrap_or("").to_string())
    } else {
        let p = src.release.join("decision_template.jinja");
        (src.read("decision.json")?, std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)
    };
    if template.trim_end() != TEMPLATE.trim_end() {
        bail!("the model's decision template is not the one this family renders (decision_template.jinja of {})", "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16");
    }
    Settings::from_json(&d)
}

impl Family for Nemotron {
    fn name(&self) -> &'static str {
        "nemotron"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["ministral3"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(NemotronText::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = src.arch()?;
        settings(src, &arch)?;
        Ok(Box::new(NemotronModel { model: Model::load(dev, file, Spec::from_config(&arch)?, level)? }))
    }
}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    /// transformers' `_encode_without_added_tokens`: the pre-tokenizer and the model, without the added-token step.
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let mut pre = PreTokenizedString::from(text);
        if let Some(p) = self.0.get_pre_tokenizer() {
            p.pre_tokenize(&mut pre).map_err(|e| anyhow!("tokenizer: {e}"))?;
        }
        let mut ids = Vec::new();
        for (piece, _, _) in pre.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            ids.extend(self.0.get_model().tokenize(piece).map_err(|e| anyhow!("tokenizer: {e}"))?.iter().map(|t| t.id));
        }
        Ok(ids)
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

pub struct NemotronText {
    pub prompt: Prompt<HfTokenizer>,
    pub max_tokens: usize,
}

impl NemotronText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<NemotronText> {
        let arch = src.arch()?;
        Spec::from_config(&arch)?;
        let settings = settings(src, &arch)?;
        let path = src.release.join("tokenizer.json");
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        if tok.get_normalizer().is_some() {
            bail!("{}: a tokenizer with a normalizer is not supported by this family", path.display());
        }
        // what caller text may not write: the special tokens, and the added tokens the release names besides them
        let named = src.read("tokenizer_config.json")?;
        let named: Vec<&str> = named["chat_control_tokens"]
            .as_array()
            .ok_or_else(|| anyhow!("tokenizer_config.json: `chat_control_tokens` missing"))?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let control: Vec<String> =
            tok.get_added_tokens_decoder().into_values().filter(|t| t.special || named.contains(&t.content.as_str())).map(|t| t.content).collect();
        let prompt = Prompt::new(HfTokenizer(tok), settings, &control)?;
        if let Some(rows) = graph::head_tokens(&arch)? {
            if let Some(t) = prompt.code_tokens().iter().find(|t| !rows.contains(t)) {
                bail!("the model file holds no head row for token {t}, an option code of this tokenizer");
            }
        }
        Ok(NemotronText { prompt, max_tokens })
    }
}

impl Text for NemotronText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.settings)?;
        let (sequences, readouts) = self.prompt.sequences(&state, &asked, self.max_tokens)?;
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: asked.iter().map(|a| self.prompt.settings.temperature_of(&a.question)).collect(),
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            readouts,
            input_tokens: sequences.iter().map(|s| s.ids.len()).sum(),
            sequences,
            visuals: Vec::new(),
        })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
    }
}

pub struct NemotronModel {
    pub model: Model,
}

impl Loaded for NemotronModel {
    fn level(&self) -> Level {
        self.model.level
    }
    fn device(&self) -> &Device {
        &self.model.dev
    }
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        self.model.linear(name)
    }
    fn linear_names(&self) -> Vec<String> {
        self.model.linear_names()
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        for (k, seq) in prep.sequences.iter().enumerate() {
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let tokens: Vec<u32> = prep.readouts[k].iter().flatten().copied().collect();
            let reborrow: Option<Trace> = match trace.as_mut() {
                Some(t) => Some(&mut **t),
                None => None,
            };
            let logits = self.model.forward(&ids, seq.ends[0], &tokens, cancel, reborrow)?;
            out.push(probabilities_of(&logits, prep.temperatures[k], matches!(prep.questions[k].1, Question::Noul { .. }))?);
        }
        Ok(out)
    }
}

/// A softmax over the options. A noul's options are "false" then "true"; the answer reads the first as yes.
fn probabilities_of(logits: &[f32], temperature: f64, noul: bool) -> Result<Vec<f64>> {
    if let Some(v) = logits.iter().find(|v| !v.is_finite()) {
        bail!("the head gave a non-finite logit ({v})");
    }
    let scores: Vec<f64> = logits.iter().map(|v| *v as f64 / temperature).collect();
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let total: f64 = e.iter().sum();
    let mut p: Vec<f64> = e.iter().map(|v| v / total).collect();
    if noul {
        p.swap(0, 1);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::probabilities_of;

    #[test]
    fn softmax_over_the_options() {
        let p = probabilities_of(&[0.0, 2.0], 2.0, false).unwrap();
        assert!((p[1] / p[0] - 1f64.exp()).abs() < 1e-12 && (p[0] + p[1] - 1.0).abs() < 1e-12);
        let yes_first = probabilities_of(&[0.0, 2.0], 2.0, true).unwrap();
        assert_eq!(yes_first, [p[1], p[0]]);
        assert!(probabilities_of(&[0.0, f32::NAN], 1.0, false).unwrap_err().to_string().contains("non-finite"));
        assert!(probabilities_of(&[0.0, f32::INFINITY], 1.0, false).is_err());
    }
}
