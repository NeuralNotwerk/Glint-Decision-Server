//! The decider4b family: roudone/Decider-4B (Apache-2.0), a decision model
//! on the Qwen3.5-4B text trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's. No chat template:
//!   five delimiter tokens around the state, each question and each option.
//! - graph: `graph.rs`. 32 pre-norm layers; three of every four mix tokens
//!   with a gated delta net (a recurrence along the sequence), the fourth
//!   with causal attention (partial rotary embedding, a per-element output
//!   gate); each is followed by a SwiGLU feed-forward.
//! - read-out: a pointer head. The hidden state at a question's decide token
//!   and at each option's closing token go through two small linears with
//!   bias; their dot products, over the temperature, through a softmax over
//!   the options. No vocabulary logits.
//!
//! One request is one branched sequence (the state once, every question
//! continuing from its end) on a backend that takes branches, and one causal
//! row per question, as the release runs it, on one that does not.
//! `GLINT_DECIDER4B_ROWS=1` forces the second.
//!
//! The release folder holds `tokenizer/tokenizer.json`,
//! `backbone/config.json` and `model_manifest.json`. A model file carries
//! the architecture, the temperature and the request limits in its manifest
//! (`arch`), so only the tokenizer is read from the folder then.

pub mod graph;
pub mod prompt;

use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::Refusal;
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Result};
use graph::{Model, Spec};
use prompt::{Encode, Limits, Prompt};
use serde_json::Value;
use std::sync::atomic::AtomicBool;

pub struct Decider4b;

/// The architecture: the manifest's `arch`, else the release's `backbone/config.json` (or `config.json`).
fn arch(src: &Source) -> Result<Value> {
    if let Some(a) = src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        return Ok(a);
    }
    if src.release.join("backbone/config.json").is_file() {
        src.read("backbone/config.json")
    } else {
        src.read("config.json")
    }
}

/// (temperature, request limits): the manifest's `arch.decider`, else the release's `model_manifest.json`.
fn settings(src: &Source, arch: &Value) -> Result<(f64, Limits)> {
    let d = &arch["decider"];
    let mut limits = Limits::default();
    let mut temperature = d["temperature"].as_f64();
    if d.is_object() {
        let n = |k: &str, default: usize| d[k].as_u64().map_or(default, |v| v as usize);
        limits = Limits {
            state: n("max_state_tokens", limits.state),
            row: n("max_row_tokens", limits.row),
            expanded: n("max_expanded_tokens", limits.expanded),
            questions: n("max_questions", limits.questions),
        };
        if d["option_isolation"].as_bool() == Some(true) {
            bail!("the model was trained with option isolation; this gds serves the plain branch layout only");
        }
    } else if src.release.join("model_manifest.json").is_file() {
        let m = src.read("model_manifest.json")?;
        if m["option_isolation"].as_bool() == Some(true) {
            bail!("model_manifest.json: option isolation is not served");
        }
        temperature = m["temperature"].as_f64();
    }
    let temperature = temperature.unwrap_or(1.0);
    if !(temperature.is_finite() && temperature > 0.0) {
        bail!("the model's temperature must be finite and greater than zero, not {temperature}");
    }
    Ok((temperature, limits))
}

impl Family for Decider4b {
    fn name(&self) -> &'static str {
        "decider4b"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5_text"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(DeciderText::load(src, max_tokens)?))
    }
    /// Two correct runs of this family's plain 8-bit file (CPU backend, the
    /// Python simulation, and the GPU backends in float16 or float32) differ
    /// over 204 real requests by mean 0.024 to 0.026, 99th percentile 0.10,
    /// largest 0.13 to 0.17, and 2.8 to 4.1% of decisions: the file's own
    /// distance from the float model, twice over, since the rounding inside
    /// two passes of this 32-layer trunk is independent after a few layers.
    /// Float16 and float32 backends show the same figures, so one hold serves
    /// both, at about twice a correct run as for d1.
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.045, p99: 0.18, max: 0.30, flips: 0.07 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = arch(src)?;
        let (temperature, _) = settings(src, &arch)?;
        let rows = std::env::var_os("GLINT_DECIDER4B_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        Ok(Box::new(DeciderModel { model: Model::load(dev, file, Spec::from_config(&arch)?, level, !rows)?, temperature }))
    }
}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl HfTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<HfTokenizer> {
        let mut tok = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(HfTokenizer(tok))
    }

    /// The split transformers 5 gives every `Qwen2Tokenizer`, whatever the file
    /// says: its pattern has no `\p{M}`, and some releases' files do, which
    /// tokenizes combining marks (Hindi, Thai, ...) otherwise. For a family
    /// whose release runs on transformers 5.
    pub fn split_as_transformers_5(mut self) -> Result<HfTokenizer> {
        const SPLIT: &str = r#"{"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}"#;
        let split: tokenizers::PreTokenizerWrapper = serde_json::from_str(SPLIT)?;
        self.0.with_pre_tokenizer(Some(split));
        Ok(self)
    }
}

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

pub struct DeciderText {
    pub prompt: Prompt<HfTokenizer>,
    pub temperature: f64,
    pub max_tokens: usize,
}

impl DeciderText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<DeciderText> {
        let arch = arch(src)?;
        Spec::from_config(&arch)?;
        let (temperature, limits) = settings(src, &arch)?;
        let path = [src.release.join("tokenizer/tokenizer.json"), src.release.join("tokenizer.json")]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| anyhow!("no tokenizer/tokenizer.json or tokenizer.json in {}", src.release.display()))?;
        Ok(DeciderText { prompt: Prompt::new(HfTokenizer::from_file(&path)?, limits)?, temperature, max_tokens })
    }
}

impl Text for DeciderText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.limits)?;
        let packed = self.prompt.pack(&state, &asked)?;
        let n = packed.sequence.ids.len();
        if n > self.max_tokens {
            return Err(Refusal::TooLong { tokens: n, limit: self.max_tokens });
        }
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: vec![self.temperature; asked.len()],
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            readouts: packed.options.iter().map(|o| o.iter().map(|p| vec![*p]).collect()).collect(),
            sequences: vec![packed.sequence],
            input_tokens: n,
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

pub struct DeciderModel {
    pub model: Model,
    pub temperature: f64,
}

impl Loaded for DeciderModel {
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
        let [seq] = prep.sequences.as_slice() else {
            bail!("a decider4b request is one sequence, not {}", prep.sequences.len());
        };
        let n = seq.ends.len();
        // per question: its decide row, then its option rows
        let read = |k: usize| -> Vec<usize> { std::iter::once(seq.ends[k]).chain(prep.readouts[k].iter().map(|o| o[0] as usize)).collect() };
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let mut logits: Vec<Vec<f32>> = Vec::with_capacity(n);
        if self.model.branched {
            let rows: Vec<i32> = (0..n).flat_map(read).map(|r| r as i32).collect();
            let counts: Vec<u32> = (0..n).map(|k| prep.readouts[k].len() as u32 + 1).collect();
            let all = self.model.forward(&ids, Some((seq.state_len, &seq.group)), &rows, &counts, cancel, trace)?;
            let mut at = 0;
            for c in &counts {
                logits.push(all[at..at + *c as usize - 1].to_vec());
                at += *c as usize - 1;
            }
        } else {
            // the release's way: one causal row per question, the state and then that question
            let mut b0 = seq.state_len;
            for k in 0..n {
                let b1 = seq.ends[k] + 1;
                let row: Vec<i32> = ids[..seq.state_len].iter().chain(&ids[b0..b1]).copied().collect();
                let rows: Vec<i32> = read(k).into_iter().map(|r| (r - b0 + seq.state_len) as i32).collect();
                let reborrow: Option<Trace> = match trace.as_mut() {
                    Some(t) => Some(&mut **t),
                    None => None,
                };
                logits.push(self.model.forward(&row, None, &rows, &[rows.len() as u32], cancel, reborrow)?);
                b0 = b1;
            }
        }
        Ok(logits
            .iter()
            .zip(&prep.questions)
            .zip(&prep.temperatures)
            .map(|((l, (_, q)), t)| {
                let scores: Vec<f64> = l.iter().map(|v| *v as f64 / t).collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let total: f64 = e.iter().sum();
                let mut p: Vec<f64> = e.iter().map(|v| v / total).collect();
                if matches!(q, crate::contract::Question::Noul { .. }) {
                    p.swap(0, 1); // the model's options are "no" then "yes"; the answer reads the first as yes
                }
                p
            })
            .collect())
    }
}
