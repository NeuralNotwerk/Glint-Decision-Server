//! The decider4b family: roudone/Decider-4B (Apache-2.0), a decision model
//! on the Qwen3.5-4B text trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's. No chat template:
//!   five delimiter tokens around the state, each question and each option.
//! - graph: the shared trunk (`family::qwen35`). 32 pre-norm layers; three of every four mix tokens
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
//! The family also serves jaredpalmer/kev's adapters on the Qwen3.5 bases
//! (kev-4b, kev-0.8b), the project Decider-4B's code comes from: the same
//! trunk, prompt layout and head, with kev's own request rules
//! (`prompt::Rules`), limits and temperature. Such a release is a LoRA and a
//! head; `calib/decider4b` merges the LoRA into the base's weights before
//! anything is quantized, so a model file never holds an adapter.
//!
//! The release folder holds `tokenizer/tokenizer.json`,
//! `backbone/config.json` and `model_manifest.json`. A model file carries
//! the architecture, the temperature and the request limits in its manifest
//! (`arch`), so only the tokenizer is read from the folder then.

pub mod prompt;

use super::qwen35::graph::{Model, ReadOut, Spec, Use};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::Refusal;
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{bail, Result};
use prompt::{Limits, Prompt, Rules};
use serde_json::Value;
use std::sync::atomic::AtomicBool;

pub struct Decider4b;

/// The trunk as this family uses it: causal, branched when it may be, read by a pointer head.
pub fn uses(branch: bool) -> Use {
    Use { who: "the decider4b family (Qwen3.5 trunk with a pointer head)", full_attention: false, branch, read: ReadOut::Pointer { norm: false }, taps: Vec::new() }
}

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

/// (temperature, request limits, request rules): `arch.decider` (of the manifest, or of the folder's
/// `config.json`), else the release's `model_manifest.json`.
fn settings(src: &Source, arch: &Value) -> Result<(f64, Limits, Rules)> {
    let d = &arch["decider"];
    let rules = match &d["request_rules"] {
        Value::Null => Rules::named(None)?,
        v => Rules::named(Some(v.as_str().unwrap_or("(not text)")))?,
    };
    let mut limits = Limits::of(rules);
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
    Ok((temperature, limits, rules))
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
        let (temperature, ..) = settings(src, &arch)?;
        let rows = std::env::var_os("GLINT_DECIDER4B_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        Ok(Box::new(DeciderModel { model: Model::load(dev, file, Spec::from_config(&arch)?, level, uses(!rows))?, temperature }))
    }
}

pub struct DeciderText {
    pub prompt: Prompt<Tokenizer>,
    pub temperature: f64,
    pub max_tokens: usize,
}

impl DeciderText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<DeciderText> {
        let arch = arch(src)?;
        Spec::from_config(&arch)?;
        let (temperature, limits, rules) = settings(src, &arch)?;
        let tok = Tokenizer::load(src.release, &["tokenizer/tokenizer.json", "tokenizer.json"])?;
        Ok(DeciderText { prompt: Prompt::new(tok, limits, rules)?, temperature, max_tokens })
    }
}

impl Text for DeciderText {
    fn repeated(&self, prep: &Prepared) -> usize {
        prep.sequences.iter().map(|s| s.state_len * s.ends.len().saturating_sub(1)).sum()
    }

    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.limits, self.prompt.rules)?;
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

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let [seq] = prep.sequences.as_slice() else {
            bail!("a decider4b request is one sequence, not {}", prep.sequences.len());
        };
        // per question: its decide row, then its option rows
        let read: Vec<Vec<usize>> = seq.ends.iter().zip(&prep.readouts).map(|(end, options)| std::iter::once(*end).chain(options.iter().map(|o| o[0] as usize)).collect()).collect();
        self.model
            .branches(seq, &read, None, None, cancel, trace)?
            .iter()
            .zip(&prep.questions)
            .zip(&prep.temperatures)
            .map(|((logits, (_, q)), t)| {
                let mut p = softmax(logits, *t)?;
                if matches!(q, crate::contract::Question::Noul { .. }) {
                    p.swap(0, 1); // the model's options are "no" then "yes"; the answer reads the first as yes
                }
                Ok(p)
            })
            .collect()
    }

    fn runs_together(&self) -> bool {
        self.model.runs_together()
    }

    /// Every question of every request as a chain of its own: its state, then the question.
    fn together(&self, requests: &[&Prepared], rows: usize, cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        if !self.model.runs_together() || requests.iter().any(|p| !p.visuals.is_empty()) {
            return None;
        }
        Some((|| {
            let mut chains = Vec::new();
            for prep in requests {
                let [seq] = prep.sequences.as_slice() else {
                    bail!("a decider4b request is one sequence, not {}", prep.sequences.len());
                };
                let read: Vec<Vec<usize>> = seq.ends.iter().zip(&prep.readouts).map(|(end, options)| std::iter::once(*end).chain(options.iter().map(|o| o[0] as usize)).collect()).collect();
                chains.extend(Model::unbranched(seq, &read)?);
            }
            let mut logits = self.model.chains(&chains, None, rows, cancel)?.into_iter();
            requests
                .iter()
                .map(|prep| {
                    prep.questions
                        .iter()
                        .zip(&prep.temperatures)
                        .map(|((_, q), t)| {
                            let mut p = softmax(&logits.next().ok_or_else(|| anyhow::anyhow!("a question without logits"))?, *t)?;
                            if matches!(q, crate::contract::Question::Noul { .. }) {
                                p.swap(0, 1); // as in `probabilities`
                            }
                            Ok(p)
                        })
                        .collect()
                })
                .collect()
        })())
    }
}
