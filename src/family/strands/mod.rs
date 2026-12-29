//! The strands family: Strands Decider releases (strands-labs, Apache-2.0)
//! on a Qwen3.5 text trunk with a pointer head, first
//! StrandsAgents/strands-decider-2B-hobson-v21.
//!
//! - prompt: `prompt.rs`, token for token the release's. No chat template
//!   and no delimiter tokens: plain text tags around the state and each
//!   question, options as numbered lines.
//! - graph: the shared trunk (`family::qwen35`; 24 layers of width 2048 for
//!   the 2B), and decider4b's head with a layer norm in front of its two
//!   linears.
//! - read-out: softmax of the pointer logits over the temperature fitted for
//!   the question's type.
//!
//! A release is a LoRA adapter and a head; the adapter is merged into its
//! base model when a model file is made (`calib/strands`), so a model file
//! needs neither the base nor the adapter.
//!
//! One request is one branched sequence on a backend that takes branches,
//! and one causal row per question on one that does not.
//! `GLINT_STRANDS_ROWS=1` forces the second.
//!
//! The release folder holds `tokenizer.json` and
//! `strands_decider_config.json` (`hobson_config.json` in older ones). A
//! model file carries the architecture (`arch`) and the settings
//! (`arch.strands`) in its manifest, so only the tokenizer is read from the
//! folder then. The Gemma 4 releases of the same name are another trunk and,
//! from v2, another head; they are not served here.

pub mod prompt;

use super::qwen35::graph::{Model, ReadOut, Spec, Use};
use super::qwen35::media::{Reader, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::vision::{Bounds, Fit};
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::media::decode::{Alpha, Look};
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use prompt::{EncodeSpans, Span};
use serde_json::Value;
use std::sync::atomic::AtomicBool;

pub struct Strands;

/// What the release's own configuration says beside the architecture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Most tokens of the state and one question together.
    pub max_length: usize,
    pub noul: f64,
    pub choice: f64,
    pub score: f64,
}

impl Settings {
    /// From `strands_decider_config.json`, or the same fields under a manifest's `arch.strands`.
    pub fn from_config(c: &Value) -> Result<Settings> {
        match c.get("head_type") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s == "pointer" => {}
            Some(h) => bail!("head_type {h}: the strands family reads a pointer head only"),
        }
        let max_length = c["max_length"].as_u64().filter(|n| *n > 0).ok_or_else(|| anyhow!("no \"max_length\""))? as usize;
        let number = |v: &Value, name: &str| match v {
            Value::Null => Ok(None),
            v => v.as_f64().filter(|t| t.is_finite()).map(Some).ok_or_else(|| anyhow!("{name} is not a finite number: {v}")),
        };
        // the release's own default is 1, and its floor 1e-6
        let fallback = number(&c["temperature"], "temperature")?.unwrap_or(1.0);
        let of = |kind: &str| Ok::<f64, anyhow::Error>(number(&c["temperature_by_kind"][kind], kind)?.unwrap_or(fallback).max(1e-6));
        Ok(Settings { max_length, noul: of("noul")?, choice: of("choice")?, score: of("score")? })
    }

    fn load(src: &Source) -> Result<Settings> {
        if let Some(a) = src.manifest.and_then(|m| m.arch.as_ref()).filter(|a| a["strands"].is_object()) {
            return Settings::from_config(&a["strands"]).context("the manifest's arch.strands");
        }
        for name in ["strands_decider_config.json", "hobson_config.json"] {
            if src.release.join(name).is_file() {
                return Settings::from_config(&src.read(name)?).with_context(|| name.to_string());
            }
        }
        bail!("no strands_decider_config.json or hobson_config.json in {}", src.release.display())
    }

    fn temperature(&self, q: &Question) -> f64 {
        match q {
            Question::Noul { .. } => self.noul,
            Question::Score { .. } => self.score,
            _ => self.choice,
        }
    }
}

/// `VisionEngineConfig`: a picture's longer side after the release's own resize, and the most pictures a request.
const LONG_SIDE: usize = 448;
const PICTURES: usize = 4;

/// The trunk as this family uses it: causal, branched when it may be, read by a pointer head behind a layer norm.
pub fn uses(branch: bool) -> Use {
    Use { who: "the strands family (Qwen3.5 trunk with a layer norm and a pointer head)", full_attention: false, branch, read: ReadOut::Pointer { norm: true }, taps: Vec::new() }
}

impl Family for Strands {
    fn name(&self) -> &'static str {
        "strands"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5_text"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(StrandsText::load(src, max_tokens)?))
    }
    /// Twice the largest distance between two correct runs of hobson-v21's 8-bit file: seven runs (the CPU and three
    /// cards under every backend), 699 answers; mean 0.0056, 99th percentile 0.026, largest 0.053, 1.4% of decisions.
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.012, p99: 0.055, max: 0.11, flips: 0.03 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = src.manifest.and_then(|m| m.arch.as_ref()).ok_or_else(|| anyhow!("a strands model file carries its architecture in its manifest (`arch`)"))?;
        let rows = std::env::var_os("GLINT_STRANDS_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        let model = Model::load(dev, file, Spec::from_config(arch)?, level, uses(!rows))?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(StrandsModel { model, sight }))
    }
}

impl EncodeSpans for Tokenizer {
    fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<Span>)> {
        let enc = self.0.encode_char_offsets(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }
}

pub struct StrandsText {
    tok: Tokenizer,
    settings: Settings,
    max_tokens: usize,
    reader: Reader,
}

impl StrandsText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<StrandsText> {
        let settings = Settings::load(src)?;
        // the release's file asks for padding and truncation; its own code turns both off (`fit_window`), as this does
        let tok = Tokenizer::load(src.release, &["tokenizer.json"])?;
        // the state is encoded with special tokens and the questions without: the same thing
        // as long as the tokenizer adds none
        let ids = |special: bool| tok.0.encode("x", special).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow!("tokenizer: {e}"));
        if ids(true)? != ids(false)? {
            bail!("the tokenizer adds special tokens, which this family does not place");
        }
        let bounds = Bounds { fit: Fit::Pillow { long_side: LONG_SIDE }, ..Bounds::QWEN35 };
        let reader = Reader::new(&tok, bounds, false, Some(PICTURES))?.opened(Look { upright: true, alpha: Alpha::Channel });
        Ok(StrandsText { tok, settings, max_tokens, reader })
    }
}

impl Text for StrandsText {
    fn repeated(&self, prep: &Prepared) -> usize {
        prep.sequences.iter().map(|s| s.state_len * s.ends.len().saturating_sub(1)).sum()
    }

    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body)?;
        let (shown, visuals): (Vec<_>, Vec<_>) = self.reader.read(&self.tok, crate::contract::body_object(body)?)?.into_iter().map(|s| (s.ids, s.visual)).unzip();
        let packed = prompt::pack(&self.tok, &state, &shown, &asked, self.settings.max_length, self.max_tokens)?;
        self.reader.only_ours(&packed.sequences, &visuals)?;
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: asked.iter().map(|a| self.settings.temperature(&a.question)).collect(),
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            readouts: packed.options.iter().map(|o| o.iter().map(|p| vec![*p]).collect()).collect(),
            input_tokens: packed.sequences.iter().map(|s| s.ids.len()).sum(),
            sequences: packed.sequences,
            visuals,
        })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
        self.reader.limit_rows(n);
    }
    fn media(&mut self, limits: crate::media::Limits) {
        self.reader.set(limits);
    }
    fn capabilities(&self) -> Value {
        serde_json::json!({"question_types": ["noul", "choice", "score"], "max_tokens": self.max_tokens, "media": self.reader.capabilities()})
    }
}

pub struct StrandsModel {
    pub model: Model,
    sight: Sight,
}

impl Loaded for StrandsModel {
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
    fn takes_media(&self) -> Result<(), String> {
        self.sight.takes_media()
    }
    fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        self.sight.values(prep, cancel)
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        let features = self.sight.features(prep, cancel)?;
        for seq in &prep.sequences {
            let placed = self.sight.place(features.as_ref(), prep, &seq.ids)?;
            // per question: its last row, then its options' rows
            let options = &prep.readouts[seq.first..seq.first + seq.ends.len()];
            let read: Vec<Vec<usize>> = seq.ends.iter().zip(options).map(|(end, o)| std::iter::once(*end).chain(o.iter().map(|o| o[0] as usize)).collect()).collect();
            for logits in self.model.branches(seq, &read, None, placed.as_ref(), cancel, trace.as_mut().map(|t| &mut **t as Trace))? {
                let k = out.len();
                let mut p = softmax(&logits, prep.temperatures[k])?;
                if matches!(prep.questions[k].1, Question::Noul { .. }) {
                    p.swap(0, 1); // the model's options are "false" then "true"; the answer reads the first as yes
                }
                out.push(p);
            }
        }
        Ok(out)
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
                for seq in &prep.sequences {
                    let options = &prep.readouts[seq.first..seq.first + seq.ends.len()];
                    let read: Vec<Vec<usize>> = seq.ends.iter().zip(options).map(|(end, o)| std::iter::once(*end).chain(o.iter().map(|o| o[0] as usize)).collect()).collect();
                    chains.extend(Model::unbranched(seq, &read)?);
                }
            }
            let mut logits = self.model.chains(&chains, None, rows, cancel)?.into_iter();
            requests
                .iter()
                .map(|prep| {
                    let mut out = Vec::with_capacity(prep.questions.len());
                    for (k, (_, q)) in prep.questions.iter().enumerate() {
                        let mut p = softmax(&logits.next().ok_or_else(|| anyhow!("a question without logits"))?, prep.temperatures[k])?;
                        if matches!(q, Question::Noul { .. }) {
                            p.swap(0, 1); // as in `probabilities`
                        }
                        out.push(p);
                    }
                    Ok(out)
                })
                .collect()
        })())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn settings_are_the_releases() {
        let s = Settings::from_config(&json!({"max_length": 4096, "temperature": 0.9, "temperature_by_kind": {"noul": 0.8, "score": 1.25}, "head_type": "pointer"})).unwrap();
        assert_eq!(s, Settings { max_length: 4096, noul: 0.8, choice: 0.9, score: 1.25 });
        assert_eq!(Settings::from_config(&json!({"max_length": 8})).unwrap().noul, 1.0);
        assert!(Settings::from_config(&json!({"max_length": 8, "head_type": "token_readout"})).is_err());
        assert!(Settings::from_config(&json!({"max_length": 8, "temperature": "hot"})).is_err());
        assert!(Settings::from_config(&json!({})).is_err());
    }
}
