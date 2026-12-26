//! The strands family: Strands Decider releases (strands-labs, Apache-2.0)
//! on a Qwen3.5 text trunk with a pointer head, first
//! StrandsAgents/strands-decider-2B-hobson-v21.
//!
//! - prompt: `prompt.rs`, token for token the release's. No chat template
//!   and no delimiter tokens: plain text tags around the state and each
//!   question, options as numbered lines.
//! - graph: `decider4b::graph`, unchanged: the same trunk at another width
//!   and depth (24 layers of width 2048 for the 2B), and the same head with
//!   a layer norm in front of its two linears.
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

use super::decider4b::graph::{Model, Spec};
use super::decider4b::softmax;
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use prompt::Encode;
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
    /// PROVISIONAL: decider4b's figures, whose trunk is the same with 32
    /// layers for this one's 24. To be replaced by twice the distance between
    /// two correct runs once the real 8-bit file exists.
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.045, p99: 0.18, max: 0.30, flips: 0.07 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = src.manifest.and_then(|m| m.arch.as_ref()).ok_or_else(|| anyhow!("a strands model file carries its architecture in its manifest (`arch`)"))?;
        // a head without its layer norm loads as decider4b's and answers wrongly
        for name in ["float.pointer.norm.weight", "float.pointer.norm.bias"] {
            if !file.has(name) {
                bail!("a strands model file has `{name}`; this one does not");
            }
        }
        let rows = std::env::var_os("GLINT_STRANDS_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        Ok(Box::new(StrandsModel { model: Model::load(dev, file, Spec::from_config(arch)?, level, !rows)? }))
    }
}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let enc = self.0.encode_char_offsets(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }
}

pub struct StrandsText {
    tok: HfTokenizer,
    settings: Settings,
    max_tokens: usize,
}

impl StrandsText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<StrandsText> {
        let settings = Settings::load(src)?;
        let path = src.release.join("tokenizer.json");
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // the release's file asks for both; its own code turns both off (`fit_window`)
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        // the state is encoded with special tokens and the questions without: the same thing
        // as long as the tokenizer adds none
        let ids = |special: bool| tok.encode("x", special).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow!("tokenizer: {e}"));
        if ids(true)? != ids(false)? {
            bail!("{}: the tokenizer adds special tokens, which this family does not place", path.display());
        }
        Ok(StrandsText { tok: HfTokenizer(tok), settings, max_tokens })
    }
}

impl Text for StrandsText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body)?;
        let packed = prompt::pack(&self.tok, &state, &asked, self.settings.max_length, self.max_tokens)?;
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: asked.iter().map(|a| self.settings.temperature(&a.question)).collect(),
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            readouts: packed.options.iter().map(|o| o.iter().map(|p| vec![*p]).collect()).collect(),
            input_tokens: packed.sequences.iter().map(|s| s.ids.len()).sum(),
            sequences: packed.sequences,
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

pub struct StrandsModel {
    pub model: Model,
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

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        for seq in &prep.sequences {
            let options = &prep.readouts[seq.first..seq.first + seq.ends.len()];
            let reborrow: Option<Trace> = match trace.as_mut() {
                Some(t) => Some(&mut **t),
                None => None,
            };
            for logits in self.model.sequence_logits(seq, options, cancel, reborrow)? {
                let k = out.len();
                if logits.iter().any(|v| !v.is_finite()) {
                    bail!("questions.{}: the model gave a value that is not finite", prep.questions[k].0);
                }
                let mut p = softmax(&logits, prep.temperatures[k]);
                if matches!(prep.questions[k].1, Question::Noul { .. }) {
                    p.swap(0, 1); // the model's options are "false" then "true"; the answer reads the first as yes
                }
                out.push(p);
            }
        }
        Ok(out)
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
