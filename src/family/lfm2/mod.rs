//! The lfm2 family: LiquidAI's d1-3B (LFM Open License v1.0), a decision
//! model on the LFM2.5 trunk. Text only here; the release's picture tower
//! (SigLIP2) is not ported and media is refused.
//!
//! - prompt: `prompt.rs`, token for token the release's. The text of a
//!   question is d1's (`d1::prompt::Prompt`); the packing is a branched
//!   sequence, not a question set.
//! - graph: `graph.rs`. 30 pre-norm layers: gated causal short convolutions
//!   (three taps) and full causal attention without an output gate, each
//!   followed by a SwiGLU feed-forward.
//! - read-out: d1's. At each question's last token, the logits of the tokens
//!   that stand for each option, the best form of each, a softmax over the
//!   options. The release has no calibration, so the temperature is 1
//!   (a `calibration.json` in the release folder is read if there is one).
//!
//! One request is one branched sequence (the state once, every question
//! continuing from its end), as the release runs it, on a backend that takes
//! branches, and one causal row per question on one that does not.
//! `GLINT_LFM2_ROWS=1` forces the second.

pub mod graph;
pub mod prompt;

use super::d1::prompt::Prompt;
use super::d1::HfTokenizer;
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{parse_body, Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use crate::readout::{probabilities, Calibration};
use anyhow::{bail, Result};
use graph::{Model, Spec};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

pub struct Lfm2;

impl Family for Lfm2 {
    fn name(&self) -> &'static str {
        "lfm2"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["lfm2", "lfm2_vl"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(Lfm2Text::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        if src.vision.is_some() {
            bail!("--vision: the lfm2 family reads text only");
        }
        let rows = std::env::var_os("GLINT_LFM2_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        Ok(Box::new(Lfm2Model { model: Model::load(dev, file, Spec::from_config(&src.arch()?)?, level, !rows)? }))
    }
}

pub struct Lfm2Text {
    pub prompt: Prompt<HfTokenizer>,
    pub calibration: Calibration,
    pub max_tokens: usize,
}

impl Lfm2Text {
    /// From the architecture and the release folder: `tokenizer.json`,
    /// `tokenizer_config.json` (the text that opens a prompt), and
    /// `calibration.json` when there is one.
    pub fn load(src: &Source, max_tokens: usize) -> Result<Lfm2Text> {
        Spec::from_config(&src.arch()?)?;
        let tok = HfTokenizer::open(src.release)?;
        let tc = src.read("tokenizer_config.json")?;
        let bos = &tc["bos_token"];
        let bos = bos.as_str().or(bos["content"].as_str()).unwrap_or_default();
        let path = src.release.join("calibration.json");
        let calibration = if path.is_file() { Calibration::load(&path)? } else { Calibration::default() };
        // no special tokens are named: the release encodes the caller's text as it is.
        // Nothing between the assistant header and the answer; option codes A..Z, then 00..
        Ok(Lfm2Text { prompt: Prompt::new(tok, &[], bos, "", 1, 1)?, calibration, max_tokens })
    }
}

impl Text for Lfm2Text {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, questions) = parse_body(body)?;
        let qs: Vec<Question> = questions.iter().map(|(_, q)| q.clone()).collect();
        let sequence = prompt::pack(&self.prompt, state, &qs).map_err(Refusal::Failed)?;
        let readouts = qs.iter().map(|q| self.prompt.readout_groups(q)).collect::<Result<Vec<_>>>().map_err(Refusal::Failed)?;
        let n = sequence.ids.len();
        if n > self.max_tokens {
            return Err(Refusal::TooLong { tokens: n, limit: self.max_tokens });
        }
        Ok(Prepared {
            temperatures: qs.iter().map(|q| self.calibration.temperature(q)).collect(),
            questions,
            sequences: vec![sequence],
            readouts,
            slot_readouts: Vec::new(),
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

pub struct Lfm2Model {
    pub model: Model,
}

impl Loaded for Lfm2Model {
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
            bail!("an lfm2 request is one sequence, not {}", prep.sequences.len());
        };
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        // the tokens scored for some questions, each once
        let score = |questions: &[usize]| -> (Vec<i32>, HashMap<u32, usize>) {
            let (mut tokens, mut index) = (Vec::new(), HashMap::new());
            for t in questions.iter().flat_map(|q| prep.readouts[*q].iter().flatten()) {
                index.entry(*t).or_insert_with(|| {
                    tokens.push(*t as i32);
                    tokens.len() - 1
                });
            }
            (tokens, index)
        };
        let read = |q: usize, row: &[f32], index: &HashMap<u32, usize>| -> Result<Vec<f64>> {
            if row.iter().any(|v| !v.is_finite()) {
                bail!("the model gave a logit that is not finite");
            }
            Ok(probabilities(&prep.readouts[q], |t| row[index[&t]], prep.temperatures[q]))
        };
        let all: Vec<usize> = (0..seq.ends.len()).collect();
        if self.model.branched || seq.state_len == ids.len() {
            let (tokens, index) = score(&all);
            let slots: Vec<i32> = seq.ends.iter().map(|e| *e as i32).collect();
            let branches = (seq.state_len < ids.len()).then_some((seq.state_len, seq.group.as_slice()));
            let logits = self.model.forward(&ids, branches, &slots, &tokens, cancel, trace)?;
            return all.iter().map(|q| read(*q, &logits[q * tokens.len()..(q + 1) * tokens.len()], &index)).collect();
        }
        // one causal row per question: the state and then that question
        let mut out = Vec::with_capacity(all.len());
        let mut b0 = seq.state_len;
        for q in all {
            let b1 = seq.ends[q] + 1;
            let row: Vec<i32> = ids[..seq.state_len].iter().chain(&ids[b0..b1]).copied().collect();
            let (tokens, index) = score(&[q]);
            let reborrow: Option<Trace> = match trace.as_mut() {
                Some(t) => Some(&mut **t),
                None => None,
            };
            let logits = self.model.forward(&row, None, &[row.len() as i32 - 1], &tokens, cancel, reborrow)?;
            out.push(read(q, &logits, &index)?);
            b0 = b1;
        }
        Ok(out)
    }
}
