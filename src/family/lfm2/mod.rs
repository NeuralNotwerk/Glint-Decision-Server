//! The lfm2 family: LiquidAI's d1-3B (LFM Open License v1.0), a decision
//! model on the LFM2.5 trunk, with pictures.
//!
//! - pictures: `picture.rs` (the release's tiles, thumbnail and markup, which
//!   heads the user turn) and `tower.rs` (SigLIP2 and the projector, from the
//!   vision file given with `--vision` or a section of the model file). The
//!   trunk takes them by position like any other token.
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
pub mod picture;
pub mod prompt;
pub mod tower;

use super::d1::prompt::{Encode, Prompt};
use super::d1::HfTokenizer;
use super::qwen35::media::{described, has_section, same_release};
use super::{load, Family, Loaded, Prepared, Source, Text, Visual};
use crate::backend::{Buffer, Device, Quant, Weight};
use crate::contract::{body_object, parse_questions, Question, Refusal};
use crate::d1q::SafeTensors;
use crate::media::{self, decode::Look};
use crate::model::{Level, LinearRef, Trace};
use crate::readout::{probabilities, Calibration};
use anyhow::{anyhow, bail, Result};
use graph::{Model, Spec};
use serde_json::{json, Map, Value};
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
        let rows = std::env::var_os("GLINT_LFM2_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        let arch = src.arch()?;
        let model = Model::load(dev, file, Spec::from_config(&arch)?, level, !rows)?;
        let tower = match tower::TowerSpec::from_config(&arch)? {
            None if src.vision.is_some() => bail!("--vision: this model has no vision tower"),
            None => Err("this model has no vision tower".to_string()),
            Some(spec) => load::section(file, src.vision, "vision", has_section, |st| same_release(&described(st)?, src), |st| tower::Tower::load(dev, st, spec))?,
        };
        let placeholder = arch["image_token_id"].as_u64().map(|v| v as u32);
        Ok(Box::new(Lfm2Model { model, tower, placeholder }))
    }
}

pub struct Lfm2Text {
    pub prompt: Prompt<HfTokenizer>,
    pub calibration: Calibration,
    pub max_tokens: usize,
    /// The release's picture processor and its placeholder token, when it has a tower.
    pub pictures: Option<(picture::Tiler, u32)>,
    pub media: media::Limits,
    /// Most rows the device takes in one call: a tile's patches.
    max_rows: usize,
}

impl Lfm2Text {
    /// From the architecture and the release folder: `tokenizer.json`,
    /// `tokenizer_config.json` (the text that opens a prompt),
    /// `processor_config.json` (its pictures; without it media is off), and
    /// `calibration.json` when there is one.
    pub fn load(src: &Source, max_tokens: usize) -> Result<Lfm2Text> {
        let arch = src.arch()?;
        Spec::from_config(&arch)?;
        let tok = HfTokenizer::open(src.release)?;
        let tc = src.read("tokenizer_config.json")?;
        let bos = &tc["bos_token"];
        let bos = bos.as_str().or(bos["content"].as_str()).unwrap_or_default();
        let path = src.release.join("calibration.json");
        let calibration = if path.is_file() { Calibration::load(&path)? } else { Calibration::default() };
        // no special tokens are named: the release encodes the caller's text as it is.
        // Nothing between the assistant header and the answer; option codes A..Z, then 00..
        let prompt = Prompt::new(tok, &[], bos, "", 1, 1)?;
        let pictures = if !arch["vision_config"].is_object() {
            None
        } else if !src.release.join("processor_config.json").is_file() {
            eprintln!("gds: media is off: the release folder has no processor_config.json, which the picture processor's settings are read from");
            None
        } else {
            let id = arch["image_token_id"].as_u64().ok_or_else(|| anyhow!("config.json: image_token_id missing"))? as u32;
            if prompt.enc.encode(picture::IMAGE)? != [id] {
                bail!("the tokenizer does not write {} as token {id}, the placeholder the architecture names", picture::IMAGE);
            }
            Some((picture::Tiler::from_config(&src.read("processor_config.json")?)?, id))
        };
        let off = || Err("media is not enabled on this server".to_string());
        let media = media::Limits { pictures: off(), audio: off(), ..media::Limits::default() };
        Ok(Lfm2Text { prompt, calibration, max_tokens, pictures, media, max_rows: usize::MAX })
    }

    /// A request's pictures through the processor, and their markup.
    fn see(&self, body: &Map<String, Value>) -> Result<(Vec<Visual>, String), Refusal> {
        if !media::present(body) {
            return Ok(Default::default());
        }
        let (mut visuals, mut markup) = (Vec::new(), String::new());
        for (i, item) in media::parse(body, &self.media)?.iter().enumerate() {
            let (v, m) = match (item, &self.pictures) {
                (media::Item::Image(p), Some((tiler, _))) => tiler.image(p),
                (_, Some(_)) => Err("this model reads pictures, not video or audio".into()),
                (_, None) => Err("pictures are not served: this release folder has no picture processor settings (processor_config.json)".into()),
            }
            .map_err(|e| Refusal::Invalid(format!("media[{i}]: {e}")))?;
            if let Some(most) = v.frames.iter().map(|f| f.grid_h * f.grid_w).max().filter(|n| *n > self.max_rows) {
                return Err(Refusal::Invalid(format!("media[{i}]: a tile of {most} patches; this device takes at most {} rows in one call", self.max_rows)));
            }
            visuals.push(v);
            markup += &m;
        }
        Ok((visuals, markup))
    }
}

impl Text for Lfm2Text {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let obj = body_object(body)?;
        let questions = parse_questions(obj.get("questions"))?;
        let state = obj.get("state").unwrap_or(&Value::Null);
        let (visuals, markup) = self.see(obj)?;
        let qs: Vec<Question> = questions.iter().map(|(_, q)| q.clone()).collect();
        let sequence = prompt::pack(&self.prompt, state, &markup, &qs).map_err(Refusal::Failed)?;
        let readouts = qs.iter().map(|q| self.prompt.readout_groups(q)).collect::<Result<Vec<_>>>().map_err(Refusal::Failed)?;
        let n = sequence.ids.len();
        if let (Some((_, id)), false) = (&self.pictures, visuals.is_empty()) {
            if sequence.ids.iter().filter(|t| *t == id).count() != visuals.iter().map(|v| v.tokens).sum::<usize>() {
                return Err(Refusal::Invalid(format!("the state or a question contains a literal {}, which stands for the request's pictures", picture::IMAGE)));
            }
        }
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
            visuals,
        })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
        self.max_rows = self.max_rows.min(n);
    }
    fn media(&mut self, limits: media::Limits) {
        // the release's own `load_image`: turned as EXIF says, transparency dropped
        self.media = media::Limits { look: Look { upright: true, ..Look::default() }, ..limits };
    }
    fn capabilities(&self) -> Value {
        let media = match &self.pictures {
            Some(_) => media::capabilities(&self.media, None, false),
            None => json!({"served": false, "why": "this model has no vision tower, or its release folder no processor settings"}),
        };
        json!({"question_types": ["noul", "choice", "score"], "max_tokens": self.max_tokens, "media": media})
    }
}

pub struct Lfm2Model {
    pub model: Model,
    /// The vision tower, or why pictures are not served.
    pub tower: Result<tower::Tower, String>,
    placeholder: Option<u32>,
}

impl Lfm2Model {
    fn features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<Buffer>> {
        if prep.visuals.is_empty() {
            return Ok(None);
        }
        let tower = self.tower.as_ref().map_err(|why| anyhow!("media reached a model that does not serve it: {why}"))?;
        tower.features(prep.visuals.iter().flat_map(|v| &v.frames), cancel).map(Some)
    }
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
    fn takes_media(&self) -> Result<(), String> {
        self.tower.as_ref().map(|_| ()).map_err(String::clone)
    }
    fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        self.features(prep, cancel)?.map(|f| Ok((f.rows, f.cols, f.read(0, f.rows)?))).transpose()
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let [seq] = prep.sequences.as_slice() else {
            bail!("an lfm2 request is one sequence, not {}", prep.sequences.len());
        };
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let features = self.features(prep, cancel)?;
        // the pictures head the state, so a question's own row has them at the same places
        let at: Vec<i32> = if features.is_some() { (0..ids.len()).filter(|i| Some(seq.ids[*i]) == self.placeholder).map(|i| i as i32).collect() } else { Vec::new() };
        let placed = features.as_ref().map(|f| (f, at.as_slice()));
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
            let logits = self.model.forward(&ids, branches, &slots, &tokens, placed, cancel, trace)?;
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
            let logits = self.model.forward(&row, None, &[row.len() as i32 - 1], &tokens, placed, cancel, reborrow)?;
            out.push(read(q, &logits, &index)?);
            b0 = b1;
        }
        Ok(out)
    }
}
