//! The d1 family: LiquidAI's d1 decision models on the LFM3 trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's (`prompt.py`,
//!   `attention.pack_set`, `runner.SlotReader._sequences`): one state, then
//!   up to `d1_set_size` questions that attend to the state and not to each
//!   other;
//! - graph: `graph.rs`, from the architecture's layer list (gated short
//!   convolutions, set attention, sliding attention, SwiGLU);
//! - read-out: at each question's last token, the logits of the tokens that
//!   stand for each option; the best form of an option, over the calibration
//!   temperature, then a softmax over the options.
//!
//! Everything sized or listed comes from the architecture description
//! (`arch` in the manifest, the release's `config.json` for older files) and
//! the release folder (tokenizer, calibration), so other d1 sizes load
//! without a change here.

pub mod graph;
pub mod prompt;
pub mod vision;

use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{body_object, parse_questions, Question, Refusal};
use crate::media;
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use crate::readout::{probabilities, Calibration};
use anyhow::{anyhow, Result};
use graph::{Model, Spec};
use prompt::{Encode, Prompt};
use serde_json::Value;
use std::sync::atomic::AtomicBool;

pub struct D1;

impl Family for D1 {
    fn name(&self) -> &'static str {
        "d1"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["lfm3", "lfm3_vl"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(D1Text::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let spec = Spec::from_config(&src.arch()?)?;
        Ok(Box::new(D1Model(Model::load(dev, file, spec, level)?)))
    }
}

/// The release's tokenizer (`tokenizer.json`), as the `tokenizers` crate loads it.
pub struct HfTokenizer(tokenizers::Tokenizer);

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
}

pub struct D1Text {
    pub prompt: Prompt<HfTokenizer>,
    pub calibration: Calibration,
    pub max_tokens: usize,
    /// The media processor, when the architecture has a vision tower.
    pub vision: Option<vision::Processor>,
    /// Whether media is taken, and its limits; else why not.
    pub media: Result<media::Limits, String>,
}

impl D1Text {
    /// From the architecture and the release folder: `tokenizer.json`, and,
    /// when present, `tokenizer_config.json` and `calibration.json`.
    pub fn load(src: &Source, max_tokens: usize) -> Result<D1Text> {
        let release = src.release;
        let spec = Spec::from_config(&src.arch()?)?;
        let tok_path = release.join("tokenizer.json");
        let mut tok = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("{}: {e}", tok_path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let mut specials: Vec<String> =
            tok.get_added_tokens_decoder().values().filter(|t| t.special).map(|t| t.content.clone()).collect();
        let mut bos = String::new();
        if release.join("tokenizer_config.json").is_file() {
            let tc = src.read("tokenizer_config.json")?;
            let text_of = |v: &Value| v.as_str().map(str::to_string).or_else(|| v["content"].as_str().map(str::to_string));
            bos = text_of(&tc["bos_token"]).unwrap_or_default();
            for key in ["bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token"] {
                specials.extend(text_of(&tc[key]));
            }
            for key in ["extra_special_tokens", "additional_special_tokens"] {
                match &tc[key] {
                    Value::Array(a) => specials.extend(a.iter().filter_map(text_of)),
                    Value::Object(o) => specials.extend(o.values().filter_map(text_of)),
                    _ => {}
                }
            }
            if let Some(o) = tc["model_specific_special_tokens"].as_object() {
                specials.extend(o.values().filter_map(text_of));
            }
        }
        specials.sort();
        specials.dedup();
        let calibration = {
            let p = release.join("calibration.json");
            if p.is_file() {
                Calibration::load(&p)?
            } else {
                Calibration::default()
            }
        };
        let prompt = Prompt::new(HfTokenizer(tok), &specials, &bos, &spec.lead, spec.codes, spec.set_size)?;
        let processor = if release.join("processor_config.json").is_file() { Some(src.read("processor_config.json")?) } else { None };
        let arch = src.arch()?;
        let vision = match vision::Processor::from_config(&arch, processor.as_ref()) {
            Ok(v) => v,
            // a text-only deployment may keep a release folder without the processor's settings
            Err(e) if processor.is_none() => {
                eprintln!("gds: media is off: {e:#}");
                None
            }
            Err(e) => return Err(e),
        };
        if let Some(v) = &vision {
            // the markup is text: each placeholder must be the one token the model was trained on
            for (text, id) in [(&v.image_token, v.image_token_id), (&v.video_token, v.video_token_id)] {
                if prompt.enc.encode(text)? != [id] {
                    anyhow::bail!("the tokenizer does not write {text} as token {id}, the placeholder the architecture names");
                }
            }
        }
        Ok(D1Text { prompt, calibration, max_tokens, vision, media: Err("media is not enabled on this server".into()) })
    }
}

impl Text for D1Text {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let obj = body_object(body)?;
        let questions = parse_questions(obj.get("questions"))?;
        let state = obj.get("state").unwrap_or(&Value::Null);
        let (visuals, markup) = if media::present(obj) {
            let Some(processor) = &self.vision else {
                return Err(Refusal::Invalid("media is not served for this model: it has no vision tower".into()));
            };
            let limits = self.media.as_ref().map_err(|why| Refusal::Invalid(why.clone()))?;
            let items = media::parse(obj, limits)?;
            processor.process(&items).map_err(Refusal::Invalid)?
        } else {
            (Vec::new(), String::new())
        };
        let qs: Vec<Question> = questions.iter().map(|(_, q)| q.clone()).collect();
        let sequences = self.prompt.sequences(state, &markup, &qs).map_err(Refusal::Failed)?;
        let readouts = qs.iter().map(|q| self.prompt.readout_groups(q)).collect::<Result<Vec<_>>>().map_err(Refusal::Failed)?;
        let temperatures = qs.iter().map(|q| self.calibration.temperature(q)).collect();
        let input_tokens = sequences.iter().map(|s| s.ids.len()).sum();
        if let Some(longest) = sequences.iter().map(|s| s.ids.len()).max().filter(|n| *n > self.max_tokens) {
            return Err(Refusal::TooLong { tokens: longest, limit: self.max_tokens });
        }
        Ok(Prepared { questions, sequences, readouts, temperatures, input_tokens, visuals })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
    }
    fn media(&mut self, serve: Result<media::Limits, String>) {
        self.media = serve;
    }
}

pub struct D1Model(pub Model);

impl Loaded for D1Model {
    fn level(&self) -> Level {
        self.0.level
    }
    fn device(&self) -> &Device {
        &self.0.dev
    }
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        self.0.linear(name)
    }
    fn linear_names(&self) -> Vec<String> {
        self.0.linear_names()
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        for seq in &prep.sequences {
            let n = seq.ends.len();
            // every token scored at any of this pass's answer positions, once
            let mut tokens: Vec<i32> = Vec::new();
            for groups in &prep.readouts[seq.first..seq.first + n] {
                for t in groups.iter().flatten() {
                    if !tokens.contains(&(*t as i32)) {
                        tokens.push(*t as i32);
                    }
                }
            }
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let slots: Vec<i32> = seq.ends.iter().map(|e| *e as i32).collect();
            let reborrow: Option<Trace> = match trace.as_mut() {
                Some(t) => Some(&mut **t),
                None => None,
            };
            let logits = self.0.forward(&ids, seq.state_len, &seq.group, &slots, &tokens, cancel, reborrow)?;
            for k in 0..n {
                let row = &logits[k * tokens.len()..(k + 1) * tokens.len()];
                let at = |t: u32| row[tokens.iter().position(|x| *x == t as i32).expect("scored token")];
                out.push(probabilities(&prep.readouts[seq.first + k], at, prep.temperatures[seq.first + k]));
            }
        }
        Ok(out)
    }
}
