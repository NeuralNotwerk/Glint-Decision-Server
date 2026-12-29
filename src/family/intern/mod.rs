//! The intern family: internlm/Intern-Decision-4B and its 2B and 0.8B
//! siblings (Apache-2.0), decision models on the Qwen3.5 trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's: the Qwen chat
//!   layout, the assistant turn a JSON skeleton with one `<decision>` for
//!   each question.
//! - graph: the shared Qwen3.5 trunk (`family::qwen35`), read by vocabulary
//!   logits.
//! - read-out: at the token before each `<decision>`, a softmax over the
//!   question's symbols (A-Z, a-z, 0-9) of the tied embedding's logits over
//!   the temperature.
//!
//! One request is one causal chain whatever the number of questions, so no
//! branching is asked of a backend. Up to eight pictures head the user turn,
//! numbered (`qwen35::media`); the release takes no video.
//!
//! The release folder holds `tokenizer.json`, `config.json` (the trunk under
//! `text_config`) and `inference.py`, whose `DEFAULT_TEMPERATURE` is the one
//! place the fitted temperature is written. A model file carries the
//! architecture, the temperature and the limits in its manifest (`arch`),
//! so only the tokenizer is read from the folder then.

pub mod prompt;

use super::qwen35::graph::{Ask, Chain, Model, ReadOut, Spec, Use};
use super::qwen35::media::{ids, Reader, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::vision::{Bounds, Mark};
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use prompt::{Limits, Prompt};
use serde_json::Value;
use std::sync::atomic::AtomicBool;

pub struct Intern;

struct Settings {
    /// The text trunk's config.
    arch: Value,
    temperature: f64,
    limits: Limits,
}

/// `DEFAULT_TEMPERATURE = 1.99241824`, a line of the release's `inference.py`.
fn default_temperature(source: &str) -> Option<f64> {
    source.lines().find_map(|l| l.strip_prefix("DEFAULT_TEMPERATURE")?.trim_start().strip_prefix('=')?.split('#').next()?.trim().parse().ok())
}

/// The manifest's `arch` and its `intern` section, else the release's `config.json` and `inference.py`.
fn settings(src: &Source) -> Result<Settings> {
    let mut limits = Limits::default();
    let (arch, temperature) = match src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        Some(arch) => {
            let d = &arch["intern"];
            let n = |k: &str, default: usize| d[k].as_u64().map_or(default, |v| v as usize);
            limits = Limits { tokens: n("max_tokens", limits.tokens), questions: n("max_questions", limits.questions) };
            let t = d["temperature"].as_f64().ok_or_else(|| anyhow!("the manifest's arch.intern has no temperature"))?;
            (arch, t)
        }
        None => {
            let config = src.read("config.json")?;
            let mut arch = config["text_config"].clone();
            if !arch.is_object() {
                bail!("config.json: no `text_config`");
            }
            if arch["tie_word_embeddings"].is_null() {
                arch["tie_word_embeddings"] = config["tie_word_embeddings"].clone();
            }
            let path = src.release.join("inference.py");
            let code = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            let t = default_temperature(&code).ok_or_else(|| anyhow!("{}: no DEFAULT_TEMPERATURE", path.display()))?;
            (arch, t)
        }
    };
    if !(temperature.is_finite() && temperature > 0.0) {
        bail!("the model's temperature must be finite and greater than zero, not {temperature}");
    }
    if arch["tie_word_embeddings"].as_bool() != Some(true) {
        bail!("the answers are read with the token embedding; a checkpoint with its own output matrix is not supported");
    }
    Ok(Settings { arch, temperature, limits })
}

/// The trunk as this family uses it: causal, one chain whatever the number of questions, read from the vocabulary.
pub fn uses() -> Use {
    Use { who: "the intern family (Qwen3.5 trunk read by vocabulary logits)", full_attention: false, branch: false, read: ReadOut::Vocabulary, taps: Vec::new() }
}

impl Family for Intern {
    fn name(&self) -> &'static str {
        "intern"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5_text"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(InternText::load(src, max_tokens)?))
    }
    /// Measured on the release's three sizes in 8 bits, plain and equalised: 48 correct runs of six files (sums bit-exact on
    /// SYCL, HIP, CUDA, Vulkan on three makes of card, the CPU, and the exact simulation) are at worst 0.0149 from float32 in
    /// the mean, 0.082 at the 99th percentile, 0.110 at the largest, with 4.9% of decisions changed; two runs of one file are
    /// at worst 0.0186, 0.129, 0.169 and 5.3% apart. The holds are twice the first line, but 8% of decisions, not 10%.
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.03, p99: 0.165, max: 0.22, flips: 0.08 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let s = settings(src)?;
        let model = Model::load(dev, file, Spec::from_config(&s.arch)?, level, uses())?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(InternModel { model, sight }))
    }
}

pub struct InternText {
    pub prompt: Prompt<Tokenizer>,
    pub temperature: f64,
    /// The longest input this server was started for; the model's own limit is `prompt.limits.tokens`.
    pub max_tokens: usize,
    reader: Reader,
}

impl InternText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<InternText> {
        let s = settings(src)?;
        Spec::from_config(&s.arch)?;
        let tok = Tokenizer::load(src.release, &["tokenizer.json"])?.split_as_qwen2()?;
        let reader = Reader::new(&tok, Bounds::QWEN35, false, Some(prompt::PICTURES))?;
        Ok(InternText { reader, prompt: Prompt::new(tok, s.limits)?, temperature: s.temperature, max_tokens: max_tokens.min(s.limits.tokens) })
    }
}

impl Text for InternText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.limits)?;
        let (mut shown, mut visuals) = (Vec::new(), Vec::new());
        for (i, seen) in self.reader.read(&self.prompt.tok, crate::contract::body_object(body)?)?.into_iter().enumerate() {
            // the chat template with `add_vision_id`
            shown.extend(ids(&self.prompt.tok, &[Mark::Text(format!("Picture {}: ", i + 1))]).map_err(Refusal::Failed)?);
            shown.extend(seen.ids);
            visuals.push(seen.visual);
        }
        let sequence = self.prompt.pack(&shown, state, &asked)?;
        self.reader.only_ours(std::slice::from_ref(&sequence), &visuals)?;
        let n = sequence.ids.len();
        if n > self.max_tokens {
            return Err(Refusal::TooLong { tokens: n, limit: self.max_tokens });
        }
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: vec![self.temperature; asked.len()],
            readouts: asked.iter().map(|a| self.prompt.symbols[..a.options.len()].iter().map(|s| vec![*s]).collect()).collect(),
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            sequences: vec![sequence],
            input_tokens: n,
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

pub struct InternModel {
    pub model: Model,
    sight: Sight,
}

impl Loaded for InternModel {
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

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let [seq] = prep.sequences.as_slice() else {
            bail!("an intern request is one sequence, not {}", prep.sequences.len());
        };
        if seq.state_len != seq.ids.len() || seq.ends.len() != prep.readouts.len() {
            bail!("an intern request is one chain read once per question");
        }
        let features = self.sight.features(prep, cancel)?;
        let placed = self.sight.place(features.as_ref(), prep, &seq.ids)?;
        // every question's symbols are the first ones of one list: score the longest at every slot
        let longest = prep.readouts.iter().max_by_key(|r| r.len()).ok_or_else(|| anyhow!("no questions"))?;
        let tokens: Vec<i32> = longest.iter().map(|o| o[0] as i32).collect();
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let rows: Vec<i32> = seq.ends.iter().map(|e| *e as i32).collect();
        let logits = self.model.forward_with(&ids, &rows, Ask::Head(&tokens), placed.as_ref(), cancel, trace)?;
        read(prep, &logits, tokens.len())
    }

    fn runs_together(&self) -> bool {
        self.model.runs_together()
    }

    /// Each request is one chain: several run as chains side by side.
    fn together(&self, requests: &[&Prepared], rows: usize, cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        if !self.model.runs_together() || requests.iter().any(|p| !p.visuals.is_empty()) {
            return None;
        }
        Some((|| {
            let mut chains = Vec::with_capacity(requests.len());
            let mut tokens: Vec<i32> = Vec::new();
            for prep in requests {
                let [seq] = prep.sequences.as_slice() else {
                    bail!("an intern request is one sequence, not {}", prep.sequences.len());
                };
                if seq.state_len != seq.ids.len() || seq.ends.len() != prep.readouts.len() {
                    bail!("an intern request is one chain read once per question");
                }
                let longest: Vec<i32> = prep.readouts.iter().max_by_key(|r| r.len()).ok_or_else(|| anyhow!("no questions"))?.iter().map(|o| o[0] as i32).collect();
                // one list of symbols for every request, of which each reads the first ones
                let n = longest.len().min(tokens.len());
                if longest[..n] != tokens[..n] {
                    bail!("requests that read different symbols");
                }
                if longest.len() > tokens.len() {
                    tokens = longest;
                }
                chains.push(Chain { ids: seq.ids.iter().map(|i| *i as i32).collect(), read: seq.ends.iter().map(|e| *e as i32).collect() });
            }
            let logits = self.model.chains(&chains, Some(&tokens), rows, cancel)?;
            requests.iter().zip(&logits).map(|(prep, l)| read(prep, l, tokens.len())).collect()
        })())
    }
}

/// A request's probabilities from the logits of `width` symbols at each of its questions' rows.
fn read(prep: &Prepared, logits: &[f32], width: usize) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(prep.questions.len());
    for (k, row) in logits.chunks(width).enumerate() {
        let n = prep.readouts[k].len();
        // the release takes softmax(log(softmax(logits)) / T), which is this
        let mut p = softmax(&row[..n], prep.temperatures[k])?;
        if matches!(prep.questions[k].1, Question::Noul { .. }) {
            p.swap(0, 1); // the model's options are "no" then "yes"; the answer reads the first as yes
        }
        out.push(p);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_temperature_is_read_from_the_releases_code() {
        assert_eq!(default_temperature("X = 1\nDEFAULT_TEMPERATURE = 1.99241824\n"), Some(1.99241824));
        assert_eq!(default_temperature("DEFAULT_TEMPERATURE=2 # fitted\r\n"), Some(2.0));
        assert_eq!(default_temperature("def f(*, temperature=DEFAULT_TEMPERATURE,\n"), None);
    }

    #[test]
    fn temperature_on_probabilities_is_temperature_on_logits() {
        // inference.py on [1.5, -2.0, 0.25], T = 1.99241824
        let p = softmax(&[1.5, -2.0, 0.25], 1.99241824).unwrap();
        let first: Vec<f64> = softmax(&[1.5, -2.0, 0.25], 1.0).unwrap().iter().map(|v| (v.ln() / 1.99241824).exp()).collect();
        let total: f64 = first.iter().sum();
        for (a, b) in p.iter().zip(&first) {
            assert!((a - b / total).abs() < 1e-12);
        }
    }
}
