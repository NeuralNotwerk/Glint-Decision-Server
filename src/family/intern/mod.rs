//! The intern family: internlm/Intern-Decision-4B and its 2B and 0.8B
//! siblings (Apache-2.0), decision models on the Qwen3.5 trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's: the Qwen chat
//!   layout, the assistant turn a JSON skeleton with one `<decision>` for
//!   each question.
//! - graph: the Qwen3.5 trunk the decider4b family drives
//!   (`decider4b::graph`), read by vocabulary logits.
//! - read-out: at the token before each `<decision>`, a softmax over the
//!   question's symbols (A-Z, a-z, 0-9) of the tied embedding's logits over
//!   the temperature.
//!
//! One request is one causal chain whatever the number of questions, so no
//! branching is asked of a backend. Text only: the release's vision tower is
//! not in a model file.
//!
//! The release folder holds `tokenizer.json`, `config.json` (the trunk under
//! `text_config`) and `inference.py`, whose `DEFAULT_TEMPERATURE` is the one
//! place the fitted temperature is written. A model file carries the
//! architecture, the temperature and the limits in its manifest (`arch`),
//! so only the tokenizer is read from the folder then.

pub mod prompt;

use super::decider4b::graph::{Model, ReadOut, Spec};
use super::decider4b::prompt::Encode;
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use prompt::{Limits, Prompt};
use serde_json::{json, Value};
use std::path::Path;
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
    // `answer_holds`: not measured yet (no whole build has been evaluated).
    // The trait's default, d1's, is stricter than this 32-layer trunk is
    // likely to need; docs/intern.md lists it as open.
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let s = settings(src)?;
        let model = Model::load_read(
            dev,
            file,
            Spec::from_config(&s.arch)?,
            level,
            false,
            ReadOut::Vocabulary,
            "the intern family (Qwen3.5 trunk read by vocabulary logits)",
        )?;
        Ok(Box::new(InternModel { model }))
    }
}

/// The release's tokenizer as its own code loads it: `tokenizer.json` with
/// the pre-tokenizer of transformers' `Qwen2Tokenizer`. That class (5.x,
/// which the release pins) builds its own and does not read the file's; the
/// file's keeps combining marks with their letters (`[\p{L}\p{M}]+`), the
/// class's does not, and text in Hindi or Thai comes out as other tokens.
pub struct InternTokenizer(tokenizers::Tokenizer);

const QWEN2_SPLIT: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl InternTokenizer {
    pub fn load(path: &Path) -> Result<InternTokenizer> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut v: Value = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
        v["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]});
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        v["padding"] = Value::Null;
        v["truncation"] = Value::Null;
        let tok = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&v)?).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        Ok(InternTokenizer(tok))
    }
}

impl Encode for InternTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

pub struct InternText {
    pub prompt: Prompt<InternTokenizer>,
    pub temperature: f64,
    /// The longest input this server was started for; the model's own limit is `prompt.limits.tokens`.
    pub max_tokens: usize,
}

impl InternText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<InternText> {
        let s = settings(src)?;
        Spec::from_config(&s.arch)?;
        let tok = InternTokenizer::load(&src.release.join("tokenizer.json"))?;
        Ok(InternText { prompt: Prompt::new(tok, s.limits)?, temperature: s.temperature, max_tokens: max_tokens.min(s.limits.tokens) })
    }
}

impl Text for InternText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.limits)?;
        let sequence = self.prompt.pack(state, &asked)?;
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

pub struct InternModel {
    pub model: Model,
}

/// The release's `softmax(log(softmax(logits)) / T)`, which is `softmax(logits / T)`.
fn softmax(logits: &[f32], temperature: f64) -> Result<Vec<f64>> {
    if logits.iter().any(|v| !v.is_finite()) {
        bail!("the model gave a logit that is not a finite number"); // the release raises too
    }
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = logits.iter().map(|v| ((*v as f64 - m) / temperature).exp()).collect();
    let total: f64 = e.iter().sum();
    Ok(e.iter().map(|v| v / total).collect())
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

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let [seq] = prep.sequences.as_slice() else {
            bail!("an intern request is one sequence, not {}", prep.sequences.len());
        };
        if seq.state_len != seq.ids.len() || seq.ends.len() != prep.readouts.len() {
            bail!("an intern request is one chain read once per question");
        }
        // every question's symbols are the first ones of one list: score the longest at every slot
        let longest = prep.readouts.iter().max_by_key(|r| r.len()).ok_or_else(|| anyhow!("no questions"))?;
        let tokens: Vec<i32> = longest.iter().map(|o| o[0] as i32).collect();
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let rows: Vec<i32> = seq.ends.iter().map(|e| *e as i32).collect();
        let logits = self.model.forward_vocabulary(&ids, None, &rows, &tokens, cancel, trace)?;
        let mut out = Vec::with_capacity(rows.len());
        for (k, row) in logits.chunks(tokens.len()).enumerate() {
            let n = prep.readouts[k].len();
            let mut p = softmax(&row[..n], prep.temperatures[k])?;
            if matches!(prep.questions[k].1, Question::Noul { .. }) {
                p.swap(0, 1); // the model's options are "no" then "yes"; the answer reads the first as yes
            }
            out.push(p);
        }
        Ok(out)
    }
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
        assert!(softmax(&[1.0, f32::NAN], 1.0).is_err());
    }
}
