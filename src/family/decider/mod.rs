//! The decider family: Mapika/decider-2b, decider-4b and decider-0.8b
//! (Apache-2.0), decision models on the Qwen3.5 text trunk.
//!
//! - prompt: `prompt.rs`, token for token the release's plain layout.
//! - graph: the shared trunk (`family::qwen35`) at each model's own width and
//!   depth.
//! - read-out: the logits of the option labels (A, B, ... ) at the row's last
//!   token, the embedding being the head, over a temperature chosen by the
//!   question's type, through a softmax over the options. A score is by
//!   default read from one yes/no row a level: P(yes) of each, normalised.
//!
//! One request is one branched sequence (the context once, every row
//! continuing from its end) on a backend that takes branches, and one causal
//! row per question or level, as the release runs it, on one that does not.
//! `GLINT_DECIDER_ROWS=1` forces the second.
//!
//! The release folder holds `tokenizer.json`, `config.json` and
//! `decider_config.json`. A model file carries the last two in its manifest
//! (`arch`, and `arch.decider`), so only the tokenizer is read from the
//! folder then. `docs/decider.md` has the model and what is not served.

pub mod prompt;

use super::qwen35::graph::{Model, ReadOut, Spec, Use};
use super::qwen35::media::{split, Reader, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::vision::Bounds;
use super::{Family, Loaded, Prepared, Sequence, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Result};
use prompt::{Asked, Limits, Prompt};
use serde_json::{Map, Value};
use std::sync::atomic::AtomicBool;

pub struct Decider;

/// The answer temperatures (`decider/temperature.py`): one by answer type, `default` where a type has none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Temperatures {
    pub default: f64,
    pub choice: Option<f64>,
    pub noul: Option<f64>,
    pub score: Option<f64>,
}

impl Temperatures {
    fn of(&self, q: &Question) -> f64 {
        let own = match q {
            Question::Noul { .. } => self.noul,
            Question::Score { .. } => self.score,
            _ => self.choice,
        };
        own.unwrap_or(self.default)
    }
}

/// What `decider_config.json` decides of a request and its answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub temperatures: Temperatures,
    pub isolated_levels: bool,
    pub limits: Limits,
}

impl Settings {
    /// From `decider_config.json`, or the same keys in a manifest's `arch.decider`. Refuses a model trained in a layout
    /// this family does not write, instead of reading it in the wrong one.
    pub fn from_config(c: &Value) -> Result<Settings> {
        let layout = c["layout"].as_str().unwrap_or("plain");
        if layout != "plain" || !matches!(c["layout"], Value::Null | Value::String(_)) || c["chat_template"].as_bool() == Some(true) {
            bail!("decider_config.json: only the prompt layout \"plain\" is served, not {}", if layout == "plain" { "chat" } else { layout });
        }
        if c["schema_first"].as_bool() == Some(true) {
            bail!("decider_config.json: a model that reads its questions first (\"schema_first\") is not served");
        }
        if !c["temperature_by_options"].is_null() {
            bail!("decider_config.json: \"temperature_by_options\" is not served");
        }
        let positive = |v: &Value, what: &str| -> Result<Option<f64>> {
            match v {
                Value::Null => Ok(None),
                v => match v.as_f64().filter(|t| t.is_finite() && *t > 0.0) {
                    Some(t) => Ok(Some(t)),
                    None => bail!("decider_config.json: {what} must be a finite number greater than zero, not {v}"),
                },
            }
        };
        let by = &c["temperature_by_type"];
        if !by.is_null() && !by.as_object().is_some_and(|m| m.keys().all(|k| matches!(k.as_str(), "choice" | "noul" | "score"))) {
            bail!("decider_config.json: \"temperature_by_type\" maps choice, noul and score to temperatures, not {by}");
        }
        let own = |k: &str| positive(&by[k], &format!("temperature_by_type.{k}"));
        let d = Limits::default();
        let n = |k: &str, default: usize| c[k].as_u64().map_or(default, |v| v as usize);
        let state = n("max_state_tokens", d.state);
        Ok(Settings {
            temperatures: Temperatures { default: positive(&c["temperature"], "temperature")?.unwrap_or(1.0), choice: own("choice")?, noul: own("noul")?, score: own("score")? },
            isolated_levels: c["isolated_levels"].as_bool().unwrap_or(false),
            limits: Limits { state, rows: n("max_rows", d.rows), row: n("max_row_tokens", state + 4096), expanded: n("max_request_tokens", d.expanded) },
        })
    }
}

fn settings(src: &Source, arch: &Value) -> Result<Settings> {
    match &arch["decider"] {
        Value::Null => Settings::from_config(&src.read("decider_config.json")?),
        d => Settings::from_config(d),
    }
}

fn spec(arch: &Value) -> Result<Spec> {
    if arch["tie_word_embeddings"].as_bool() != Some(true) {
        bail!("config.json: the decider family reads its answers from the embedding; a model with a head of its own (tie_word_embeddings false) is not served");
    }
    Spec::from_config(arch)
}

/// `vision_reader.MAX_PIXELS` and `DECIDER_MAX_IMAGES`: a picture's pixels, and the most a request.
const BOUNDS: Bounds = Bounds { image_pixels: (65_536, 768 * 768), ..Bounds::QWEN35 };
const PICTURES: usize = 4;

/// The trunk as this family uses it: causal, branched when it may be, read from the vocabulary.
pub fn uses(branch: bool) -> Use {
    Use { who: "the decider family (Qwen3.5 trunk read from the vocabulary)", full_attention: false, branch, read: ReadOut::Vocabulary, taps: Vec::new() }
}

impl Family for Decider {
    fn name(&self) -> &'static str {
        "decider"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5_text"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        let arch = src.arch()?;
        spec(&arch)?;
        let s = settings(src, &arch)?;
        // decider-ai runs on any transformers 5; decider-2b's own file has this pattern already, so every version agrees
        let tok = Tokenizer::load(src.release, &["tokenizer.json"])?.split_as_qwen2()?;
        let reader = Reader::new(&tok, BOUNDS, false, Some(PICTURES))?;
        Ok(Box::new(DeciderText { reader, prompt: Prompt::new(tok, s.limits)?, settings: s, max_tokens }))
    }
    /// Twice the largest distance between two correct runs of decider-2b's 8-bit file (seven runs, 251 answers): mean
    /// 0.0133, 2.4% of decisions. The release's yes/no temperature of 0.05 turns a near-tie into any probability, so
    /// the 99th percentile and the largest cannot judge a backend here (`docs/decider.md`).
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.03, p99: 1.0, max: 1.0, flips: 0.05 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = src.arch()?;
        settings(src, &arch)?;
        let rows = std::env::var_os("GLINT_DECIDER_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        let model = Model::load(dev, file, spec(&arch)?, level, uses(!rows))?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(DeciderModel { model, sight }))
    }
}

pub struct DeciderText {
    pub prompt: Prompt<Tokenizer>,
    pub settings: Settings,
    pub max_tokens: usize,
    reader: Reader,
}

impl Text for DeciderText {
    fn repeated(&self, prep: &Prepared) -> usize {
        prep.sequences.iter().map(|s| s.state_len * s.slots.iter().flatten().count().saturating_sub(1)).sum()
    }

    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, assets, asked) = prompt::parse(body, self.settings.isolated_levels)?;
        let own = crate::contract::body_object(body)?;
        let named = Map::from_iter([("images".to_string(), Value::Array(assets))]);
        let (shown, visuals) = split(self.reader.read(&self.prompt.tok, if crate::media::present(own) { own } else { &named })?);
        let sequence = self.prompt.pack(&shown, &state, &asked)?;
        self.reader.only_ours(std::slice::from_ref(&sequence), &visuals)?;
        let n = sequence.ids.len();
        if n > self.max_tokens {
            return Err(Refusal::TooLong { tokens: n, limit: self.max_tokens });
        }
        debug_assert!(asked.iter().zip(&sequence.slots).all(|(a, s)| a.rows.len() == s.len() && (!a.by_level() || matches!(a.question, Question::Score { .. }))));
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures: asked.iter().map(|a| self.settings.temperatures.of(&a.question)).collect(),
            readouts: asked.iter().map(|a| self.prompt.readout(a)).collect(),
            questions: asked.into_iter().map(|Asked { name, question, .. }| (name, question)).collect(),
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

pub struct DeciderModel {
    pub model: Model,
    sight: Sight,
}

/// One question's distribution from its rows' label logits (`systemone.assemble`), in the order `readout::answer` reads.
fn distribution(q: &Question, rows: &[&[f32]], options: usize, temperature: f64) -> Result<Vec<f64>> {
    if let [row] = rows {
        let mut p = softmax(&row[..options], temperature)?;
        if matches!(q, Question::Noul { .. }) {
            p.swap(0, 1); // the model's options are "no" then "yes"; the answer reads the first as yes
        }
        return Ok(p);
    }
    // `combine_isolated`: P(yes) of each level, normalised
    let fits = rows.iter().map(|r| Ok(softmax(&r[..2], temperature)?[1])).collect::<Result<Vec<f64>>>()?;
    let total: f64 = fits.iter().sum();
    Ok(if total > 0.0 { fits.iter().map(|f| f / total).collect() } else { vec![1.0 / fits.len() as f64; fits.len()] })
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
    fn takes_media(&self) -> Result<(), String> {
        self.sight.takes_media()
    }
    fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        self.sight.values(prep, cancel)
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let [seq] = prep.sequences.as_slice() else {
            bail!("a decider request is one sequence, not {}", prep.sequences.len());
        };
        let features = self.sight.features(prep, cancel)?;
        let placed = self.sight.place(features.as_ref(), prep, &seq.ids)?;
        // the labels are one table and every row reads a prefix of it: the longest is read at each
        let prefix = |k: usize| -> &[Vec<u32>] { &prep.readouts[k][..if seq.slots[k].len() > 1 { 1 } else { prep.readouts[k].len() }] };
        let widest = (0..seq.slots.len()).map(|k| prefix(k).iter().flatten().collect::<Vec<_>>()).max_by_key(Vec::len).ok_or_else(|| anyhow!("no questions"))?;
        let tokens: Vec<i32> = widest.into_iter().map(|t| *t as i32).collect();
        // a row (a question, or a level of a score) is a branch, read at its last token
        let read: Vec<Vec<usize>> = seq.slots.iter().flatten().map(|r| vec![*r]).collect();
        let mut rows = self.model.branches(seq, &read, Some(&tokens), placed.as_ref(), cancel, trace)?.into_iter();
        answers(prep, seq, &mut rows)
    }

    fn runs_together(&self) -> bool {
        self.model.runs_together()
    }

    /// Every row of every request (a question, or a level of a score) as a chain of its own: its state, then the row.
    fn together(&self, requests: &[&Prepared], rows: usize, cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        if !self.model.runs_together() || requests.iter().any(|p| !p.visuals.is_empty()) {
            return None;
        }
        Some((|| {
            let mut chains = Vec::new();
            let mut tokens: Vec<i32> = Vec::new();
            for prep in requests {
                let [seq] = prep.sequences.as_slice() else {
                    bail!("a decider request is one sequence, not {}", prep.sequences.len());
                };
                let prefix = |k: usize| -> &[Vec<u32>] { &prep.readouts[k][..if seq.slots[k].len() > 1 { 1 } else { prep.readouts[k].len() }] };
                let widest = (0..seq.slots.len()).map(|k| prefix(k).iter().flatten().collect::<Vec<_>>()).max_by_key(Vec::len).ok_or_else(|| anyhow!("no questions"))?;
                let widest: Vec<i32> = widest.into_iter().map(|t| *t as i32).collect();
                // one table of labels for every request, of which each row reads a prefix
                let n = widest.len().min(tokens.len());
                if widest[..n] != tokens[..n] {
                    bail!("requests that read different labels");
                }
                if widest.len() > tokens.len() {
                    tokens = widest;
                }
                let read: Vec<Vec<usize>> = seq.slots.iter().flatten().map(|r| vec![*r]).collect();
                chains.extend(Model::unbranched(seq, &read)?);
            }
            let mut logits = self.model.chains(&chains, Some(&tokens), rows, cancel)?.into_iter();
            requests.iter().map(|prep| answers(prep, &prep.sequences[0], &mut logits)).collect()
        })())
    }
}

/// A request's probabilities from its rows' logits, in order.
fn answers(prep: &Prepared, seq: &Sequence, rows: &mut impl Iterator<Item = Vec<f32>>) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(prep.questions.len());
    for (k, (_, q)) in prep.questions.iter().enumerate() {
        let own: Vec<Vec<f32>> = rows.by_ref().take(seq.slots[k].len()).collect();
        let own: Vec<&[f32]> = own.iter().map(Vec::as_slice).collect();
        out.push(distribution(q, &own, prep.readouts[k].len(), prep.temperatures[k])?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn settings_are_the_releases() {
        let s = Settings::from_config(&json!({"temperature": 2.5, "temperature_by_type": {"noul": 0.05}, "isolated_levels": true, "layout": "plain", "schema_first": false, "max_state_tokens": 100})).unwrap();
        let noul = Question::Noul { instructions: String::new(), criteria: None };
        let score = Question::Score { instructions: String::new(), criteria: vec![] };
        assert_eq!((s.temperatures.of(&noul), s.temperatures.of(&score)), (0.05, 2.5));
        assert_eq!((s.isolated_levels, s.limits.state, s.limits.row), (true, 100, 4196));
        // decider-0.8b names no layout and one temperature
        let s = Settings::from_config(&json!({"temperature": 1.03, "temperature_schema_first": 1.03, "schema_first": false, "schema_first_trained": true})).unwrap();
        assert_eq!((s.temperatures.of(&noul), s.isolated_levels, s.limits), (1.03, false, Limits::default()));
        for bad in [
            json!({"layout": "chat"}),
            json!({"layout": 3}),
            json!({"chat_template": true}),
            json!({"schema_first": true}),
            json!({"temperature": 0}),
            json!({"temperature_by_type": {"bool": 1.0}}),
            json!({"temperature_by_type": {"noul": -1.0}}),
            json!({"temperature_by_options": {"a": 1, "b": 1}}),
        ] {
            assert!(Settings::from_config(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn answers_from_label_logits() {
        let close = |got: Vec<f64>, want: &[f64]| assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} {want:?}");
        let noul = Question::Noul { instructions: String::new(), criteria: None };
        // "no" 1, "yes" 3 at temperature 2: P(yes) = 1 / (1 + e^-1); logits past the options are not read
        let yes = 1.0 / (1.0 + (-1.0f64).exp());
        close(distribution(&noul, &[&[1.0, 3.0, f32::NAN]], 2, 2.0).unwrap(), &[yes, 1.0 - yes]);
        let score = Question::Score { instructions: String::new(), criteria: vec!["a".into(), "b".into(), "c".into()] };
        close(distribution(&score, &[&[1.0, 3.0, 9.0], &[0.0, 0.0, 9.0], &[3.0, 1.0, 9.0]], 3, 2.0).unwrap(), &[yes / 1.5, 0.5 / 1.5, (1.0 - yes) / 1.5]);
        close(distribution(&score, &[&[0.0, 0.0, 0.0]], 3, 2.0).unwrap(), &[1.0 / 3.0; 3]);
        assert!(distribution(&noul, &[&[f32::NAN, 0.0]], 2, 1.0).is_err());
        // a cold temperature neither overflows nor divides by nothing
        close(distribution(&noul, &[&[-30.0, 30.0]], 2, 0.05).unwrap(), &[1.0, 0.0]);
        close(distribution(&score, &[&[900.0, 0.0], &[900.0, 0.0]], 2, 0.05).unwrap(), &[0.5, 0.5]);
    }
}
