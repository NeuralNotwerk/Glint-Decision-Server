//! The h2o family: h2oai/h2o-lightning-4b (Apache-2.0), a decision model on
//! the Qwen3.5-4B text trunk, read two-way.
//!
//! - prompt: `prompt.rs`, token for token the release's. A chat prompt with
//!   lettered options, one a question.
//! - graph: the trunk of `family::decider4b` (`graph.rs` there), read another
//!   way: the eight attention layers see the whole prompt, the answer is the
//!   vocabulary logits of the option labels at the last token, and the
//!   residual stream at four depths of that token comes with it.
//! - read-out: `answer.rs`. The host turns those into the served answer: a
//!   temperature by question type, a second read of an unsure question, a
//!   calibration head that sets each answer's own temperature, a floor under
//!   yes/no answers, and the "I don't know" rule. `settings.rs` has which of
//!   them a request's `"mode"` switches on.
//!
//! The device runs one pass a question, and a second one for a question whose
//! first answer is unsure; the prepared request lists both, and the second is
//! run only when it is needed.
//!
//! The release folder holds `tokenizer/tokenizer.json`, `config.json` and
//! `serve_config.json`. A model file carries the architecture, the settings
//! and the calibration head, so only the tokenizer is read from the folder
//! then. `docs/h2o.md` has the model and what is not served.

pub mod answer;
pub mod prompt;
pub mod settings;

use super::decider4b::graph::{Model, Reading, Spec};
use super::{decider4b, Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use answer::{Head, Reads};
use anyhow::{anyhow, bail, Result};
use prompt::Codec;
use serde_json::Value;
use settings::{Mode, Settings, HEAD_OPTIONS};
use std::sync::atomic::AtomicBool;

pub struct H2o;

/// The text trunk's configuration: the manifest's `arch`, else the
/// `text_config` of the release's multimodal `config.json`.
fn arch(src: &Source) -> Result<Value> {
    let mut a = src.arch()?;
    Ok(if a["text_config"].is_object() { a["text_config"].take() } else { a })
}

fn settings(src: &Source, arch: &Value) -> Result<Settings> {
    match &arch["h2o"]["serve_config"] {
        Value::Null => Settings::from_serve_config(&src.read("serve_config.json")?),
        c => Settings::from_serve_config(c),
    }
}

impl Family for H2o {
    fn name(&self) -> &'static str {
        "h2o"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5_text"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        let arch = arch(src)?;
        Spec::from_config(&arch)?;
        Ok(Box::new(H2oText { tok: decider4b::load_tokenizer(src.release)?, settings: settings(src, &arch)?, max_tokens }))
    }
    /// Not measured yet: no calibrated file of this family has been run. The
    /// trunk is Decider-4B's, so its holds stand in until this family's own
    /// distance between two correct runs is known (`docs/h2o.md`).
    fn answer_holds(&self, float_bits: u32) -> crate::check::Tolerance {
        decider4b::Decider4b.answer_holds(float_bits)
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = arch(src)?;
        let spec = Spec::from_config(&arch)?;
        let head = Head::load(file, &arch["h2o"]["calhead"], spec.hidden, spec.layer_types.len())?;
        let reading = Reading::Vocabulary { taps: head.layers.clone() };
        let model = Model::load_reading(dev, file, spec, level, reading, "the h2o family (Qwen3.5 trunk read two-way)")?;
        Ok(Box::new(H2oModel { model, head, settings: settings(src, &arch)? }))
    }
}

impl Codec for tokenizers::Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = (**self).encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        (**self).decode(ids, false).map_err(|e| anyhow!("tokenizer: {e}"))
    }
}

pub struct H2oText {
    tok: tokenizers::Tokenizer,
    settings: Settings,
    max_tokens: usize,
}

impl Text for H2oText {
    /// `sequences`: every question's prompt, then the second reads (`first`
    /// says whose). `readouts`: per question the token of each option's label,
    /// a yes/no question's positive option first, then one last entry, the
    /// reading mode (`Mode::index`).
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let set = &self.settings;
        let (mode, state, asked) = prompt::parse(body, set.labels.len())?;
        let packed = prompt::pack(&self.tok, set, mode, state, &asked, self.max_tokens)?;
        let readouts = asked
            .iter()
            .map(|a| {
                let mut ids: Vec<u32> = set.labels[..a.options.len()].iter().map(|l| l.1).collect();
                ids[..=a.positive].rotate_right(1);
                ids.into_iter().chain([mode.index()]).map(|t| vec![t]).collect()
            })
            .collect();
        let temperatures = asked
            .iter()
            .map(|a| match a.question {
                Question::Noul { .. } => set.noul.at(a.options.len()),
                Question::Score { .. } => set.score.at(a.options.len()),
                _ => set.choice.at(a.options.len()),
            })
            .collect();
        Ok(Prepared {
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            sequences: packed.sequences,
            readouts,
            slot_readouts: Vec::new(),
            temperatures,
            input_tokens: packed.input_tokens,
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

pub struct H2oModel {
    model: Model,
    head: Head,
    settings: Settings,
}

impl Loaded for H2oModel {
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
        let n = prep.questions.len();
        if prep.sequences.len() < n || prep.readouts.len() != n {
            bail!("an h2o request has a prompt a question, not {} for {n}", prep.sequences.len());
        }
        let (first, second) = prep.sequences.split_at(n);
        let mut out = Vec::with_capacity(n);
        for (k, ((_, q), t)) in prep.questions.iter().zip(&prep.temperatures).enumerate() {
            let Some((mode, options)) = prep.readouts[k].split_last() else { bail!("question {k} has no readout") };
            let rules = Mode::from_index(mode[0]).ok_or_else(|| anyhow!("reading mode {mode:?}"))?.rules();
            let labels: Vec<i32> = options.iter().map(|o| o[0] as i32).collect();
            let mut pass = |ids: &[u32]| {
                let ids: Vec<i32> = ids.iter().map(|i| *i as i32).collect();
                self.model.forward_vocabulary(&ids, &labels, cancel, trace.as_mut().map(|t| &mut **t as Trace))
            };
            let (logits, residual) = pass(&first[k].ids)?;
            let again = match second.iter().find(|s| s.first == k) {
                Some(s) if answer::sureness(q, &logits, *t) < rules.reread_below => Some(pass(&s.ids)?.0),
                _ => None,
            };
            let reads = Reads { first: &logits, again: again.as_deref(), residual: Some(residual.as_slice()).filter(|_| labels.len() <= HEAD_OPTIONS) };
            let floor = if rules.floor { self.settings.noul_floor } else { 0.0 };
            out.push(answer::answer(q, &reads, *t, prep.input_tokens, Some(&self.head), floor, rules.idk.then_some(self.settings.idk_below)));
        }
        Ok(out)
    }
}
