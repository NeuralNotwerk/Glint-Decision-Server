//! The h2o family: h2oai/h2o-lightning-4b (Apache-2.0), a decision model on
//! the Qwen3.5-4B text trunk, read two-way.
//!
//! - prompt: `prompt.rs`, token for token the release's. A chat prompt with
//!   lettered options, one a question.
//! - graph: the shared trunk (`family::qwen35`), read another way: the eight attention layers see the whole prompt, the answer is the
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

use super::qwen35::graph::{Model, ReadOut, Spec, Use};
use super::qwen35::media::{split, Reader, Sight};
use super::qwen35::tokenizer::{Encode, Tokenizer};
use super::vision::Bounds;
use super::{Family, Loaded, Prepared, Source, Text, Visual};
use crate::backend::{Buffer, Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::media::decode::{Alpha, Look};
use crate::model::{Level, LinearRef, Trace};
use answer::{Head, Rule};
use anyhow::{anyhow, bail, Result};
use prompt::{Codec, Shown};
use serde_json::{json, Map, Value};
use settings::{Mode, Settings};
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

/// The trunk as this family uses it: attention both ways, read from the vocabulary, with the hidden state after each of
/// `taps` layers.
pub fn uses(taps: Vec<usize>) -> Use {
    Use { who: "the h2o family (Qwen3.5 trunk with full attention, read from the vocabulary)", full_attention: true, branch: false, read: ReadOut::Vocabulary, taps }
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
        // the release pins transformers 5.19, which splits by the file's own pattern
        let tok = Tokenizer::load(src.release, &["tokenizer/tokenizer.json", "tokenizer.json"])?;
        let settings = settings(src, &arch)?;
        // the release's vLLM opens a picture upright and on white
        let look = Look { upright: true, alpha: Alpha::Any };
        let reader = |pixels: usize, most: usize| Ok::<_, anyhow::Error>(Reader::new(&tok, Bounds { image_pixels: (65_536, pixels), ..Bounds::QWEN35 }, false, Some(most))?.opened(look));
        let readers = settings.pictures.as_ref().map(|p| Ok::<_, anyhow::Error>([reader(p.pixels, p.most)?, reader(p.reread_pixels, p.most)?])).transpose()?;
        Ok(Box::new(H2oText { tok, settings, readers, max_tokens }))
    }
    /// Measured on the release in 8 bits, plain and equalised: 14 correct runs are at worst 0.0105 from float32 in the mean
    /// with 1.5% of decisions changed, and two runs of one file 0.0147 and 2.3% apart. The floor rule moves a yes/no answer
    /// under 0.801 sure to 0.801 or 0.199, so a near tie jumps by 0.602, in up to 4 answers of 292: the 99th percentile and
    /// the largest have to allow that and judge little here (without the jumps they are 0.039 and 0.054). The mean and the
    /// changed decisions, which every jump is one of, do the judging: twice the distance between two runs.
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.03, p99: 0.61, max: 0.61, flips: 0.046 }
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = arch(src)?;
        let spec = Spec::from_config(&arch)?;
        let head = Head::load(file, &arch["h2o"]["calhead"], spec.hidden, spec.layer_types.len())?;
        let model = Model::load(dev, file, spec, level, uses(head.layers.clone()))?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(H2oModel { model, head, sight, settings: settings(src, &arch)? }))
    }
}

impl Codec for Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Encode::encode(self, text)
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids, false).map_err(|e| anyhow!("tokenizer: {e}"))
    }
}

pub struct H2oText {
    tok: Tokenizer,
    settings: Settings,
    /// How the first and the second read of a request see its pictures.
    readers: Option<[Reader; 2]>,
    max_tokens: usize,
}

impl Text for H2oText {
    /// `sequences`: every question's prompt, then the second reads (`first`
    /// says whose). `readouts`: per question the token of each option's label,
    /// a yes/no question's positive option first, then one last entry, the
    /// reading mode (`Mode::index`). `visuals`: the pictures as the first reads show them, then, when there are
    /// second reads, the same pictures larger.
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let set = &self.settings;
        let (mode, state, pictures, asked) = prompt::parse(body, set.labels.len())?;
        let (mut shown, mut visuals) = (Shown { count: pictures.len(), ..Shown::default() }, Vec::new());
        let mut larger = Vec::new();
        if !pictures.is_empty() {
            let Some([first, again]) = &self.readers else {
                return Err(Refusal::Invalid("this model is served for text states only".into()));
            };
            if let Err(why) = &first.limits.pictures {
                return Err(Refusal::Invalid(why.clone()));
            }
            let named = Map::from_iter([("images".to_string(), Value::Array(pictures))]);
            let seen;
            (seen, visuals) = split(first.read(&self.tok, &named)?);
            shown.first = seen;
            // a picture the device cannot take this large leaves the first read's answer, as in the release
            if let Ok(seen) = again.read(&self.tok, &named) {
                let (ids, v) = split(seen);
                (shown.again, larger) = (Some(ids), v);
            }
        }
        let packed = prompt::pack(&self.tok, set, mode, state, &shown, &asked, self.max_tokens)?;
        if packed.sequences.len() > asked.len() {
            visuals.extend(larger);
        }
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
                _ if shown.count > 0 => set.pictures.as_ref().map_or(1.0, |p| p.temperature.at(a.options.len())),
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
            visuals,
        })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
        self.readers.iter_mut().flatten().for_each(|r| r.limit_rows(n));
    }
    fn media(&mut self, limits: crate::media::Limits) {
        self.readers.iter_mut().flatten().for_each(|r| r.set(limits.clone()));
    }
    fn capabilities(&self) -> Value {
        let media = self.readers.as_ref().map_or(json!({"served": false}), |r| r[0].capabilities());
        json!({"question_types": ["noul", "choice", "score"], "max_tokens": self.max_tokens, "media": media})
    }
}

pub struct H2oModel {
    model: Model,
    head: Head,
    sight: Sight,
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
    fn takes_media(&self) -> Result<(), String> {
        self.sight.takes_media()
    }
    fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        self.sight.values(prep, cancel)
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let n = prep.questions.len();
        if prep.sequences.len() < n || prep.readouts.len() != n {
            bail!("an h2o request has a prompt a question, not {} for {n}", prep.sequences.len());
        }
        let (first, second) = prep.sequences.split_at(n);
        // the second reads show the pictures again, larger: the second half of the list
        let (small, large) = prep.visuals.split_at(if second.is_empty() { prep.visuals.len() } else { prep.visuals.len() / 2 });
        let small_features = self.sight.see(small, cancel)?;
        let large_features = std::cell::OnceCell::new();
        let pictures = self.settings.pictures.as_ref().filter(|_| !small.is_empty()).map(|p| p.reread_below);
        let mut out = Vec::with_capacity(n);
        for (k, ((_, q), t)) in prep.questions.iter().zip(&prep.temperatures).enumerate() {
            let Some((mode, options)) = prep.readouts[k].split_last() else { bail!("question {k} has no readout") };
            let rules = Mode::from_index(mode[0]).ok_or_else(|| anyhow!("reading mode {mode:?}"))?.rules();
            let labels: Vec<i32> = options.iter().map(|o| o[0] as i32).collect();
            let mut pass = |ids: &[u32], features: Option<&Buffer>, visuals: &[Visual]| {
                let placed = self.sight.place_these(features, visuals, ids)?;
                let ids: Vec<i32> = ids.iter().map(|i| *i as i32).collect();
                self.model.forward_tapped(&ids, &labels, placed.as_ref(), cancel, trace.as_mut().map(|t| &mut **t as Trace))
            };
            let (logits, residual) = pass(&first[k].ids, small_features.as_ref(), small)?;
            let rule = Rule { question: q, t: *t, input_tokens: prep.input_tokens, mode: rules, head: &self.head, noul_floor: self.settings.noul_floor, idk_below: self.settings.idk_below, pictures };
            out.push(rule.answer(&logits, &residual, || match second.iter().find(|s| s.first == k) {
                Some(s) if s.ids == first[k].ids => Ok(Some(logits.clone())), // pictures already at their own size
                Some(s) => {
                    if large_features.get().is_none() {
                        let _ = large_features.set(self.sight.see(large, cancel)?);
                    }
                    Ok(Some(pass(&s.ids, large_features.get().and_then(Option::as_ref), large)?.0))
                }
                None => Ok(None),
            })?);
        }
        Ok(out)
    }
}
