//! The d3 family: vllm-sr/d3-mini and the releases of the same format
//! (`d3-code-readout-v1`: d3-nano, d3-lite, d3-edge, grafanalabs/gavel-1-nano),
//! Apache-2.0. A request's pictures and videos head the user turn (`qwen35::media`).
//!
//! - prompt: `prompt.rs`, the Qwen chat template around a state, one question
//!   and its options, each under a one-token code (`A`, `B`, ..., `JT`).
//!   Control tokens spelled out in a caller's text are read as characters.
//! - graph: the shared trunk (`family::qwen35`), whatever its size and the
//!   order of its layers. The attention layers see the whole prompt, the
//!   gated delta nets run forward: one pass per question.
//! - read-out: the last token's hidden state against a separate 255-row
//!   matrix, one row per code; the softmax over the question's options.
//! - a `score` is the expected level, the sum of level x probability.
//!
//! The release folder holds `config.json`, `decision_config.json`,
//! `tokenizer.json` and `tokenizer_config.json`. A model file carries the
//! first two in its manifest (`arch`, the second under `decision`).

pub mod prompt;

use super::qwen35::graph::{Ask, Model, ReadOut, Spec, Use};
use super::qwen35::media::{split, Reader, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::{Encode, Tokenizer};
use prompt::Controls;
use super::vision::{Bounds, Fit};
use super::{Family, Kind, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use crate::readout::fsum;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;

pub struct D3;

/// The release's `config.json` with its `decision_config.json` under `decision`, which is what a manifest's `arch` holds.
fn arch(src: &Source) -> Result<Value> {
    if let Some(a) = src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        return Ok(a);
    }
    let mut a = src.read("config.json")?;
    a["decision"] = src.read("decision_config.json")?;
    Ok(a)
}

/// The text trunk of the release's config.
pub fn spec(arch: &Value) -> Result<Spec> {
    Spec::from_config(&arch["text_config"])
}

/// What `decision_config.json` says of the prompt and the read-out.
#[derive(Debug)]
pub struct Decision {
    /// The options' codes, in order; code `i` is read by head row `i`.
    pub codes: Vec<String>,
    pub token_ids: Vec<u32>,
    pub temperature: f64,
    /// The attention layers see the whole prompt.
    pub full_attention: bool,
    /// The release's own limit on one question's prompt, when it has one.
    pub max_length: Option<usize>,
}

impl Decision {
    /// Refuses what this family does not run, so that another release is not misread.
    pub fn from_config(arch: &Value) -> Result<Decision> {
        let d = &arch["decision"];
        let is = |key: &str, want: &str, default: &str| -> Result<()> {
            let got = d[key].as_str().unwrap_or(default);
            if got != want {
                bail!("decision_config.json: {key} {got:?} is not served (only {want:?})");
            }
            Ok(())
        };
        if d["format_version"].as_u64() != Some(1) {
            bail!("decision_config.json: format_version {} is not served (only 1)", d["format_version"]);
        }
        is("format_id", prompt::FORMAT, "")?;
        is("prompt", "d3", "d3")?;
        is("pooling", "last", "last")?;
        let full_attention = match d["attention_mode"].as_str().unwrap_or("causal") {
            "noncausal_full_attention" => true,
            "causal" => false,
            other => bail!("decision_config.json: attention_mode {other:?} is not served"),
        };
        let temperature = d["temperature"].as_f64().unwrap_or(1.0);
        if !(temperature.is_finite() && temperature > 0.0) {
            bail!("decision_config.json: the temperature must be finite and above zero, not {temperature}");
        }
        let list = |key: &str| d[key].as_array().filter(|a| a.len() == prompt::MAX_OPTIONS).ok_or_else(|| anyhow!("decision_config.json: {key} must list {}", prompt::MAX_OPTIONS));
        let codes = list("codes")?.iter().map(|v| v.as_str().map(str::to_string)).collect::<Option<Vec<_>>>();
        let token_ids = list("token_ids")?.iter().map(|v| v.as_u64().and_then(|i| u32::try_from(i).ok())).collect::<Option<Vec<_>>>();
        Ok(Decision {
            codes: codes.ok_or_else(|| anyhow!("decision_config.json: codes are texts"))?,
            token_ids: token_ids.ok_or_else(|| anyhow!("decision_config.json: token_ids are token ids"))?,
            temperature,
            full_attention,
            max_length: d["max_length"].as_u64().filter(|n| *n > 0).map(|n| n as usize),
        })
    }
}

/// `d3_runtime.py`'s processor settings: pictures of up to 1.6 megapixels; video at two frames a second, at least 4 and
/// at most 32, each of up to 200,704 pixels.
const BOUNDS: Bounds = Bounds {
    image_pixels: (65_536, 1_638_400),
    video_pixels: (4_096, 200_704 * 32),
    video_fps: 2.0,
    frames: (4, 32),
    frame_tokens: Some(200_704 / 1024),
    clip_marks: true,
    even: true,
    fit: Fit::Torch,
};
/// The most tokens all videos of a request may take (`VIDEO_MAX_TOKENS`).
const VIDEO_TOKENS: usize = 16_384;

/// The trunk as this family uses it: one chain a question, read by a head of its own.
pub fn uses(full_attention: bool) -> Use {
    Use { who: "the d3 family (Qwen3.5 trunk read by a code matrix)", full_attention, branch: false, read: ReadOut::Classes(prompt::MAX_OPTIONS), taps: Vec::new() }
}

/// `d3.caller_control_tokens` of the `arch`: `text` (the default, the publisher's server) or `release` (the package).
fn controls(arch: &Value) -> Result<Controls> {
    match &arch["d3"]["caller_control_tokens"] {
        Value::Null => Ok(Controls::Text),
        Value::String(s) if s == "text" => Ok(Controls::Text),
        Value::String(s) if s == "release" => Ok(Controls::Release),
        other => bail!("d3.caller_control_tokens is \"text\" or \"release\", not {other}"),
    }
}

impl Family for D3 {
    fn name(&self) -> &'static str {
        "d3"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["qwen3_5"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(D3Text::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = arch(src)?;
        let decision = Decision::from_config(&arch)?;
        let model = Model::load(dev, file, spec(&arch)?, level, uses(decision.full_attention))?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(D3Model { model, sight }))
    }
    /// Not measured for this family yet: SenseNova's, which runs the same
    /// trunk and attention at the same size (`docs/d3.md`, "Not done").
    fn answer_holds(&self, float_bits: u32) -> crate::check::Tolerance {
        super::sensenova::SenseNova.answer_holds(float_bits)
    }
}

pub struct D3Text {
    tok: Tokenizer,
    controls: Controls,
    decision: Decision,
    max_tokens: usize,
    reader: Reader,
}

impl D3Text {
    pub fn load(src: &Source, max_tokens: usize) -> Result<D3Text> {
        let arch = arch(src)?;
        spec(&arch)?;
        let decision = Decision::from_config(&arch)?;
        // the release pins transformers 5.17.0, whose tokenizer is not `tokenizer.json` as it stands
        let tok = Tokenizer::load(src.release, &["tokenizer.json"])?.split_as_qwen2()?.with_added_tokens(&src.read("tokenizer_config.json")?)?;
        for t in prompt::TEMPLATE_TOKENS {
            tok.token_id(t).ok_or_else(|| anyhow!("the tokenizer has no {t:?}, which the prompt needs"))?;
        }
        // the release's `answer_codes` check: every code is one token, the one its head row was trained for
        for (code, id) in decision.codes.iter().zip(&decision.token_ids) {
            if tok.encode(code)? != [*id] {
                bail!("the tokenizer does not give code {code:?} as token {id}");
            }
        }
        // the trunk's positions end here; the release has no limit of its own unless it says so
        let longest = arch["text_config"]["max_position_embeddings"].as_u64().map_or(usize::MAX, |n| n as usize);
        let max_tokens = max_tokens.min(longest).min(decision.max_length.unwrap_or(usize::MAX));
        let reader = Reader::new(&tok, BOUNDS, true, None)?;
        Ok(D3Text { reader, tok, controls: controls(&arch)?, decision, max_tokens })
    }
}

/// `_confidence`: one minus the entropy of the distribution over the entropy of an even one.
fn confidence(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 1.0;
    }
    let entropy = -fsum(p.iter().filter(|v| **v > 0.0).map(|v| v * v.ln()));
    (1.0 - entropy / (p.len() as f64).ln()).clamp(0.0, 1.0)
}

/// `product_answer`: the release's answer object.
fn answer(q: &Question, p: &[f64]) -> Value {
    match q {
        // the options are "false", then "true"
        Question::Noul { .. } => json!({"type": "noul", "noul": p[1]}),
        Question::Choice { criteria, .. } => {
            let best = (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best });
            let probabilities: Map<String, Value> = criteria.iter().zip(p).map(|((name, _), v)| (name.clone(), json!(v))).collect();
            json!({"type": "choice", "choice": criteria[best].0, "probabilities": probabilities, "confidence": confidence(p)})
        }
        Question::Score { criteria, .. } => {
            let score = fsum(p.iter().enumerate().map(|(level, v)| level as f64 * v));
            let probabilities: Map<String, Value> = p.iter().enumerate().map(|(i, v)| (i.to_string(), json!(v))).collect();
            let legend: Map<String, Value> = criteria.iter().enumerate().map(|(i, t)| (i.to_string(), json!(t))).collect();
            json!({"type": "score", "score": score, "probabilities": probabilities, "confidence": confidence(p), "legend": legend})
        }
        _ => crate::readout::answer(q, p),
    }
}

impl Text for D3Text {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body)?;
        let (shown, visuals) = split(self.reader.read(&self.tok, crate::contract::body_object(body)?)?);
        let video: usize = visuals.iter().filter(|v| v.kind == Kind::Video).map(|v| v.tokens).sum();
        if video > VIDEO_TOKENS {
            return Err(Refusal::Invalid(format!("the videos take {video} tokens; this model takes at most {VIDEO_TOKENS} a request: send fewer or shorter videos")));
        }
        let sequences = prompt::pack(&self.tok, self.controls, &shown, &state, &asked, &self.decision.codes, self.max_tokens)?;
        self.reader.only_ours(&sequences, &visuals)?;
        Ok(Prepared {
            input_tokens: sequences.iter().map(|s| s.ids.len()).sum(),
            sequences,
            readouts: asked.iter().map(|a| (0..a.options.len() as u32).map(|row| vec![row]).collect()).collect(),
            slot_readouts: Vec::new(),
            temperatures: vec![self.decision.temperature; asked.len()],
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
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
        json!({"question_types": ["noul", "choice", "score"], "max_tokens": self.max_tokens, "media": self.reader.capabilities()})
    }
    fn answer(&self, q: &Question, p: &[f64]) -> Value {
        answer(q, p)
    }
}

pub struct D3Model {
    pub model: Model,
    sight: Sight,
}

impl Loaded for D3Model {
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
        let features = self.sight.features(prep, cancel)?;
        let mut out = Vec::with_capacity(prep.sequences.len());
        for ((seq, rows), temperature) in prep.sequences.iter().zip(&prep.readouts).zip(&prep.temperatures) {
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let placed = self.sight.place(features.as_ref(), prep, &seq.ids)?;
            let rows: Vec<i32> = rows.iter().flatten().map(|r| *r as i32).collect();
            let logits = self.model.forward_with(&ids, &[seq.ends[0] as i32], Ask::Head(&rows), placed.as_ref(), cancel, trace.as_mut().map(|t| &mut **t as Trace))?;
            out.push(softmax(&logits, *temperature)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Value {
        let codes: Vec<String> = (0..255).map(|i| format!("c{i}")).collect();
        json!({"decision": {
            "format_version": 1, "format_id": "d3-code-readout-v1", "prompt": "d3", "codes": codes, "token_ids": (0..255).collect::<Vec<u32>>(),
            "temperature": 1.0, "attention_mode": "noncausal_full_attention", "pooling": "last", "max_length": null,
        }})
    }

    #[test]
    fn a_release_of_another_kind_is_refused() {
        let d = Decision::from_config(&config()).unwrap();
        assert!(d.full_attention && d.max_length.is_none() && d.codes.len() == 255);
        let with = |k: &str, v: Value| {
            let mut c = config();
            c["decision"][k] = v;
            Decision::from_config(&c)
        };
        assert!(!with("attention_mode", json!("causal")).unwrap().full_attention);
        assert_eq!(with("max_length", json!(4096)).unwrap().max_length, Some(4096));
        // d3.1-nano's mask is another graph
        assert!(with("attention_mode", json!("prefix_bidir")).unwrap_err().to_string().contains("prefix_bidir"));
        for (k, v) in [("format_id", json!("other")), ("format_version", json!(2)), ("pooling", json!("mean")), ("temperature", json!(0)), ("codes", json!(["A"]))] {
            assert!(with(k, v).unwrap_err().to_string().contains(k), "{k}");
        }
    }

    #[test]
    fn caller_control_tokens_are_text_unless_the_arch_says_release() {
        let of = |v: Value| controls(&json!({"d3": {"caller_control_tokens": v}}));
        assert_eq!(controls(&config()).unwrap(), Controls::Text);
        assert_eq!(of(json!("text")).unwrap(), Controls::Text);
        assert_eq!(of(json!("release")).unwrap(), Controls::Release);
        assert!(of(json!("escape")).is_err() && of(json!(true)).is_err());
    }

    #[test]
    fn answers_as_the_release_gives_them() {
        // `product_answer` of d3_runtime.py on the same probabilities, in CPython
        let near = |v: &Value, want: f64| assert!((v.as_f64().unwrap() - want).abs() < 1e-12, "{v} {want}");
        let score = Question::Score { instructions: String::new(), criteria: vec!["a".into(), "b".into(), "c".into()] };
        let a = answer(&score, &[0.2, 0.5, 0.3]);
        near(&a["score"], 1.1);
        near(&a["confidence"], 0.06276943678387048);
        assert_eq!(a["legend"], json!({"0": "a", "1": "b", "2": "c"}));
        let choice = Question::Choice { instructions: String::new(), criteria: vec![("x".into(), None), ("y".into(), None)] };
        let a = answer(&choice, &[0.5, 0.5]);
        assert_eq!(a["choice"], "x");
        near(&a["confidence"], 0.0);
        let only = Question::Choice { instructions: String::new(), criteria: vec![("x".into(), None)] };
        near(&answer(&only, &[1.0])["confidence"], 1.0);
        near(&answer(&choice, &[1.0, 0.0])["confidence"], 1.0);
        near(&answer(&Question::Noul { instructions: String::new(), criteria: None }, &[0.25, 0.75])["noul"], 0.75);
    }
}
