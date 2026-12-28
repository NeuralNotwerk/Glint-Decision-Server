//! The pplx family: perplexity-ai/pplx-decider-flash-v1.3 (Apache-2.0) and
//! the releases built like it, text requests only.
//!
//! - prompt: `prompt.rs`, both of the releases' protocols: version 4 (v1.3,
//!   grafanalabs/gavel-1-flash), one sequence per question, and version 3
//!   (v1.2, HAL-X-AI/THX-02, inclusionAI/LemonDecider), every question in one.
//! - graph: the project's one Qwen3.5 trunk (`family::qwen35`) with
//!   full attention and a head of its own. Nothing of it is here.
//! - read-out: a 255-row linear head without bias on the hidden state at
//!   each question's marker, over one temperature, a softmax over the
//!   question's own options.
//!
//! A model file's manifest carries `arch`: the text config, and `decision`
//! with the protocol, temperature, limits and answer codes. Without it the
//! same is read from the release folder, in any of the relatives' layouts.

pub mod prompt;

use super::qwen35::graph::{Ask, Model, ReadOut, Spec, Use};
use super::qwen35::media::{split, Reader, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::vision::Bounds;
use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use crate::readout::fsum;
use anyhow::{anyhow, bail, Context, Result};
use prompt::{Prompt, Protocol, Rules, MAX_OPTIONS};
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;

pub struct Pplx;

/// What the family needs to know of a release.
#[derive(Debug)]
struct Settings {
    text_config: Value,
    rules: Rules,
    temperature: f64,
    codes: Vec<String>,
    token_ids: Vec<u32>,
}

impl Settings {
    fn load(src: &Source) -> Result<Settings> {
        match src.manifest.and_then(|m| m.arch.as_ref()).filter(|a| a.is_object()) {
            Some(arch) => Settings::from_arch(arch).context("the model file's `arch`"),
            None => {
                let optional = |name: &str| if src.release.join(name).is_file() { src.read(name) } else { Ok(Value::Null) };
                let arch = arch_of_release(&src.read("config.json")?, &optional("joint_config.json")?, &optional("decision_config.json")?)?;
                Settings::from_arch(&arch).with_context(|| src.release.display().to_string())
            }
        }
    }

    fn from_arch(arch: &Value) -> Result<Settings> {
        let d = &arch["decision"];
        if d["attention_mode"].as_str() != Some("noncausal_full_attention") {
            bail!("attention_mode {}: only noncausal_full_attention is served", d["attention_mode"]);
        }
        if d["pooling"].as_str().unwrap_or("last") != "last" {
            bail!("pooling {} is not served", d["pooling"]);
        }
        let temperature = d["temperature"].as_f64().unwrap_or(f64::NAN);
        if !(temperature.is_finite() && temperature > 0.0) {
            bail!("the temperature must be finite and greater than zero, not {}", d["temperature"]);
        }
        let list = |k: &str| d[k].as_array().ok_or_else(|| anyhow!("`{k}` missing"));
        let max_length = d["max_length"].as_u64().filter(|n| *n > 0).ok_or_else(|| anyhow!("`max_length` missing"))? as usize;
        Ok(Settings {
            text_config: arch["text_config"].clone(),
            rules: Rules { protocol: Protocol::of(d["protocol"].as_u64())?, max_length, strict: d["strict"].as_bool() == Some(true) },
            temperature,
            codes: list("codes")?.iter().map(|c| c.as_str().map(str::to_string).ok_or_else(|| anyhow!("an answer code is not text"))).collect::<Result<_>>()?,
            token_ids: list("token_ids")?.iter().map(|c| c.as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("a token id is not a number"))).collect::<Result<_>>()?,
        })
    }
}

/// A release folder's configuration files as the manifest's `arch`
/// (`calib/pplx/dq.py` writes the same): pplx and gavel keep the decision
/// settings beside a plain Qwen3.5 config, THX-02 nests that config, and
/// LemonDecider keeps everything in one.
fn arch_of_release(config: &Value, joint: &Value, decision: &Value) -> Result<Value> {
    let lemon = config["model_type"].as_str() == Some("lemondecider_decision");
    let (joint, d) = if lemon { (&config["joint_readout"], config) } else { (joint, decision) };
    let backbone = config.get("backbone_config").unwrap_or(config);
    let version = joint["version"].as_u64();
    let template = match Protocol::of(version)? {
        Protocol::Joint => "joint-question-inline-readout-v1",
        Protocol::Chunked => "joint-chunked-readout-v1",
    };
    if joint["template"].as_str() != Some(template) || joint["marker"].as_str() != Some(prompt::MARKER) {
        bail!("protocol version {version:?} with template {} and marker {}", joint["template"], joint["marker"]);
    }
    // the releases' own defaults: `DEFAULT_MAX_LENGTH`, or LemonDecider's `max_input_length`
    let max_length = config["max_input_length"].as_u64().unwrap_or(if version == Some(4) { 32768 } else { 262144 });
    Ok(json!({
        "model_type": "pplx_decider",
        "text_config": backbone["text_config"],
        "decision": {
            "protocol": version, "attention_mode": d["attention_mode"], "pooling": d["pooling"], "temperature": d["temperature"],
            "max_length": max_length, "strict": lemon, "codes": d["codes"], "token_ids": d["token_ids"],
        },
    }))
}

/// The release's picture settings, `decision_config.json`'s: its pixel budget (`LEGACY_MAX_PIXELS` for a checkpoint that
/// names none) and LemonDecider's most pictures a request. Read from the release folder; the manifests have neither.
fn pictures(decision: &Value) -> (Bounds, Option<usize>) {
    let most = |keys: [&str; 2]| keys.iter().find_map(|k| decision[*k].as_u64()).map(|n| n as usize);
    let bounds = Bounds { image_pixels: (65_536, most(["max_pixels", "max_image_pixels"]).unwrap_or(262_144)), ..Bounds::QWEN35 };
    (bounds, most(["max_images", "max_images"]))
}

impl Family for Pplx {
    fn name(&self) -> &'static str {
        "pplx"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["pplx_decider"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        let s = Settings::load(src)?;
        Spec::from_config(&s.text_config)?;
        // the releases pin transformers 5.17.0
        let tok = Tokenizer::load(src.release, &["tokenizer.json"])?.split_as_qwen2()?;
        let max_tokens = max_tokens.min(s.rules.max_length);
        let decision = if src.release.join("decision_config.json").is_file() { src.read("decision_config.json")? } else { Value::Null };
        let (bounds, most) = pictures(&decision);
        let reader = Reader::new(&tok, bounds, false, most)?;
        Ok(Box::new(PplxText { reader, prompt: Prompt::new(tok, s.rules, s.codes, &s.token_ids)?, temperature: s.temperature, max_tokens }))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let spec = Spec::from_config(&Settings::load(src)?.text_config)?;
        let model = Model::load(dev, file, spec, level, uses())?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        Ok(Box::new(PplxModel { model, sight }))
    }
    // `answer_holds`: the default, d1's. The real pplx-decider-flash v1.3 in 8 bits is inside it against float32 on 185 held-out
    // answers (CUDA mean 0.0043, 99th percentile 0.030, largest 0.042, none changed; Vulkan 0.0044, 0.039, 0.052, 0.5%). On 120
    // `score` answers alone, whose largest option is often a near tie, 2.5% to 3.3% change, over its 2%.
}

/// The trunk as this family uses it: full attention, whole sequences, read by the separate head.
pub fn uses() -> Use {
    Use { who: "the pplx family (Qwen3.5 trunk with full attention and a 255-row read-out)", full_attention: true, branch: false, read: ReadOut::Classes(MAX_OPTIONS), taps: Vec::new() }
}

pub struct PplxText {
    pub prompt: Prompt<Tokenizer>,
    pub temperature: f64,
    pub max_tokens: usize,
    reader: Reader,
}

impl Text for PplxText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, asked) = prompt::parse(body, &self.prompt.rules)?;
        let (shown, visuals) = split(self.reader.read(&self.prompt.tok, crate::contract::body_object(body)?)?);
        let packed = self.prompt.pack(&shown, &state, &asked, self.max_tokens)?;
        self.reader.only_ours(&packed.sequences, &visuals)?;
        Ok(Prepared {
            sequences: packed.sequences,
            readouts: asked.iter().map(|a| (0..a.options.len() as u32).map(|i| vec![i]).collect()).collect(),
            slot_readouts: Vec::new(),
            temperatures: vec![self.temperature; asked.len()],
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            input_tokens: packed.input_tokens,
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

/// The release's `protocol.answer`.
fn answer(q: &Question, p: &[f64]) -> Value {
    let total = fsum(p.iter().copied());
    let p: Vec<f64> = p.iter().map(|v| v / total).collect();
    let n = p.len();
    let best = (1..n).fold(0, |b, i| if p[i] > p[b] { i } else { b });
    match q {
        Question::Choice { criteria, .. } => {
            let even = 1.0 / n as f64;
            let confidence = if n == 1 { 1.0 } else { ((p[best] - even) / (1.0 - even)).clamp(0.0, 1.0) };
            let probabilities: Map<String, Value> = criteria.iter().zip(&p).map(|((k, _), v)| (k.clone(), json!(v))).collect();
            json!({"type": "choice", "choice": criteria[best].0, "probabilities": probabilities, "confidence": confidence})
        }
        Question::Score { criteria, .. } => {
            let distance = fsum(p.iter().enumerate().map(|(i, v)| v * i.abs_diff(best) as f64));
            let middle = (n - 1) as f64 / 2.0;
            let baseline = fsum((0..n).map(|i| (i as f64 - middle).abs())) / n as f64;
            let probabilities: Map<String, Value> = p.iter().enumerate().map(|(i, v)| (i.to_string(), json!(v))).collect();
            // the levels as the caller wrote them (`prompt::ask` keeps them as JSON)
            let legend: Map<String, Value> = criteria.iter().enumerate().map(|(i, l)| (i.to_string(), serde_json::from_str(l).unwrap_or_else(|_| json!(l)))).collect();
            json!({
                "type": "score", "score": fsum(p.iter().enumerate().map(|(i, v)| i as f64 * v)), "legend": legend,
                "probabilities": probabilities, "confidence": (1.0 - distance / baseline).max(0.0),
            })
        }
        // false, then true
        _ => json!({"type": "noul", "noul": p[1]}),
    }
}

pub struct PplxModel {
    pub model: Model,
    sight: Sight,
}

impl Loaded for PplxModel {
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
        let mut out = Vec::with_capacity(prep.questions.len());
        for seq in &prep.sequences {
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let rows: Vec<i32> = seq.ends.iter().map(|e| *e as i32).collect();
            let asked = seq.first..seq.first + rows.len();
            let placed = self.sight.place(features.as_ref(), prep, &seq.ids)?;
            // every row is scored for as many classes as its longest question has options
            let widest = prep.readouts[asked.clone()].iter().map(Vec::len).max().unwrap_or(0);
            let classes: Vec<i32> = (0..widest as i32).collect();
            let logits = self.model.forward_with(&ids, &rows, Ask::Head(&classes), placed.as_ref(), cancel, trace.as_mut().map(|t| &mut **t as Trace))?;
            for (k, row) in asked.zip(logits.chunks(widest)) {
                out.push(softmax(&row[..prep.readouts[k].len()], prep.temperatures[k])?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision() -> Value {
        json!({"attention_mode": "noncausal_full_attention", "pooling": "last", "temperature": 1.33, "codes": ["A"], "token_ids": [32]})
    }
    fn joint(version: u64) -> Value {
        json!({"version": version, "template": if version == 4 { "joint-chunked-readout-v1" } else { "joint-question-inline-readout-v1" }, "marker": "<|fim_suffix|>"})
    }

    #[test]
    fn every_relative_s_folder_gives_the_same_settings() {
        let text = json!({"model_type": "qwen3_5_text"});
        let load = |c: Value, j: Value, d: Value| Settings::from_arch(&arch_of_release(&c, &j, &d).unwrap()).unwrap();
        let v13 = load(json!({"model_type": "qwen3_5", "text_config": text}), joint(4), decision());
        assert_eq!(v13.rules, prompt::tests::V4);
        assert_eq!((v13.temperature, v13.text_config.clone()), (1.33, text.clone()));
        let thx = load(json!({"model_type": "thx02", "backbone_config": {"text_config": text}}), joint(3), decision());
        assert_eq!((thx.rules, thx.text_config), (prompt::tests::V3, text.clone()));
        let mut lemon = decision();
        lemon["model_type"] = json!("lemondecider_decision");
        lemon["joint_readout"] = joint(3);
        lemon["max_input_length"] = json!(8192);
        lemon["text_config"] = text;
        let lemon = load(lemon, Value::Null, Value::Null);
        assert_eq!((lemon.rules.max_length, lemon.rules.strict, lemon.rules.protocol), (8192, true, Protocol::Joint));
    }

    #[test]
    fn a_release_says_how_large_a_picture_it_reads() {
        assert_eq!(pictures(&json!({"max_pixels": 1638400})).0.image_pixels, (65_536, 1_638_400));
        assert_eq!(pictures(&Value::Null), (Bounds { image_pixels: (65_536, 262_144), ..Bounds::QWEN35 }, None));
        // LemonDecider
        let (b, n) = pictures(&json!({"max_images": 4, "min_image_pixels": 65536, "max_image_pixels": 1638400}));
        assert_eq!((b.image_pixels.1, n), (1_638_400, Some(4)));
    }

    #[test]
    fn a_release_that_reads_otherwise_is_refused() {
        let c = json!({"model_type": "qwen3_5", "text_config": {}});
        assert!(arch_of_release(&c, &joint(5), &decision()).is_err());
        assert!(arch_of_release(&c, &Value::Null, &decision()).is_err());
        let mut other = joint(4);
        other["marker"] = json!("<|fim_pad|>");
        assert!(arch_of_release(&c, &other, &decision()).is_err());
        for (k, v) in [("attention_mode", json!("causal")), ("pooling", json!("mean")), ("temperature", json!(0.0))] {
            let mut d = decision();
            d[k] = v;
            assert!(Settings::from_arch(&arch_of_release(&c, &joint(4), &d).unwrap()).is_err(), "{k}");
        }
    }

    #[test]
    fn answers_as_the_release_shapes_them() {
        let noul = Question::Noul { instructions: String::new(), criteria: None };
        assert_eq!(answer(&noul, &[0.25, 0.75]), json!({"type": "noul", "noul": 0.75}));
        let choice = |n: usize| Question::Choice { instructions: String::new(), criteria: (0..n).map(|i| (format!("o{i}"), None)).collect() };
        assert_eq!(answer(&choice(2), &[0.25, 0.75]), json!({"type": "choice", "choice": "o1", "probabilities": {"o0": 0.25, "o1": 0.75}, "confidence": 0.5}));
        assert_eq!(answer(&choice(1), &[1.0])["confidence"], json!(1.0));
        // a tie goes to the first
        assert_eq!(answer(&choice(2), &[0.5, 0.5])["choice"], "o0");
        let score = Question::Score { instructions: String::new(), criteria: vec!["\"low\"".into(), "{\"k\":1}".into(), "null".into()] };
        // 1 - (0.25 + 0.25) / (2 / 3)
        assert_eq!(
            answer(&score, &[0.25, 0.5, 0.25]),
            json!({"type": "score", "score": 1.0, "legend": {"0": "low", "1": {"k": 1}, "2": null}, "probabilities": {"0": 0.25, "1": 0.5, "2": 0.25}, "confidence": 0.25})
        );
    }
}
