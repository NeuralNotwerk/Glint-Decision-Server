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
//!
//! The omni checkpoints (`lfm3_omni`: d1-Omni-2B) are the same trunk, vision
//! tower, prompt and read-out beside an audio encoder, which gds does not
//! have: they are served for text, pictures and video, and a request with
//! audio is refused (`docs/d1-omni.md`).

pub mod graph;
pub mod prompt;
pub mod tower;
pub mod vision;

use super::{Family, Loaded, Prepared, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{body_object, parse_questions_of, Question, Refusal, Types};
use crate::media;
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use crate::readout::{probabilities, Calibration, INSTANCES};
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
        &["lfm3", "lfm3_vl", "lfm3_omni"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(D1Text::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let arch = src.arch()?;
        let spec = Spec::from_config(&arch)?;
        let model = Model::load(dev, file, spec, level)?;
        // The vision section: in the model file, or a file of its own. A
        // server without one, or on a backend without the vision operations,
        // serves text and says why it refuses media.
        let tower = match tower::TowerSpec::from_config(&arch)? {
            None => Err("this model has no vision tower".to_string()),
            Some(ts) => {
                let own = tower::has_section(file);
                match (own, src.vision) {
                    (false, None) => Err("this server was started without the model's vision weights (give --vision <file>; calib/vision_pack.py writes it)".to_string()),
                    (true, Some(_)) => anyhow::bail!("the model file has a vision section and --vision names another: give one"),
                    (true, None) => tower::Tower::load(dev, file, ts).map_err(|e| format!("{e:#}")),
                    (false, Some(path)) => {
                        let st = SafeTensors::open(path)?;
                        if !tower::has_section(&st) {
                            anyhow::bail!("{}: no vision section (no `vision.*` tensors)", path.display());
                        }
                        same_model(&st, &arch).map_err(|e| anyhow!("{}: {e}", path.display()))?;
                        tower::Tower::load(dev, &st, ts).map_err(|e| format!("{e:#}"))
                    }
                }
            }
        };
        let id = |key: &str| arch[key].as_u64().map(|v| v as u32);
        Ok(Box::new(D1Model { model, tower, placeholders: [id("image_token_id"), id("video_token_id")] }))
    }
}

/// Whether a vision file of its own was made from the model being served, as
/// far as its manifest tells: d1-2B's and d1-Omni-2B's towers have the same
/// names and shapes and different weights, so the wrong one would load.
fn same_model(vision: &SafeTensors, arch: &Value) -> Result<()> {
    let manifest: Value = vision.metadata.get("manifest").and_then(|m| serde_json::from_str(m).ok()).unwrap_or(Value::Null);
    match (manifest["arch"]["model_type"].as_str(), arch["model_type"].as_str()) {
        (Some(v), Some(m)) if v != m => anyhow::bail!("the vision section is of a `{v}` model; the model served is `{m}`"),
        _ => Ok(()),
    }
}

/// The release's tokenizer (`tokenizer.json`), as the `tokenizers` crate loads it.
pub struct HfTokenizer(tokenizers::Tokenizer);

impl HfTokenizer {
    /// `tokenizer.json` of a release folder, set to encode text as it is given.
    pub fn open(release: &std::path::Path) -> Result<HfTokenizer> {
        let path = release.join("tokenizer.json");
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(HfTokenizer(tok))
    }
}

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn spans(&self, text: &str) -> Result<Vec<(u32, usize, usize)>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().iter().zip(enc.get_offsets()).map(|(id, (a, b))| (*id, *a, *b)).collect())
    }
}

pub struct D1Text {
    pub prompt: Prompt<HfTokenizer>,
    pub calibration: Calibration,
    pub max_tokens: usize,
    /// The typed questions this checkpoint and tokenizer read.
    pub types: Types,
    /// Most rows the device takes in one call.
    pub max_rows: usize,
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
        let HfTokenizer(tok) = HfTokenizer::open(release)?;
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
        let mut prompt = Prompt::new(HfTokenizer(tok), &specials, &bos, &spec.lead, spec.codes, spec.set_size)?;
        let arch = src.arch()?;
        prompt.numbers = arch["d1_numbers"].as_bool().unwrap_or(false);
        // box edges are read at their distribution's median; a checkpoint that records another reading is not served boxes
        let median = arch["d1_box_edges"].as_str().is_none_or(|e| e == "median");
        let types = Types { slots: true, boxes: if median && prompt.reads_boxes() { Some(INSTANCES) } else { None } };
        let processor = if release.join("processor_config.json").is_file() { Some(src.read("processor_config.json")?) } else { None };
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
        Ok(D1Text { prompt, calibration, max_tokens, vision, types, max_rows: usize::MAX, media: Err("media is not enabled on this server".into()) })
    }
}

impl Text for D1Text {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let obj = body_object(body)?;
        let questions = parse_questions_of(obj.get("questions"), &self.types)?;
        let state = obj.get("state").unwrap_or(&Value::Null);
        media::refuse_audio(obj)?; // said first: neither vision weights nor another server option would help
        let (visuals, markup) = if media::present(obj) {
            let Some(processor) = &self.vision else {
                return Err(Refusal::Invalid("media is not served for this model: it has no vision tower".into()));
            };
            let limits = self.media.as_ref().map_err(|why| Refusal::Invalid(why.clone()))?;
            let items = media::parse(obj, limits)?;
            processor.process(&items, limits.max_frames).map_err(Refusal::Invalid)?
        } else {
            (Vec::new(), String::new())
        };
        if let Some(most) = visuals.iter().flat_map(|v| &v.frames).map(|f| f.grid_h * f.grid_w).max().filter(|n| *n > self.max_rows) {
            return Err(Refusal::Invalid(format!(
                "a picture or frame of {most} patches after the model's resize; this device takes at most {} rows in one call (send a smaller picture)",
                self.max_rows
            )));
        }
        let qs: Vec<Question> = questions.iter().map(|(_, q)| q.clone()).collect();
        if qs.iter().any(|q| matches!(q, Question::Box { .. } | Question::Boxes { .. })) {
            let n = visuals.iter().filter(|v| !v.video).count();
            if n != 1 {
                return Err(Refusal::Invalid(format!("a box or boxes question reads exactly one picture in `media`; this request has {n}")));
            }
        }
        let sequences = self.prompt.sequences(state, &markup, &qs).map_err(Refusal::Failed)?;
        let slot_readouts = qs.iter().map(|q| self.prompt.slot_groups(q)).collect::<Result<Vec<_>>>().map_err(Refusal::Failed)?;
        // a question with one answer position is described by `readouts` as it always was
        let readouts = slot_readouts.iter().map(|s| if s.len() == 1 { (*s[0]).clone() } else { Vec::new() }).collect();
        let temperatures = qs.iter().map(|q| self.calibration.temperature(q)).collect();
        let input_tokens = sequences.iter().map(|s| s.ids.len()).sum();
        if let Some(longest) = sequences.iter().map(|s| s.ids.len()).max().filter(|n| *n > self.max_tokens) {
            return Err(Refusal::TooLong { tokens: longest, limit: self.max_tokens });
        }
        Ok(Prepared { questions, sequences, readouts, slot_readouts, temperatures, input_tokens, visuals })
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
        // the device's row limit bounds a frame's patches too: the vision tower holds one row a patch
        self.max_rows = self.max_rows.min(n);
    }
    fn media(&mut self, serve: Result<media::Limits, String>) {
        self.media = serve;
    }
    fn answer(&self, q: &Question, p: &[f64]) -> Value {
        crate::readout::answer_typed(q, p, &self.calibration)
    }
    fn capabilities(&self) -> Value {
        let mut types = vec!["noul", "choice", "score", "choice with \"multiple\"", "number with a \"range\""];
        if self.types.boxes.is_some() {
            types.extend(["box", "boxes"]);
        }
        let media = match (&self.media, &self.vision) {
            (Ok(l), Some(_)) => serde_json::json!({
                "served": true, "kinds": ["image", "video"], "audio": false,
                "forms": if l.dir.is_some() { vec!["data URL", "base64", "path under the media folder"] } else { vec!["data URL", "base64"] },
                "max_items": l.max_items, "max_frames": l.max_frames, "max_bytes": l.max_bytes, "max_pixels": l.max_pixels,
                "pictures": ["PNG", "JPEG"],
                "video": match &l.files {
                    Some(f) => serde_json::json!({
                        "forms": ["frames with fps", "a video file"], "containers": ["MP4 / MOV", "WebM / Matroska"], "codecs": media::clip::CODECS,
                        "max_bytes": f.max_bytes, "max_seconds": f.max_seconds,
                    }),
                    None => serde_json::json!({"forms": ["frames with fps"]}),
                },
            }),
            (Err(why), _) => serde_json::json!({"served": false, "why": why}),
            (_, None) => serde_json::json!({"served": false, "why": "this model has no vision tower"}),
        };
        serde_json::json!({"question_types": types, "set_size": self.prompt.set_size, "max_tokens": self.max_tokens, "media": media})
    }
}

pub struct D1Model {
    pub model: Model,
    /// The vision tower, or why media is not served.
    pub tower: Result<tower::Tower, String>,
    /// The picture and video placeholder tokens.
    placeholders: [Option<u32>; 2],
}

impl D1Model {
    /// The vision features of a request's media, [tokens, hidden], in placeholder order.
    pub fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<crate::backend::Buffer>> {
        if prep.visuals.is_empty() {
            return Ok(None);
        }
        let tower = self.tower.as_ref().map_err(|why| anyhow!("media reached a model that does not serve it: {why}"))?;
        Ok(Some(tower.features(prep.visuals.iter().flat_map(|v| v.frames.iter()), cancel)?))
    }
}

impl Loaded for D1Model {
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
        match D1Model::vision_features(self, prep, cancel)? {
            Some(f) => Ok(Some((f.rows, f.cols, f.read(0, f.rows)?))),
            None => Ok(None),
        }
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        // the tower runs once a request; every sequence of the request holds the same media
        let features = self.vision_features(prep, cancel)?;
        let mut out = Vec::with_capacity(prep.questions.len());
        for seq in &prep.sequences {
            let n = seq.slots.len();
            // every token scored at any of this pass's answer positions, once
            let mut tokens: Vec<i32> = Vec::new();
            let mut index: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let mut seen: Vec<*const Vec<Vec<u32>>> = Vec::new();
            for slots in &prep.slot_readouts[seq.first..seq.first + n] {
                for groups in slots {
                    if seen.contains(&std::sync::Arc::as_ptr(groups)) {
                        continue; // a box's edges share one table
                    }
                    seen.push(std::sync::Arc::as_ptr(groups));
                    for t in groups.iter().flatten() {
                        index.entry(*t).or_insert_with(|| {
                            tokens.push(*t as i32);
                            tokens.len() - 1
                        });
                    }
                }
            }
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let slots: Vec<i32> = seq.slots.iter().flatten().map(|e| *e as i32).collect();
            let rows: Vec<i32> =
                seq.ids.iter().enumerate().filter(|(_, id)| self.placeholders.contains(&Some(**id))).map(|(i, _)| i as i32).collect();
            let placed = match &features {
                Some(f) if f.rows == rows.len() => Some((f, rows.as_slice())),
                Some(f) => anyhow::bail!("{} vision features for {} placeholder tokens", f.rows, rows.len()),
                None => None,
            };
            let reborrow: Option<Trace> = match trace.as_mut() {
                Some(t) => Some(&mut **t),
                None => None,
            };
            let logits = self.model.forward(&ids, seq.state_len, &seq.group, &slots, &tokens, placed, cancel, reborrow)?;
            let mut at = 0;
            for k in 0..n {
                let q = seq.first + k;
                let question = &prep.questions[q].1;
                // a typed question's positions one after another: a multiple choice keeps each one's P(yes)
                let mut p = Vec::new();
                for groups in &prep.slot_readouts[q] {
                    let row = &logits[at * tokens.len()..(at + 1) * tokens.len()];
                    let one = probabilities(groups, |t| row[index[&t]], prep.temperatures[q]);
                    match question {
                        Question::Multiple { .. } => p.push(one[0]),
                        _ => p.extend(one),
                    }
                    at += 1;
                }
                out.push(p);
            }
        }
        Ok(out)
    }
}
