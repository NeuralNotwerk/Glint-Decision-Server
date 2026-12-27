//! SenseNova-Decision-4B: text, pictures or a video, a Qwen3.5 trunk with
//! non-causal full attention and causal gated-delta-net recurrence (the
//! shared `family::qwen35`), a separate 255-row classification head, and
//! heads that read a box or a time span from the hidden states at marker
//! tokens (`locate`).

pub mod locate;
pub mod prompt;
pub mod video;

use super::qwen35::graph::{Ask, Model, ReadOut, Spec, Use};
use super::qwen35::media::{Reader, Seen, Sight};
use super::qwen35::softmax;
use super::qwen35::tokenizer::Tokenizer;
use super::vision::{Bounds, Fit};
use super::{Family, Loaded, Prepared, Source, Text, Visual};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::media::decode::{Alpha, Look};
use crate::media::{self, Item};
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, Result};
use locate::Heads;
use prompt::{Footage, Prompt};
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;

pub struct SenseNova;

fn release_config(src: &Source) -> Result<Value> {
    if let Some(a) = src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        return Ok(a);
    }
    src.read("sensenova_decision/config.json")
}

/// The text trunk's part of the release's config.
pub fn spec(config: &Value) -> Result<Spec> {
    let backbone = config.get("backbone").unwrap_or(config);
    Spec::from_config(backbone.get("text_config").unwrap_or(backbone))
}

/// The trunk as this family uses it: full attention, one chain a question, read by the separate head.
pub fn uses(config: &Value) -> Use {
    let classes = config["head"]["num_classes"].as_u64().or(config["num_classes"].as_u64()).unwrap_or(255) as usize;
    Use {
        who: "the sensenova family (Qwen3.5 trunk with full attention and a classification head)",
        full_attention: true,
        branch: false,
        read: ReadOut::Classes(classes),
        taps: Vec::new(),
    }
}

impl Family for SenseNova {
    fn name(&self) -> &'static str { "sensenova" }
    fn architectures(&self) -> &'static [&'static str] { &["sensenova_decision"] }

    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(SenseNovaText::load(src, max_tokens)?))
    }

    /// Two correct runs of the 8-bit file (any two of the CPU backend and the six
    /// backend and card pairs, 106 held-out requests) sit up to mean 0.014, 99th
    /// percentile 0.096, largest 0.16 apart, with up to 3.0% of decisions changed,
    /// whatever their float width; each is about 0.010 from the float32 model.
    /// The holds are twice that distance (`docs/sensenova.md`, "Results").
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.03, p99: 0.19, max: 0.32, flips: 0.07 }
    }

    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let config = release_config(src)?;
        let model = Model::load(dev, file, spec(&config)?, level, uses(&config))?;
        let sight = Sight::load(dev, file, src, model.spec.hidden)?;
        let heads = match (sight.takes_media(), src.vision) {
            (Err(_), _) => None,
            (Ok(()), Some(path)) => Some(Heads::load(&SafeTensors::open(path)?, model.spec.hidden)?),
            (Ok(()), None) => Some(Heads::load(file, model.spec.hidden)?),
        };
        Ok(Box::new(SenseNovaModel { model, sight, heads }))
    }
}

pub struct SenseNovaText {
    pub prompt: Prompt<Tokenizer>,
    pub max_tokens: usize,
    reader: Reader,
    footage: video::Policy,
}

impl SenseNovaText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<SenseNovaText> {
        let config = release_config(src)?;
        // the release pins transformers 5.13.1
        let Tokenizer(mut tok) = Tokenizer::load(src.release, &["native/tokenizer.json", "tokenizer.json"])?.split_as_qwen2()?;
        // The release's processor adds these after loading the native tokenizer.
        let audio = ["<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"];
        for token in audio {
            tok.add_special_tokens(&[tokenizers::AddedToken::from(token, true)]);
        }
        for token in prompt::MARKERS {
            tok.add_special_tokens(&[tokenizers::AddedToken::from(token, true)]);
        }
        let ids = config["head"]["source_choice_ids"].as_array().ok_or_else(|| anyhow!("release config has no source_choice_ids"))?
            .iter().map(|v| v.as_u64().map(|x| x as u32).ok_or_else(|| anyhow!("invalid source choice id"))).collect::<Result<Vec<_>>>()?;
        let codes = config["codes"].as_array().ok_or_else(|| anyhow!("release config has no codes"))?;
        if codes.len() != ids.len() || ids.iter().collect::<std::collections::HashSet<_>>().len() != ids.len() {
            return Err(anyhow!("the release codebook and source_choice_ids must have the same unique length"));
        }
        for (code, id) in codes.iter().zip(&ids) {
            let code = code.as_str().ok_or_else(|| anyhow!("invalid release code"))?;
            if tok.token_to_id(code) != Some(*id) || tok.encode(code, false).map_err(|e| anyhow!("tokenizer: {e}"))?.get_ids() != &[*id] {
                return Err(anyhow!("release codebook does not match the tokenizer at {code:?}"));
            }
        }
        let tok = Tokenizer(tok);
        let least = config["settings"]["image_min_tokens"].as_u64().ok_or_else(|| anyhow!("release config has no settings.image_min_tokens"))?;
        let most = config["head"]["image_max_pixels"].as_u64().ok_or_else(|| anyhow!("release config has no head.image_max_pixels"))?;
        let bounds = Bounds { image_pixels: (least as usize * 1024, most as usize), clip_marks: false, fit: Fit::Nearest, ..Bounds::QWEN35 };
        let reader = Reader::new(&tok, bounds, true, None)?.opened(Look { upright: false, alpha: Alpha::Rgba });
        let footage = video::Policy::from_config(&config["head"]["temporal"]["video_config"])?;
        Ok(SenseNovaText { prompt: Prompt::new(tok, &ids, max_tokens)?, max_tokens, reader, footage })
    }
}

/// A request's media, seen, and what its questions make of them.
struct Read {
    request: prompt::Request,
    /// The request's pictures by number, or its one video.
    seen: Vec<Visual>,
}

impl SenseNovaText {
    /// The structured form: pictures under names, each seen once however often it is named.
    fn structured(&self, body: &Value) -> Result<Read, Refusal> {
        let request = prompt::parse_structured(body)?;
        let sources: Vec<Value> = body["assets"].as_object().map(|m| m.values().cloned().collect()).unwrap_or_default();
        let most = self.reader.limits.max_items;
        let shown = request.asked.iter().map(|a| request.shared.len() + a.pictures.len()).max().unwrap_or(0);
        if shown > most {
            return Err(Refusal::Invalid(format!("a question of {shown} pictures; this server takes at most {most} a request")));
        }
        if let Some(other) = sources.iter().find(|s| s.get("type").is_some_and(|t| t != "image")) {
            return Err(Refusal::Invalid(format!("Structured assets must be image objects, not {}", other["type"])));
        }
        let items = media::parse(&Map::from_iter([("images".to_string(), Value::Array(sources))]), &self.reader.limits)?;
        let seen = items.iter().map(|item| {
            if matches!(item, Item::Image(p) if p.width.max(p.height) > prompt::ASSET_SIDE) {
                return Err(Refusal::Invalid(format!("Structured images must be at most {} pixels on each side", prompt::ASSET_SIDE)));
            }
            self.reader.see(&self.prompt.tok, item).map(|s| s.visual)
        }).collect::<Result<_, Refusal>>()?;
        Ok(Read { request, seen })
    }

    /// The native form: pictures, or one video, as lists.
    fn native(&self, body: &Value) -> Result<Read, Refusal> {
        let mut own = crate::contract::body_object(body)?.clone();
        if let Some(one) = own.remove("image") {
            if own.contains_key("images") {
                return Err(Refusal::Invalid("Use image or images separately".into()));
            }
            own.insert("images".into(), Value::Array(vec![one]));
        }
        let items = if media::present(&own) { media::parse(&own, &self.reader.limits)? } else { Vec::new() };
        let pictures = items.iter().filter(|i| matches!(i, Item::Image(_))).count();
        match items.as_slice() {
            [Item::Video(v)] => {
                let (visual, prefix, duration) = self.footage.read(&self.reader.processor, v).map_err(|e| Refusal::Invalid(format!("video: {e}")))?;
                self.reader.fits(&visual)?;
                Ok(Read { request: prompt::parse_native(body, 0, Some(&Footage { prefix, duration }))?, seen: vec![visual] })
            }
            [Item::Clip(_)] => Err(Refusal::Invalid("this model takes a video as its frames, with \"timestamps\" and \"duration\" or \"fps\", not as a file: the release scales a file's frames in the decoder, in a way gds does not reproduce".into())),
            items if pictures < items.len() => Err(Refusal::Invalid("Use an array of images or a single video per request".into())),
            items => {
                let request = prompt::parse_native(body, pictures, None)?;
                let seen = items.iter().map(|i| self.reader.see(&self.prompt.tok, i).map(|Seen { visual, .. }| visual)).collect::<Result<_, Refusal>>()?;
                Ok(Read { request, seen })
            }
        }
    }
}

impl Text for SenseNovaText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let structured = prompt::is_structured(crate::contract::body_object(body)?);
        let Read { request: prompt::Request { shared, asked }, seen } = if structured { self.structured(body)? } else { self.native(body)? };
        let shared: Vec<usize> = if seen.iter().any(|v| v.kind == super::Kind::Video) { vec![0] } else { shared };
        // a placeholder a picture, or a pair of a video's frames
        let lengths = |k: usize| shared.iter().chain(&asked[k].pictures).flat_map(|i| seen[*i].frames.iter().map(|f| f.grid_h * f.grid_w / 4)).collect();
        let packed = self.prompt.pack(&asked, lengths)?;
        let mut visuals: Vec<Visual> = shared.iter().map(|i| seen[*i].clone()).collect();
        for (k, a) in asked.iter().enumerate() {
            visuals.extend(a.pictures.iter().map(|i| Visual { question: Some(k), ..seen[*i].clone() }));
        }
        Ok(Prepared {
            temperatures: vec![1.0; asked.len()],
            questions: asked.into_iter().map(|a| (a.name, a.question)).collect(),
            sequences: packed.sequences,
            readouts: packed.readouts,
            slot_readouts: Vec::new(),
            input_tokens: packed.input_tokens,
            visuals,
        })
    }
    fn max_tokens(&self) -> usize { self.max_tokens }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
        self.prompt.max_tokens = self.prompt.max_tokens.min(n);
        self.reader.limit_rows(n);
    }
    fn media(&mut self, limits: media::Limits) { self.reader.set(limits); }
    fn capabilities(&self) -> Value {
        let mut media = self.reader.capabilities();
        let mut types = vec!["noul", "choice", "score"];
        if media["served"] == true {
            types.extend(["box", "bbox", "temporal_grounding"]);
            media["video"] = json!({"forms": ["frames with timestamps and duration, or with fps"], "max_items": 1, "max_seconds": self.footage.max_seconds});
            media["structured"] = json!({"assets": true, "max_side": prompt::ASSET_SIDE});
        }
        json!({"question_types": types, "max_tokens": self.max_tokens, "media": media})
    }
    fn answer(&self, q: &Question, p: &[f64]) -> Value {
        let n = p.len();
        let mut best = 0;
        for i in 1..n {
            if p[i] > p[best] { best = i; }
        }
        // what a localization question's two markers of one kind stand for, whichever way round they came
        let span = |a: usize, b: usize| (p[a].min(p[b]), p[a].max(p[b]));
        match q {
            Question::Box { .. } | Question::Bbox { .. } => {
                let ((x1, x2), (y1, y2)) = (span(0, 2), span(1, 3));
                if matches!(q, Question::Box { .. }) {
                    return json!({"type": "box", "box": {"top": y1, "bottom": y2, "left": x1, "right": x2}, "confidence": p[4]});
                }
                json!({"type": "bbox", "image": 0, "coordinate_format": "normalized_xyxy", "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "confidence": p[4], "confidence_type": "predicted_iou"})
            }
            Question::Span { duration, .. } => {
                let (from, to) = span(0, 1);
                json!({"type": "temporal_grounding", "video": 0, "unit": "seconds", "duration": duration, "segment": [from * duration, to * duration],
                    "normalized_segment": [from, to], "confidence": p[2], "confidence_type": "predicted_temporal_iou"})
            }
            Question::Noul { .. } => {
                let true_index = match q {
                    Question::Noul { criteria: Some(c), .. } => c.keys().position(|k| k == "true").unwrap_or(1),
                    _ => 1,
                };
                json!({"type": "noul", "noul": p[true_index]})
            }
            Question::Choice { criteria, .. } => {
                let confidence = if n == 1 { 1.0 } else { ((n as f64 * p[best] - 1.0) / (n as f64 - 1.0)).max(0.0) };
                let mut probabilities = Map::new();
                for ((name, _), probability) in criteria.iter().zip(p) {
                    probabilities.insert(name.clone(), json!(probability));
                }
                json!({"type": "choice", "choice": criteria[best].0, "probabilities": probabilities, "confidence": confidence})
            }
            Question::Score { criteria, .. } => {
                let score: f64 = crate::readout::fsum(p.iter().enumerate().map(|(i, probability)| i as f64 * probability));
                let center = best as f64;
                let distance: f64 = crate::readout::fsum(p.iter().enumerate().map(|(i, probability)| probability * (i as f64 - center).abs()));
                let midpoint = (n - 1) as f64 / 2.0;
                let uniform: f64 = crate::readout::fsum((0..n).map(|i| (i as f64 - midpoint).abs())) / n as f64;
                let confidence = if n == 1 { 1.0 } else { (1.0 - distance / uniform).max(0.0) };
                let mut probabilities = Map::new();
                let mut legend = Map::new();
                for (i, (level, probability)) in criteria.iter().zip(p).enumerate() {
                    probabilities.insert(i.to_string(), json!(probability));
                    let value = serde_json::from_str(level).unwrap_or_else(|_| Value::String(level.clone()));
                    legend.insert(i.to_string(), value);
                }
                json!({"type": "score", "score": score, "legend": legend, "probabilities": probabilities, "confidence": confidence})
            }
            _ => crate::readout::answer(q, p),
        }
    }
}

pub struct SenseNovaModel {
    pub model: Model,
    sight: Sight,
    /// The localization heads, on a server that takes pictures.
    heads: Option<Heads>,
}

impl Loaded for SenseNovaModel {
    fn level(&self) -> Level { self.model.level }
    fn device(&self) -> &Device { &self.model.dev }
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> { self.model.linear(name) }
    fn linear_names(&self) -> Vec<String> { self.model.linear_names() }
    fn takes_media(&self) -> Result<(), String> { self.sight.takes_media() }
    fn vision_features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> { self.sight.values(prep, cancel) }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let features = self.sight.features(prep, cancel)?;
        let mut out = Vec::with_capacity(prep.questions.len());
        for (k, seq) in prep.sequences.iter().enumerate() {
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            let own = self.sight.of_question(features.as_ref(), &prep.visuals, k)?;
            let placed = match &own {
                None => self.sight.place(features.as_ref(), prep, &seq.ids)?,
                Some((features, visuals)) => self.sight.place_these(features.as_ref(), visuals, &seq.ids)?,
            };
            let slots: Vec<i32> = seq.slots[0].iter().map(|s| *s as i32).collect();
            let trace = trace.as_mut().map(|t| &mut **t as Trace);
            if matches!(prep.questions[k].1, Question::Box { .. } | Question::Bbox { .. } | Question::Span { .. }) {
                let heads = self.heads.as_ref().ok_or_else(|| anyhow!("a localization question reached a model without its heads"))?;
                out.push(heads.read(&self.model.forward_with(&ids, &slots, Ask::States, placed.as_ref(), cancel, trace)?)?);
                continue;
            }
            let tokens: Vec<i32> = prep.readouts[k].iter().flatten().map(|id| *id as i32).collect();
            let logits = self.model.forward_with(&ids, &slots, Ask::Head(&tokens), placed.as_ref(), cancel, trace)?;
            out.push(probabilities_of(&logits, &prep.readouts[k])?);
        }
        Ok(out)
    }
}

/// The release slices the head logits to the question's options, refuses
/// non-finite values ("Non-finite classification logits"), then takes the
/// softmax. `logits[i]` belongs to the i-th head row of the flattened groups;
/// an option of several rows counts its largest.
fn probabilities_of(logits: &[f32], groups: &[Vec<u32>]) -> Result<Vec<f64>> {
    let n: usize = groups.iter().map(Vec::len).sum();
    if logits.len() < n { return Err(anyhow!("the head returned {} logits for {n} options", logits.len())); }
    if logits[..n].iter().any(|v| !v.is_finite()) { return Err(anyhow!("non-finite classification logits")); }
    let mut rest = logits;
    let best: Vec<f32> = groups.iter().map(|group| {
        let (own, after) = rest.split_at(group.len());
        rest = after;
        own.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }).collect();
    softmax(&best, 1.0)
}

#[cfg(test)]
mod tests {
    use super::probabilities_of;

    #[test]
    fn softmax_over_the_options_and_no_non_finite_logits() {
        let p = probabilities_of(&[0.0, 0.0, 9.0], &[vec![0], vec![1]]).unwrap();
        assert_eq!(p, vec![0.5, 0.5]);
        let p = probabilities_of(&[1.0, 2.0, 3.0], &[vec![0], vec![1], vec![2]]).unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12 && p[2] > p[1] && p[1] > p[0]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = probabilities_of(&[0.0, bad], &[vec![0], vec![1]]).unwrap_err();
            assert!(e.to_string().contains("non-finite"), "{e}");
        }
        // a non-finite value beyond the options asked for is not read, as in the release
        assert!(probabilities_of(&[0.0, 1.0, f32::NAN], &[vec![0], vec![1]]).is_ok());
        assert!(probabilities_of(&[0.0], &[vec![0], vec![1]]).is_err());
    }
}
