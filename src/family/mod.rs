//! Model families.
//!
//! The server core (HTTP, the `/v1/systemone` contract, backend loading,
//! scheduling, checks) knows nothing about any one model. Everything a model
//! decides for itself sits behind [`Family`]: how a request becomes tokens
//! (tokenizer, prompt, how questions are packed), what graph runs on the
//! device, and how the answer is read and calibrated.
//!
//! A d1q file names its family in its manifest (`"family"`), and carries the
//! architecture the family builds its graph from (`"arch"`: for d1, the
//! release's `config.json`). `gds` refuses a file whose family it does not
//! have.
//!
//! Families here:
//!  - `d1` (LiquidAI d1 / LFM3, the omni checkpoints with audio input: convolution + set-attention trunk, answers
//!    read from vocabulary logits at one position per question);
//!  - `decider4b` (roudone/Decider-4B: a pre-norm Qwen3.5-4B trunk, 24
//!    gated-delta-net layers and 8 gated causal attention layers with
//!    rotary positions, answers read by a pointer head that scores each
//!    option's position against the question's decide position). It needs
//!    ABI feature level 2 (`glint_backend.h`); `docs/decider4b.md` has the
//!    model, what is integer and what is float, and what a backend
//!    implements. jaredpalmer/kev's releases on the Qwen3.5 bases are the
//!    same model shape and load here, with their own request rules.
//!  - `sensenova` (SenseNova-Decision-4B: a Qwen3.5
//!    trunk with non-causal full attention and causal gated-delta-net
//!    recurrence, and a separate classification head). It needs the appended
//!    full-attention feature (bit 5) and no branching. `docs/sensenova.md` has the model, the
//!    results on every backend, and what is not served.
//!  - `decider` (Mapika/decider-2b, -4b, -0.8b: the same Qwen3.5 trunk at each
//!    model's size, a plain-text prompt, answers read from the vocabulary
//!    logits of the option labels, a score one yes/no row a level). It needs
//!    of feature level 2 what decider4b needs, without the pointer head;
//!    `docs/decider.md` has the model.
//!  - `intern` (internlm/Intern-Decision-4B and its 2B and 0.8B siblings: the
//!    same trunk, one causal pass over all questions, answers read from the
//!    vocabulary logits before each field of a JSON skeleton).
//!    `docs/intern.md`.
//!  - `strands` (StrandsAgents/strands-decider-2B-hobson-v21 and the other
//!    Qwen3.5 releases of that series: the pointer head of `decider4b` with a
//!    layer norm in front, and a prompt and temperatures of their own).
//!    `docs/strands.md`.
//!  - `h2o` (h2oai/h2o-lightning-4b: the trunk with full attention as in
//!    `sensenova`, one pass a question, answers read from the vocabulary
//!    logits of the option letters and corrected on the host by a small head
//!    that also reads the hidden state at four depths). `docs/h2o.md`.
//!  - `pplx` (perplexity-ai/pplx-decider-flash-v1.3 and four relatives: the
//!    trunk and the 255-row head as in `sensenova`, in either of the releases'
//!    two prompt protocols, one of which puts every question in one sequence).
//!    `docs/pplx.md`.
//!  - `lfm2` (LiquidAI d1-3B / LFM2.5: pre-norm causal convolutions and
//!    ungated causal attention, d1's question text and vocabulary read, a
//!    request as one branched sequence). `docs/lfm2.md` has the model, how it
//!    differs from `d1` layer by layer, and what a backend implements.
//!  - `nemotron` (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16: a Ministral-3
//!    trunk where every token sees every token, one sequence per question,
//!    answers read from the vocabulary logits of the options' codes). It
//!    needs `glint_attention_prepare_table` or the plain attention block;
//!    `docs/nemotron.md`.
//!  - `laya` (convaiinnovations/laya: a bidirectional ModernBERT encoder and
//!    two transformer layers with biases as its decision head, answers read
//!    by a small scorer at one marker token per option). Nothing is shared
//!    between questions: each is a sequence of its own. It needs the
//!    ABI's encoder section; `docs/laya.md`.
//!  - `d3` (vllm-sr/d3-mini and the releases of its format, d3-nano, -lite,
//!    -edge and grafanalabs/gavel-1-nano: a chat prompt with one-token option
//!    codes, the same trunk use as `sensenova`, a 255-row code matrix). `docs/d3.md`.
//!
//! Pictures: every family whose release has a vision tower reads them (all
//! but `decider4b`, `nemotron` and `laya`); `docs/multimodal.md` has each
//! one's tower, limits and checks.
//!
//! `qwen35` is not a family: it is the Qwen3.5 text trunk, which every family
//! above but `d1`, `lfm2`, `nemotron` and `laya` runs on, and what those families share (`docs/qwen35.md`).
//!
//! A family also says how far two correct runs of its files may differ
//! ([`Family::answer_holds`]): that distance belongs to the model, not to
//! the server.

pub mod d1;
pub mod d3;
pub mod decider;
pub mod decider4b;
pub mod h2o;
pub mod intern;
pub mod laya;
pub mod lfm2;
pub mod load;
pub mod nemotron;
pub mod pplx;
pub mod qwen35;
pub mod sensenova;
pub mod strands;
pub mod vision;

use crate::backend::{Device, Quant, Weight};
use crate::check::Tolerance;
use crate::contract::{Question, Refusal};
use crate::d1q::{Manifest, SafeTensors};
use crate::model::{Level, LinearRef, Trace};
use anyhow::{bail, Result};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::AtomicBool;

/// One forward pass's input: a state and up to `set_size` questions after it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sequence {
    /// Index of its first question in the request.
    pub first: usize,
    pub ids: Vec<u32>,
    /// Tokens before the first question.
    pub state_len: usize,
    /// Each token's question, 1..N, and -1 on the state.
    pub group: Vec<i32>,
    /// Each question's answer position (its last, when it has several).
    pub ends: Vec<usize>,
    /// Each question's answer positions, in order: one for a noul, a choice
    /// or a score; a typed question's slots (a box: presence and four edges).
    pub slots: Vec<Vec<usize>>,
}

/// One grid of patches for a vision encoder: a picture, or the frames of a
/// video that share one time step.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Patches down and across.
    pub grid_h: usize,
    pub grid_w: usize,
    /// One row a patch, `grid_h * grid_w` rows, in the order and with the
    /// values the family's processor gives them.
    pub pixels: Vec<f32>,
}

/// An audio clip's log-mel frames, for an audio encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Mel {
    pub frames: usize,
    pub bands: usize,
    /// One row a frame, `frames * bands` values.
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    Audio,
}

impl Kind {
    pub fn name(self) -> &'static str {
        ["image", "video", "audio"][self as usize]
    }
}

/// One media item of a request as the family's processor hands it to its
/// encoder. Its features take the place of its placeholder tokens, in order,
/// in every sequence of the request; a spoken question's, in the one that
/// holds the question.
#[derive(Debug, Clone, PartialEq)]
pub struct Visual {
    pub kind: Kind,
    /// A picture's or video's patches; none for audio.
    pub frames: Vec<Frame>,
    /// An audio clip's frames.
    pub mel: Option<Mel>,
    /// Its placeholder tokens: the rows of its features.
    pub tokens: usize,
    /// The one question this is for, by its index in the request (a question asked aloud, a picture a question names);
    /// None for the request's media, which every question sees.
    pub question: Option<usize>,
}

/// A request ready for the device.
pub struct Prepared {
    pub questions: Vec<(String, Question)>,
    /// The forward passes the request takes.
    pub sequences: Vec<Sequence>,
    /// Per question, what is read at its answer position, in the family's
    /// own terms (d1: per option, the vocabulary tokens that stand for it).
    pub readouts: Vec<Vec<Vec<u32>>>,
    /// Per question, per answer position of a typed question, what is read
    /// there (shared: a box's four edges read one table). Empty for a
    /// question with the one position `readouts` describes.
    pub slot_readouts: Vec<Vec<std::sync::Arc<Vec<Vec<u32>>>>>,
    /// Per question, the calibration temperature of its answer.
    pub temperatures: Vec<f64>,
    pub input_tokens: usize,
    /// The request's media, in order, then its spoken questions, in order; empty for a text request.
    pub visuals: Vec<Visual>,
}

/// Where a family reads its settings: the model file's manifest when there
/// is one, and the release folder (tokenizer, calibration; the architecture
/// too for a file that predates `arch`).
pub struct Source<'a> {
    pub manifest: Option<&'a Manifest>,
    pub release: &'a Path,
    /// A file holding the model's vision section, when it is not in the
    /// model file itself (one such file serves every build of a model).
    pub vision: Option<&'a Path>,
    /// Likewise its audio section.
    pub audio: Option<&'a Path>,
}

impl Source<'_> {
    pub fn read(&self, name: &str) -> Result<Value> {
        let p = self.release.join(name);
        let text = std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("reading {}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))
    }

    /// The architecture description: the manifest's `arch`, else the release's `config.json`.
    pub fn arch(&self) -> Result<Value> {
        match self.manifest.and_then(|m| m.arch.clone()) {
            Some(a) if a.is_object() => Ok(a),
            _ => self.read("config.json"),
        }
    }
}

/// The text side of a family: a request body to token sequences. Needs no device.
pub trait Text: Send + Sync {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal>;
    fn max_tokens(&self) -> usize;
    /// Lower the longest input taken (a device's row limit).
    fn limit_tokens(&mut self, n: usize);
    /// What media requests may carry, and within what limits: `pictures` and
    /// `audio` say why not when they are off (the model file has no such
    /// weights, the backend lacks an operation). A family that reads text
    /// only ignores this and refuses media itself.
    fn media(&mut self, _limits: crate::media::Limits) {}
    /// Several requests as one, when nothing one of them holds can reach another's answers (each question a sequence of
    /// its own): their questions in order, packed into as few passes as `prepare` would. None: this family runs them one
    /// at a time. A device does the same work faster over more rows, a request alone may have too few.
    fn join(&self, _requests: &[&Prepared]) -> Option<Prepared> {
        None
    }
    /// How many rows more a request is in a pass it shares (`Loaded::together`) than alone. A request of several
    /// questions after one state runs the state once alone; in a shared pass each question is a chain of its own and
    /// has the state again. The engine shares a pass only up to `Join::repeat` such rows.
    fn repeated(&self, _prep: &Prepared) -> usize {
        0
    }
    /// One question's answer object from its probabilities.
    fn answer(&self, q: &Question, p: &[f64]) -> serde_json::Value {
        crate::readout::answer(q, p)
    }
    /// What `GET /v1/capabilities` reports of the family: question types, media.
    fn capabilities(&self) -> serde_json::Value {
        serde_json::json!({"question_types": ["noul", "choice", "score"], "media": {"served": false}})
    }
}

/// A family's model on a device.
pub trait Loaded: Send {
    fn level(&self) -> Level;
    fn device(&self) -> &Device;
    /// Per question, the probability of each of its options.
    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>>;
    /// Several requests in as few device passes as hold them at `rows` rows a pass, each request's probabilities as
    /// `probabilities` gives them (within what the order of a float sum moves; integer sums are the same). For a model
    /// whose sequences cannot be laid side by side in one `Prepared` (`Text::join`) but can be on the device: causal
    /// chains, each of which sees only itself. None: these requests, or this family on this backend, run one at a time.
    fn together(&self, _requests: &[&Prepared], _rows: usize, _cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        None
    }
    /// Whether `together` ever answers: whether waiting requests are worth collecting for it.
    fn runs_together(&self) -> bool {
        false
    }
    /// A linear of the d1q file: its weight on the device, its rows within
    /// it, and its input's quantizer. For the golden check.
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)>;
    fn linear_names(&self) -> Vec<String>;
    /// For `gds vision`: what the media encoders hand the language model for
    /// a request's media, row-major [rows, cols], in the order of `visuals`.
    fn vision_features(&self, _prep: &Prepared, _cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        Ok(None)
    }
    /// Whether this model on this device answers requests with pictures and
    /// video; `Err` says what is missing.
    fn takes_media(&self) -> Result<(), String> {
        Err("this model reads text only".into())
    }
    /// Likewise for audio.
    fn takes_audio(&self) -> Result<(), String> {
        Err("this model has no audio encoder".into())
    }
}

pub trait Family: Sync {
    fn name(&self) -> &'static str;
    /// The `arch.model_type` values this family builds a graph for.
    fn architectures(&self) -> &'static [&'static str];
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>>;
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>>;
    /// The holds `gds check --requests --expect` applies to a backend of this
    /// working float precision: about twice the distance between two correct
    /// runs of the family's 8-bit file. The default is d1's.
    fn answer_holds(&self, float_bits: u32) -> Tolerance {
        Tolerance::for_float_bits(float_bits)
    }
}

static FAMILIES: [&dyn Family; 12] = [&d1::D1, &decider4b::Decider4b, &sensenova::SenseNova, &decider::Decider, &intern::Intern, &strands::Strands, &h2o::H2o, &pplx::Pplx, &lfm2::Lfm2, &nemotron::Nemotron, &laya::Laya, &d3::D3];

pub fn names() -> Vec<&'static str> {
    FAMILIES.iter().map(|f| f.name()).collect()
}

pub fn find(name: &str) -> Result<&'static dyn Family> {
    match FAMILIES.iter().find(|f| f.name() == name) {
        Some(f) => Ok(*f),
        None => bail!("this gds has no model family `{name}` (it has: {})", names().join(", ")),
    }
}

/// The family a model file is for: the one its manifest names, or the one
/// the caller names for a file that predates the field. Refuses a file whose
/// family or architecture this gds does not have.
pub fn of(manifest: &Manifest, named: Option<&str>) -> Result<&'static dyn Family> {
    let family = match (manifest.family.as_deref(), named) {
        (Some(m), Some(n)) if m != n => bail!("the file is of family `{m}`, not `{n}`"),
        (Some(m), _) => find(m)?,
        (None, Some(n)) => find(n)?,
        (None, None) => bail!("the file's manifest names no model family; name it with --family (one of: {})", names().join(", ")),
    };
    if let Some(kind) = manifest.arch.as_ref().and_then(|a| a["model_type"].as_str()) {
        if !family.architectures().contains(&kind) {
            bail!("family `{}` has no graph for architecture `{kind}` (it has: {})", family.name(), family.architectures().join(", "));
        }
    }
    Ok(family)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(extra: &str) -> Manifest {
        serde_json::from_str(&format!(r#"{{"format": "d1q-1", "groups": {{}}, "linears": {{}}{extra}}}"#)).unwrap()
    }

    #[test]
    fn a_file_is_served_only_by_a_family_this_build_has() {
        assert_eq!(of(&manifest(r#", "family": "d1", "arch": {"model_type": "lfm3_vl"}"#), None).unwrap().name(), "d1");
        assert_eq!(of(&manifest(r#", "family": "d1", "arch": {"model_type": "lfm3_omni"}"#), None).unwrap().name(), "d1");
        assert_eq!(of(&manifest(""), Some("d1")).unwrap().name(), "d1");
        let e = |m: &Manifest, n| of(m, n).err().unwrap().to_string();
        assert!(e(&manifest(""), None).contains("names no model family"));
        assert!(e(&manifest(r#", "family": "pointer""#), None).contains("no model family `pointer`"));
        assert!(e(&manifest(r#", "family": "d1""#), Some("other")).contains("not `other`"));
        assert!(e(&manifest(r#", "family": "d1", "arch": {"model_type": "qwen3_5_text"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "decider4b", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "decider4b");
        assert_eq!(of(&manifest(r#", "family": "strands", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "strands");
        assert_eq!(of(&manifest(r#", "family": "h2o", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "h2o");
        assert!(e(&manifest(r#", "family": "decider4b", "arch": {"model_type": "lfm3"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "sensenova", "arch": {"model_type": "sensenova_decision"}"#), None).unwrap().name(), "sensenova");
        assert!(e(&manifest(r#", "family": "sensenova", "arch": {"model_type": "qwen3_5_text"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "pplx", "arch": {"model_type": "pplx_decider"}"#), None).unwrap().name(), "pplx");
        assert!(e(&manifest(r#", "family": "pplx", "arch": {"model_type": "qwen3_5"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "d3", "arch": {"model_type": "qwen3_5"}"#), None).unwrap().name(), "d3");
        assert!(e(&manifest(r#", "family": "d3", "arch": {"model_type": "qwen3_vl"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "decider", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "decider");
        assert!(e(&manifest(r#", "family": "decider", "arch": {"model_type": "qwen3_5"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "intern", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "intern");
        assert!(e(&manifest(r#", "family": "intern", "arch": {"model_type": "lfm3"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "lfm2", "arch": {"model_type": "lfm2_vl"}"#), None).unwrap().name(), "lfm2");
        // the two LiquidAI trunks are not interchangeable
        assert!(e(&manifest(r#", "family": "lfm2", "arch": {"model_type": "lfm3_vl"}"#), None).contains("no graph for architecture"));
        assert!(e(&manifest(r#", "family": "d1", "arch": {"model_type": "lfm2_vl"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "nemotron", "arch": {"model_type": "ministral3"}"#), None).unwrap().name(), "nemotron");
        assert_eq!(of(&manifest(r#", "family": "laya", "arch": {"model_type": "modernbert"}"#), None).unwrap().name(), "laya");
    }
}
