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
//! Families here: `d1` (LiquidAI d1 / LFM3: convolution + set-attention
//! trunk, answers read from vocabulary logits at one position per question).
//!
//! What a second family needs, from the one other decision model read so far
//! (roudone/Decider-4B: a Qwen3.5-4B trunk, 32 layers of which 24 are
//! "linear attention" gated-delta-net recurrences and 8 causal attention
//! with MRoPE, plus a 256-wide pointer head, q and k projections with bias,
//! that scores option positions against an answer position):
//!  - host: its own `Family` (chat-template prompt, one causal sequence per
//!    request or per question, pointer read-out in place of vocabulary
//!    logits). `Prepared` already carries token sequences, answer positions
//!    and a free-form read-out table; nothing in the core changes.
//!  - ABI: causal attention is `GLINT_MASK_WINDOW` with a window of the whole
//!    sequence, and the pointer head is `glint_gather` + `glint_linear` +
//!    a small host-side dot product. What is missing is the gated-delta-net
//!    layer (a recurrence over the sequence, with its own short convolution):
//!    one new stage and one new block kind, added without changing ABI v1's
//!    existing symbols. Bias on a linear is also not in v1.
//!  - file: d1q describes integer GEMMs by name and does not care about the
//!    trunk, but no calibration exists for that model; a float-only file is
//!    outside d1q-1.

pub mod d1;
pub mod decider4b;
pub mod load;

use crate::backend::{Device, Quant, Weight};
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
    /// Each question's answer position.
    pub ends: Vec<usize>,
}

/// A request ready for the device.
pub struct Prepared {
    pub questions: Vec<(String, Question)>,
    /// The forward passes the request takes.
    pub sequences: Vec<Sequence>,
    /// Per question, what is read at its answer position, in the family's
    /// own terms (d1: per option, the vocabulary tokens that stand for it).
    pub readouts: Vec<Vec<Vec<u32>>>,
    /// Per question, the calibration temperature of its answer.
    pub temperatures: Vec<f64>,
    pub input_tokens: usize,
}

/// Where a family reads its settings: the model file's manifest when there
/// is one, and the release folder (tokenizer, calibration; the architecture
/// too for a file that predates `arch`).
pub struct Source<'a> {
    pub manifest: Option<&'a Manifest>,
    pub release: &'a Path,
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
}

/// A family's model on a device.
pub trait Loaded: Send {
    fn level(&self) -> Level;
    fn device(&self) -> &Device;
    /// Per question, the probability of each of its options.
    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<Vec<f64>>>;
    /// A linear of the d1q file: its weight on the device, its rows within
    /// it, and its input's quantizer. For the golden check.
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)>;
    fn linear_names(&self) -> Vec<String>;
}

pub trait Family: Sync {
    fn name(&self) -> &'static str;
    /// The `arch.model_type` values this family builds a graph for.
    fn architectures(&self) -> &'static [&'static str];
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>>;
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>>;
}

static FAMILIES: [&dyn Family; 2] = [&d1::D1, &decider4b::Decider4b];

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
        assert_eq!(of(&manifest(""), Some("d1")).unwrap().name(), "d1");
        let e = |m: &Manifest, n| of(m, n).err().unwrap().to_string();
        assert!(e(&manifest(""), None).contains("names no model family"));
        assert!(e(&manifest(r#", "family": "pointer""#), None).contains("no model family `pointer`"));
        assert!(e(&manifest(r#", "family": "d1""#), Some("other")).contains("not `other`"));
        assert!(e(&manifest(r#", "family": "d1", "arch": {"model_type": "qwen3_5_text"}"#), None).contains("no graph for architecture"));
        assert_eq!(of(&manifest(r#", "family": "decider4b", "arch": {"model_type": "qwen3_5_text"}"#), None).unwrap().name(), "decider4b");
        assert!(e(&manifest(r#", "family": "decider4b", "arch": {"model_type": "lfm3"}"#), None).contains("no graph for architecture"));
    }
}
