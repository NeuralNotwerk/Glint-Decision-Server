//! SenseNova's device graph: the shared Qwen3.5 trunk
//! (`family::decider4b::graph`) with full attention and a separate 255-row
//! classification head. Only the release's config layout is this family's own.

use crate::backend::{Device, Quant, Weight};
use crate::d1q::SafeTensors;
use crate::family::decider4b::graph as trunk;
use crate::model::{Level, LinearRef, Trace};
use anyhow::Result;
use serde_json::Value;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Debug)]
pub struct Spec {
    pub trunk: trunk::Spec,
    pub classes: usize,
}

impl Spec {
    /// The trunk's config sits in `backbone.text_config`; the head's size in `head.num_classes`.
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let backbone = cfg.get("backbone").unwrap_or(cfg);
        let text = backbone.get("text_config").unwrap_or(backbone);
        let classes = cfg["head"]["num_classes"].as_u64().or_else(|| cfg["num_classes"].as_u64()).unwrap_or(255) as usize;
        Ok(Spec { trunk: trunk::Spec::from_config(text)?, classes })
    }
}

pub struct Model(pub trunk::Model);

impl Model {
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>) -> Result<Model> {
        // every question is its own complete sequence: one chain, so no branching is needed
        let variant = trunk::Variant { read: trunk::ReadOut::Classes(spec.classes), full_attention: true, branch: false };
        let who = "the sensenova family (Qwen3.5 trunk with full attention and a classification head)";
        Ok(Model(trunk::Model::load_as(dev, st, spec.trunk, level, variant, who)?))
    }

    pub fn level(&self) -> Level {
        self.0.level
    }
    pub fn device(&self) -> &Device {
        &self.0.dev
    }
    pub fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        self.0.linear(name)
    }
    pub fn linear_names(&self) -> Vec<String> {
        self.0.linear_names()
    }

    /// One complete question sequence. `slots` is the read-out row and `tokens`
    /// are row indices in the separate 255-row head (not tokenizer IDs).
    pub fn forward(&self, ids: &[i32], slots: &[i32], tokens: &[i32], cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<f32>> {
        self.0.forward_classes(ids, slots, tokens, cancel, trace)
    }
}
