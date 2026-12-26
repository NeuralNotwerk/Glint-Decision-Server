//! Decider-4B on a device: what its d1q container holds, and the layer graph
//! that drives the backend over it at the level the backend takes.
//!
//! The trunk is `Qwen3_5TextModel` as HF transformers runs it
//! (`modeling_qwen3_5.py`). Every layer is two pre-norm residual halves:
//!
//! ```text
//!   h += mixer(rmsnorm(h, input_layernorm))            gated delta net, or gated causal attention
//!   h += down(silu(gate(n)) * up(n)),  n = rmsnorm(h, post_attention_layernorm)
//! ```
//!
//! and the final norm is applied only to the rows that are read.
//! The integer GEMMs are the ten weight matrices of a layer (the container's
//! linears); everything else is float on the device: the embedding, the
//! norms (stored as 1 + w, which is what the trunk multiplies by), the gated
//! delta net's convolution, gates, recurrence and output norm, the attention
//! products, and the read-out.
//!
//! Other releases on this trunk differ in how it is read, not in its layers:
//! [`Reading`] says which. Decider-4B is causal and read by a pointer head; an
//! H2O-Lightning (`family::h2o`) lets its attention layers see the whole
//! prompt, is read from the vocabulary logits of a few tokens, and hands out
//! the residual stream at some depths besides.

use crate::backend::{
    AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, GdnShape, Graph, Mask, Pointer, Quant, Rows, Tensor, Weight, BLOCK_FFN, BLOCK_GATED_ATTENTION,
    BLOCK_GDN, FEATURE_BRANCH, FEATURE_GATED_ATTENTION_ALL, FEATURE_GRAPH_POINTER, FEATURE_GRAPH_TAPS, FEATURE_PRENORM, OP_ADD, OP_ATTENTION_ROPE, OP_GATE, OP_GDN, OP_GDN_BRANCH, OP_MASK_BRANCH,
    OP_POINTER_HEAD,
};
use crate::d1q::{Manifest, SafeTensors};
use crate::family::load::{CodesPool, Loader};
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention`: the gated delta net.
    DeltaNet,
    /// `full_attention`: causal attention with an output gate.
    Attention,
}

/// The architecture a release's `backbone/config.json` records.
#[derive(Clone, Debug)]
pub struct Spec {
    pub layer_types: Vec<LayerKind>,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub vocab: usize,
    pub rope_theta: f64,
    /// Leading elements of a head that rotate (`partial_rotary_factor * head_dim`).
    pub rope_dim: u32,
    pub gdn: GdnShape,
    pub conv_kernel: usize,
}

impl Spec {
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let num = |k: &str| -> Result<usize> { cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config.json: `{k}` missing")) };
        match cfg["model_type"].as_str() {
            Some("qwen3_5_text") => {}
            other => bail!("config.json: model_type {other:?} is not a Qwen3.5 text trunk"),
        }
        let layer_types = cfg["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json: `layer_types` missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(LayerKind::DeltaNet),
                Some("full_attention") => Ok(LayerKind::Attention),
                other => Err(anyhow!("config.json: layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_types.len() != num("num_hidden_layers")? {
            bail!("config.json: {} layer types for {} layers", layer_types.len(), num("num_hidden_layers")?);
        }
        // what the graph below assumes, checked so that another checkpoint is refused and not misread
        if cfg["attn_output_gate"].as_bool() != Some(true) {
            bail!("config.json: only checkpoints with attn_output_gate are supported");
        }
        if cfg["attention_bias"].as_bool() == Some(true) {
            bail!("config.json: attention_bias is not supported");
        }
        if cfg["hidden_act"].as_str().unwrap_or("silu") != "silu" {
            bail!("config.json: hidden_act {} is not supported", cfg["hidden_act"]);
        }
        if cfg["mlp_only_layers"].as_array().is_some_and(|a| !a.is_empty()) {
            bail!("config.json: mlp_only_layers is not supported");
        }
        let rope = &cfg["rope_parameters"];
        if rope["rope_type"].as_str().unwrap_or("default") != "default" {
            bail!("config.json: rope_type {} is not supported", rope["rope_type"]);
        }
        let (hidden, heads) = (num("hidden_size")?, num("num_attention_heads")?);
        let head_dim = cfg["head_dim"].as_u64().map_or(hidden / heads, |d| d as usize);
        let factor = rope["partial_rotary_factor"].as_f64().or(cfg["partial_rotary_factor"].as_f64()).unwrap_or(1.0);
        let rope_dim = (head_dim as f64 * factor) as u32;
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim as usize > head_dim {
            bail!("config.json: a rotary width of {rope_dim} in a head of {head_dim}");
        }
        let gdn = GdnShape {
            key_heads: num("linear_num_key_heads")? as u32,
            value_heads: num("linear_num_value_heads")? as u32,
            key_dim: num("linear_key_head_dim")? as u32,
            value_dim: num("linear_value_head_dim")? as u32,
        };
        if gdn.key_heads == 0 || !gdn.value_heads.is_multiple_of(gdn.key_heads) {
            bail!("config.json: {} value heads over {} key heads", gdn.value_heads, gdn.key_heads);
        }
        Ok(Spec {
            layer_types,
            hidden,
            intermediate: num("intermediate_size")?,
            heads,
            kv_heads: num("num_key_value_heads")?,
            head_dim,
            norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            vocab: num("vocab_size")?,
            rope_theta: rope["rope_theta"].as_f64().ok_or_else(|| anyhow!("config.json: rope_theta missing"))?,
            rope_dim,
            gdn,
            conv_kernel: num("linear_conv_kernel_dim")?,
        })
    }

    /// Columns of the gated delta net's convolved projection: queries, keys, values.
    pub fn gdn_qkv(&self) -> usize {
        (2 * self.gdn.key_heads * self.gdn.key_dim + self.gdn.value_heads * self.gdn.value_dim) as usize
    }
    pub fn gdn_out(&self) -> usize {
        (self.gdn.value_heads * self.gdn.value_dim) as usize
    }
    fn attn_shape(&self) -> AttnShape {
        AttnShape { heads: self.heads as u32, kv_heads: self.kv_heads as u32, head_dim: self.head_dim as u32, reserved: 0 }
    }
}

enum Mixer {
    DeltaNet { q_in: usize, w_qkv: usize, w_z: usize, ab: Tensor, kernel: Tensor, a_log: Tensor, dt_bias: Tensor, norm: Tensor, q_out: usize, w_out: usize },
    Attention { q_in: usize, w_qkv: usize, w_gate: usize, q_norm: Tensor, k_norm: Tensor, q_out: usize, w_o: usize },
}

struct Layer {
    mixer_norm: Tensor,
    mixer: Mixer,
    ffn_norm: Tensor,
    q_ffn_in: usize,
    w_gate_up: usize,
    q_ffn_mid: usize,
    w_down: usize,
}

/// How a release reads the trunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reading {
    /// Causal; a pointer head over the rows of each question. `branch` = run
    /// a request as one branched sequence when the backend can.
    Pointer { branch: bool },
    /// Two-way: the full-attention layers see every row, the gated delta nets
    /// run forward as ever. Read from the vocabulary logits (the embedding
    /// table) of chosen tokens at the last row, with that row's residual
    /// stream after each of `taps` layers (ascending, from 1).
    Vocabulary { taps: Vec<usize> },
}

struct Head {
    wq: Tensor,
    bq: Tensor,
    wk: Tensor,
    bk: Tensor,
    scale: f32,
}

impl Head {
    fn pointer(&self) -> Pointer<'_> {
        Pointer { wq: &self.wq, bq: &self.bq, wk: &self.wk, bk: &self.bk, scale: self.scale }
    }
}

pub struct Model {
    pub dev: Device,
    pub caps: Caps,
    pub spec: Spec,
    pub manifest: Manifest,
    embed: Tensor,
    final_norm: Tensor,
    /// The pointer head; `None` when the vocabulary is read.
    head: Option<Head>,
    /// `Reading::Vocabulary`: every attention row sees every row.
    two_way: bool,
    taps: Vec<usize>,
    layers: Vec<Layer>,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
    /// Query rows per attention call (stages level).
    pub attention_rows: usize,
    pub level: Level,
    /// A request runs as one branched sequence; else as one causal row per question.
    pub branched: bool,
    // Dropped explicitly before the handles they are made from (`Drop for Model`).
    // Two a layer, in order. An attention half is `None` when the backend's
    // block does not take the two-way mask: that half then runs as stages.
    blocks: Vec<Option<Block>>,
    graph: Option<Graph>,
}

impl Drop for Model {
    fn drop(&mut self) {
        self.graph = None;
        self.blocks.clear();
    }
}

/// What a level needs of a backend beyond feature level 1.
fn needs(level: Level, reading: &Reading, have: &Features) -> Features {
    let half = OP_ADD | OP_ATTENTION_ROPE | OP_GATE;
    let blocks = (1 << BLOCK_GDN) | (1 << BLOCK_FFN);
    let gated = 1 << BLOCK_GATED_ATTENTION;
    let two_way = matches!(reading, Reading::Vocabulary { .. });
    let pointer = if two_way { 0 } else { OP_POINTER_HEAD };
    match level {
        Level::Stages => Features { level: 2, ops: half | OP_GDN | pointer, block_kinds: 0, flags: 0 },
        // two-way attention without a block for it runs as stages
        Level::Blocks if two_way && !attention_block(have) => Features { level: 2, ops: half, block_kinds: blocks, flags: FEATURE_PRENORM },
        Level::Blocks => Features { level: 2, ops: pointer, block_kinds: blocks | gated, flags: FEATURE_PRENORM },
        Level::Graph if two_way => Features { level: 2, ops: 0, block_kinds: blocks | gated, flags: FEATURE_PRENORM | FEATURE_GATED_ATTENTION_ALL | FEATURE_GRAPH_TAPS },
        Level::Graph => Features { level: 2, ops: 0, block_kinds: blocks | gated, flags: FEATURE_PRENORM | FEATURE_GRAPH_POINTER },
    }
}

/// Whether the backend's gated-attention block takes the two-way mask.
fn attention_block(have: &Features) -> bool {
    have.block_kinds & (1 << BLOCK_GATED_ATTENTION) != 0 && have.flags & FEATURE_GATED_ATTENTION_ALL != 0
}

/// A request's working buffers at the stages level, made when first used.
struct Scratch<'a> {
    n: Buffer,
    y: Buffer,
    /// gated delta net: convolved projection, output gate input, decay and write gates, output
    gdn: Option<[Buffer; 4]>,
    /// attention: projections, output gate, output
    attn: Option<[Buffer; 3]>,
    ffn: Option<[Buffer; 2]>,
    pool: CodesPool<'a>,
}

/// Called with the depth (layers run so far, from 1) and the residual stream.
type Tap<'a> = &'a mut dyn FnMut(usize, &Buffer) -> Result<()>;

impl Model {
    /// Upload a d1q container to the device. Refuses a backend that lacks an
    /// operation the graph needs, and a file holding a precision pair the
    /// device does not multiply natively. `branch` = run a request as one
    /// branched sequence when the backend can.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>, branch: bool) -> Result<Model> {
        Self::load_reading(dev, st, spec, level, Reading::Pointer { branch }, "the decider4b family (Qwen3.5 trunk with a pointer head)")
    }

    /// `load` for a release that reads the trunk its own way; `who` names it in a refusal.
    pub fn load_reading(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>, reading: Reading, who: &str) -> Result<Model> {
        let manifest = Manifest::from_file(st)?;
        let caps = dev.caps()?;
        let have = dev.features()?;
        let level = match level {
            Some(l) if caps.flags & l.flag() == 0 => bail!("backend `{}` does not implement the {l:?} level", dev.name()),
            Some(l) => l,
            None => {
                let preferred = match caps.preferred_level {
                    3 => Level::Graph,
                    2 => Level::Blocks,
                    _ => Level::Stages,
                };
                let offered: Vec<Level> = [preferred, Level::Graph, Level::Blocks, Level::Stages].into_iter().filter(|l| caps.flags & l.flag() != 0).collect();
                // the most the backend can run this model at; if none, the refusal below names what the first lacks
                match offered.iter().find(|l| have.missing(&needs(**l, &reading, &have)).is_none()).or(offered.first()) {
                    Some(l) => *l,
                    None => bail!("backend `{}` reports no usable level", dev.name()),
                }
            }
        };
        dev.require(&needs(level, &reading, &have), who)?;
        let (two_way, taps) = match &reading {
            Reading::Pointer { .. } => (false, Vec::new()),
            Reading::Vocabulary { taps } => (true, taps.clone()),
        };
        if !taps.windows(2).all(|w| w[0] < w[1]) || taps.first() == Some(&0) || taps.last().is_some_and(|l| *l > spec.layer_types.len()) {
            bail!("the residual stream after layers {taps:?} of {}", spec.layer_types.len());
        }
        let branched = reading == (Reading::Pointer { branch: true })
            && match level {
                Level::Stages => have.ops & (OP_MASK_BRANCH | OP_GDN_BRANCH) == (OP_MASK_BRANCH | OP_GDN_BRANCH),
                _ => have.flags & FEATURE_BRANCH != 0,
            };
        if let Err(why) = manifest.cost(&caps, dev.name()) {
            bail!("{why}; refusing to load a file the backend would have to unpack");
        }
        let mut ld = Loader::new(dev, st, &manifest, "float.".to_string());
        let d = spec.hidden;
        let g = spec.gdn;
        let embed = ld.float("embed_tokens.weight", spec.vocab, d)?;
        let final_norm = ld.float("norm.weight", 1, d)?;
        let head = if two_way {
            None
        } else {
            let dp = st.entry("float.pointer.q.weight")?.shape.first().copied().unwrap_or(0);
            if dp == 0 {
                bail!("float.pointer.q.weight: no rows");
            }
            Some(Head {
                wq: ld.float("pointer.q.weight", dp, d)?,
                bq: ld.float("pointer.q.bias", 1, dp)?,
                wk: ld.float("pointer.k.weight", dp, d)?,
                bk: ld.float("pointer.k.bias", 1, dp)?,
                scale: 1.0 / (dp as f32).sqrt(),
            })
        };
        let mut layers = Vec::new();
        for (i, kind) in spec.layer_types.iter().enumerate() {
            let p = format!("layers.{i}.");
            let l = |s: &str| format!("L{i}.{s}");
            let mixer = match kind {
                LayerKind::DeltaNet => {
                    let q_in = ld.quant(&l("gdn_in"))?;
                    let w_qkv = ld.weight(&[l("linear_attn.in_proj_qkv")], q_in)?;
                    let w_z = ld.weight(&[l("linear_attn.in_proj_z")], q_in)?;
                    let q_out = ld.quant(&l("gdn_out"))?;
                    let w_out = ld.weight(&[l("linear_attn.out_proj")], q_out)?;
                    let hv = g.value_heads as usize;
                    Mixer::DeltaNet {
                        q_in,
                        w_qkv,
                        w_z,
                        ab: ld.float(&format!("{p}linear_attn.in_proj_ab.weight"), 2 * hv, d)?,
                        kernel: ld.float(&format!("{p}linear_attn.conv1d.weight"), spec.gdn_qkv(), spec.conv_kernel)?,
                        a_log: ld.float(&format!("{p}linear_attn.A_log"), 1, hv)?,
                        dt_bias: ld.float(&format!("{p}linear_attn.dt_bias"), 1, hv)?,
                        norm: ld.float(&format!("{p}linear_attn.norm.weight"), 1, g.value_dim as usize)?,
                        q_out,
                        w_out,
                    }
                }
                LayerKind::Attention => {
                    let q_in = ld.quant(&l("attn_in"))?;
                    let w_qkv = ld.weight(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q_in)?;
                    let w_gate = ld.weight(&[l("self_attn.q_gate")], q_in)?;
                    let q_out = ld.quant(&l("attn_out"))?;
                    let w_o = ld.weight(&[l("self_attn.o_proj")], q_out)?;
                    Mixer::Attention {
                        q_in,
                        w_qkv,
                        w_gate,
                        q_norm: ld.float(&format!("{p}self_attn.q_norm.weight"), 1, spec.head_dim)?,
                        k_norm: ld.float(&format!("{p}self_attn.k_norm.weight"), 1, spec.head_dim)?,
                        q_out,
                        w_o,
                    }
                }
            };
            let q_ffn_in = ld.quant(&l("ffn_in"))?;
            let w_gate_up = ld.weight(&[l("mlp.gate_proj"), l("mlp.up_proj")], q_ffn_in)?;
            let q_ffn_mid = ld.quant(&l("ffn_mid"))?;
            let w_down = ld.weight(&[l("mlp.down_proj")], q_ffn_mid)?;
            layers.push(Layer {
                mixer_norm: ld.float(&format!("{p}input_layernorm.weight"), 1, d)?,
                mixer,
                ffn_norm: ld.float(&format!("{p}post_attention_layernorm.weight"), 1, d)?,
                q_ffn_in,
                w_gate_up,
                q_ffn_mid,
                w_down,
            });
        }
        if ld.linears.len() != manifest.linears.len() {
            bail!("the file has {} linears, the graph uses {}", manifest.linears.len(), ld.linears.len());
        }
        let Loader { weights, quants, linears, .. } = ld;
        let mut blocks = Vec::new();
        let mut graph = None;
        if level != Level::Stages {
            let eps = spec.norm_eps;
            for l in &layers {
                let desc = match &l.mixer {
                    Mixer::DeltaNet { q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out } => BlockDesc::Gdn {
                        norm_in: &l.mixer_norm,
                        q_in: &quants[*q_in].1,
                        w_qkv: &weights[*w_qkv],
                        w_z: &weights[*w_z],
                        ab,
                        kernel,
                        a_log,
                        dt_bias,
                        norm,
                        q_out: &quants[*q_out].1,
                        w_out: &weights[*w_out],
                        eps,
                        shape: g,
                    },
                    Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } => BlockDesc::GatedAttention {
                        norm_in: &l.mixer_norm,
                        q_in: &quants[*q_in].1,
                        w_qkv: &weights[*w_qkv],
                        w_gate: &weights[*w_gate],
                        q_norm,
                        k_norm,
                        q_out: &quants[*q_out].1,
                        w_o: &weights[*w_o],
                        eps,
                        shape: spec.attn_shape(),
                        rope_theta: spec.rope_theta,
                        rope_dim: spec.rope_dim,
                        branch: branched,
                        two_way,
                    },
                };
                let by_stages = two_way && matches!(l.mixer, Mixer::Attention { .. }) && !attention_block(&have);
                blocks.push(if by_stages { None } else { Some(dev.block(&desc)?) });
                blocks.push(Some(dev.block(&BlockDesc::Ffn {
                    norm_in: &l.ffn_norm,
                    q_in: &quants[l.q_ffn_in].1,
                    w_ab: &weights[l.w_gate_up],
                    q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w_down],
                    norm_out: None,
                    eps,
                })?));
            }
            if level == Level::Graph {
                let all: Vec<&Block> = blocks.iter().flatten().collect();
                graph = Some(match &head {
                    Some(h) => dev.graph_pointer(&all, &embed, &final_norm, eps, &h.pointer())?,
                    None => dev.graph(&all, &embed, &final_norm, eps)?,
                });
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, embed, final_norm, head, two_way, taps, layers, weights, quants, linears, attention_rows, level, branched, blocks, graph })
    }

    /// A linear of the file: its weight on the device, its rows within it, and its input's quantizer.
    pub fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        let r = *self.linears.get(name)?;
        Some((&self.weights[r.weight], r, &self.quants[r.quant].1))
    }

    pub fn linear_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.linears.keys().cloned().collect();
        v.sort();
        v
    }

    /// One pass over `ids`: a causal row (`branches` = `None`), or a state of
    /// `state_len` tokens followed by branches (`group` = each token's
    /// branch). `read` lists, per question, its decide row then its option
    /// rows; `counts[i]` = 1 + question i's options. Returns the pointer
    /// logits of every question's options, one question after another.
    pub fn forward(
        &self,
        ids: &[i32],
        branches: Option<(usize, &[i32])>,
        read: &[i32],
        counts: &[u32],
        cancel: Option<&AtomicBool>,
        trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        let Some(head) = &self.head else {
            bail!("this model is read from the vocabulary, not by a pointer head");
        };
        let rows = match branches {
            Some((state_len, group)) => {
                if group.len() != t || state_len > t {
                    bail!("forward: {t} ids, {} groups, state {state_len}", group.len());
                }
                Rows::Branched { state_len, group }
            }
            None => Rows::Chain,
        };
        if t == 0 || read.iter().any(|r| *r < 0 || *r as usize >= t) {
            bail!("forward: {t} ids, rows read {read:?}");
        }
        self.traceable(&trace)?;
        if let Some(graph) = &self.graph {
            return self.dev.graph_run_pointer(graph, ids, rows, read, counts);
        }
        let h = self.trunk(ids, rows, cancel, trace, &mut |_, _| Ok(()))?;
        let picked = self.read_rows(&h, read)?;
        self.dev.pointer_head(&picked, &head.pointer(), counts)
    }

    /// One two-way pass over `ids`, read at its last row: the logits of
    /// `tokens` (vocabulary rows), and that row's residual stream at every
    /// depth of `Reading::Vocabulary::taps`, one after another.
    pub fn forward_vocabulary(&self, ids: &[i32], tokens: &[i32], cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<(Vec<f32>, Vec<f32>)> {
        if !self.two_way {
            bail!("this model is read by its pointer head, not from the vocabulary");
        }
        let Some(last) = ids.len().checked_sub(1) else { bail!("forward: no tokens") };
        self.traceable(&trace)?;
        if let Some(graph) = &self.graph {
            let after: Vec<u32> = self.taps.iter().map(|l| 2 * *l as u32).collect();
            return self.dev.graph_run_taps(graph, ids, &[last as i32], tokens, &after, &[last as i32]);
        }
        let mut kept: Vec<Buffer> = Vec::with_capacity(self.taps.len());
        let h = self.trunk(ids, Rows::Chain, cancel, trace, &mut |depth, h| {
            if self.taps.contains(&depth) {
                let row = self.dev.buffer(1, self.spec.hidden)?;
                self.dev.gather(h, &[last as i32], &row)?;
                kept.push(row);
            }
            Ok(())
        })?;
        let logits = self.dev.head(&self.read_rows(&h, &[last as i32])?, &self.embed, tokens)?;
        let mut residual = Vec::with_capacity(self.taps.len() * self.spec.hidden);
        for row in &kept {
            residual.extend(row.read(0, 1)?);
        }
        Ok((logits, residual))
    }

    fn traceable(&self, trace: &Option<Trace>) -> Result<()> {
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        Ok(())
    }

    /// The rows an answer is read from, through the final norm.
    fn read_rows(&self, h: &Buffer, rows: &[i32]) -> Result<Buffer> {
        let picked = self.dev.buffer(rows.len(), self.spec.hidden)?;
        self.dev.gather(h, rows, &picked)?;
        self.dev.rmsnorm(&picked, &self.final_norm, self.spec.norm_eps, None, &picked)?;
        Ok(picked)
    }

    /// The hidden state after every layer, at the blocks or the stages level.
    fn trunk(&self, ids: &[i32], rows: Rows, cancel: Option<&AtomicBool>, mut trace: Option<Trace>, tap: Tap) -> Result<Buffer> {
        let (dev, t) = (&self.dev, ids.len());
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let h = dev.buffer(t, self.spec.hidden)?;
        dev.embed(&self.embed, ids, &h)?;
        let mut scratch: Option<Scratch> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            for ffn in [false, true] {
                check()?;
                if let Some(Some(block)) = self.blocks.get(2 * i + ffn as usize) {
                    dev.block_run_rows(block, rows, &h)?;
                    continue;
                }
                if scratch.is_none() {
                    scratch = Some(Scratch { n: dev.buffer(t, self.spec.hidden)?, y: dev.buffer(t, self.spec.hidden)?, gdn: None, attn: None, ffn: None, pool: CodesPool::new(dev, t) });
                }
                let s = scratch.as_mut().unwrap();
                if ffn {
                    self.ffn_stages(layer, &h, s, &mut trace)?;
                } else {
                    self.mixer_stages(layer, &h, rows, s, &mut trace, &check)?;
                }
            }
            tap(i + 1, &h)?;
        }
        check()?;
        Ok(h)
    }

    /// `h += mixer(rmsnorm(h))` in single operations.
    fn mixer_stages(&self, layer: &Layer, h: &Buffer, rows: Rows, scratch: &mut Scratch, trace: &mut Option<Trace>, check: &dyn Fn() -> Result<()>) -> Result<()> {
        let (dev, s, eps, t) = (&self.dev, &self.spec, self.spec.norm_eps, h.rows);
        let Scratch { n, y, gdn, attn, pool, .. } = scratch;
        dev.rmsnorm(h, &layer.mixer_norm, eps, None, n)?;
        match &layer.mixer {
            Mixer::DeltaNet { q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out } => {
                if gdn.is_none() {
                    *gdn = Some([dev.buffer(t, s.gdn_qkv())?, dev.buffer(t, s.gdn_out())?, dev.buffer(t, 2 * s.gdn.value_heads as usize)?, dev.buffer(t, s.gdn_out())?]);
                }
                let [qkv, z, gates, out] = gdn.as_ref().unwrap();
                let c = pool.quantize(n, &self.quants[*q_in], trace)?;
                dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                dev.gemm(c, &self.weights[*w_z], z)?;
                dev.linear(n, ab, gates)?;
                dev.gdn(qkv, z, gates, &s.gdn, kernel, a_log, dt_bias, norm, eps, rows, out)?;
                let c = pool.quantize(out, &self.quants[*q_out], trace)?;
                dev.gemm(c, &self.weights[*w_out], y)?;
            }
            Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } => {
                if attn.is_none() {
                    let wide = s.heads * s.head_dim;
                    *attn = Some([dev.buffer(t, (s.heads + 2 * s.kv_heads) * s.head_dim)?, dev.buffer(t, wide)?, dev.buffer(t, wide)?]);
                }
                let [qkv, gate, out] = attn.as_ref().unwrap();
                let shape = s.attn_shape();
                // every row's position along its own chain
                let positions: Option<Vec<i32>> = match rows {
                    Rows::Chain => None,
                    Rows::Branched { state_len, group } => {
                        let mut pos = vec![0i32; t];
                        for i in 0..t {
                            let first = i >= state_len && (i == state_len || group[i] != group[i - 1]);
                            pos[i] = if i == 0 { 0 } else if first { state_len as i32 } else { pos[i - 1] + 1 };
                        }
                        Some(pos)
                    }
                };
                let one = vec![-1i32; if self.two_way { t } else { 0 }];
                let mask = match rows {
                    _ if self.two_way => Mask::Set { state_len: t, group: &one },
                    Rows::Chain => Mask::Window(u32::MAX),
                    Rows::Branched { state_len, group } => Mask::Branch { state_len, group },
                };
                let c = pool.quantize(n, &self.quants[*q_in], trace)?;
                dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                dev.gemm(c, &self.weights[*w_gate], gate)?;
                dev.attention_prepare_rope(qkv, &shape, q_norm, k_norm, eps, s.rope_theta, s.rope_dim, positions.as_deref())?;
                let mut q0 = 0;
                while q0 < t {
                    check()?;
                    let nq = self.attention_rows.min(t - q0);
                    dev.attention(qkv, None, &shape, &mask, q0, nq, out)?;
                    q0 += nq;
                }
                dev.gate(out, gate, out)?;
                let c = pool.quantize(out, &self.quants[*q_out], trace)?;
                dev.gemm(c, &self.weights[*w_o], y)?;
            }
        }
        dev.add(h, y, h)
    }

    /// `h += down(silu(gate(n)) * up(n))`, `n = rmsnorm(h)`, in single operations.
    fn ffn_stages(&self, layer: &Layer, h: &Buffer, scratch: &mut Scratch, trace: &mut Option<Trace>) -> Result<()> {
        let (dev, s) = (&self.dev, &self.spec);
        let Scratch { n, y, ffn, pool, .. } = scratch;
        if ffn.is_none() {
            *ffn = Some([dev.buffer(h.rows, 2 * s.intermediate)?, dev.buffer(h.rows, s.intermediate)?]);
        }
        let [ab, mid] = ffn.as_ref().unwrap();
        dev.rmsnorm(h, &layer.ffn_norm, s.norm_eps, None, n)?;
        let c = pool.quantize(n, &self.quants[layer.q_ffn_in], trace)?;
        dev.gemm(c, &self.weights[layer.w_gate_up], ab)?;
        dev.swiglu(ab, mid)?;
        let c = pool.quantize(mid, &self.quants[layer.q_ffn_mid], trace)?;
        dev.gemm(c, &self.weights[layer.w_down], y)?;
        dev.add(h, y, h)
    }
}
