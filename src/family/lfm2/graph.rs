//! d1-3B on a device: what its d1q container holds, and the layer graph that
//! drives the backend over it at the level the backend takes.
//!
//! The trunk is LFM2.5 as the release runs it (`hybrid.py`, `lfm2_vl.py`).
//! Every layer is two pre-norm residual halves:
//!
//! ```text
//!   h += operator(rmsnorm(h, operator_norm))         gated causal convolution, or causal attention
//!   h += w2(silu(w1 n) * (w3 n)),  n = rmsnorm(h, ffn_norm)
//! ```
//!
//! and the final norm (`embedding_norm`) is applied only to the rows read.
//! The convolution and the feed-forward are the d1 family's operations with
//! other sizes. What is not d1's: no norm after either half, no gate on the
//! attention heads, plain causal attention in every attention layer, the
//! whole head rotated, and a branched sequence in place of a question set
//! (the convolution restarts from the state at every question, where d1's
//! runs across them).

use crate::backend::{
    AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, Graph, Mask, Quant, Rows, Tensor, Weight, BLOCK_CONV, BLOCK_CONV_BRANCH, BLOCK_FFN,
    BLOCK_GATED_ATTENTION, FEATURE_BRANCH, FEATURE_PRENORM, FEATURE_UNGATED, OP_ADD, OP_ATTENTION_ROPE, OP_CONV_BRANCH, OP_MASK_BRANCH,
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
    Conv,
    /// `full_attention`: causal over everything before the token.
    Attention,
}

/// The architecture a release's `config.json` records.
#[derive(Clone, Debug)]
pub struct Spec {
    pub layer_types: Vec<LayerKind>,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub conv_kernel: usize,
    pub vocab: usize,
    pub rope_theta: f64,
}

impl Spec {
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let text = cfg.get("text_config").unwrap_or(cfg);
        let num = |k: &str| -> Result<usize> { text[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config.json: `{k}` missing")) };
        // what the graph below assumes, checked so that another checkpoint is refused and not misread
        match text["model_type"].as_str() {
            Some("lfm2") => {}
            other => bail!("config.json: model_type {other:?} is not an LFM2 text trunk"),
        }
        match cfg["d1_attention"].as_str() {
            None | Some("causal") => {}
            Some(other) => bail!("config.json: d1_attention is `{other}`; the lfm2 family serves causal checkpoints only"),
        }
        let layer_types = text["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json: `layer_types` missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("conv") => Ok(LayerKind::Conv),
                Some("full_attention") => Ok(LayerKind::Attention),
                other => Err(anyhow!("config.json: layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_types.is_empty() || text["num_hidden_layers"].as_u64().is_some_and(|n| n as usize != layer_types.len()) {
            bail!("config.json: {} layer types for {} layers", layer_types.len(), text["num_hidden_layers"]);
        }
        if text["conv_bias"].as_bool().unwrap_or(false) {
            bail!("config.json: conv_bias is not supported");
        }
        let tied = text["tie_word_embeddings"].as_bool().or(cfg["tie_word_embeddings"].as_bool()).unwrap_or(true);
        if !tied {
            bail!("config.json: only checkpoints whose output table is the token embedding are supported");
        }
        let rope = &text["rope_parameters"];
        if rope["rope_type"].as_str().unwrap_or("default") != "default" {
            bail!("config.json: rope_type {} is not supported", rope["rope_type"]);
        }
        let rope_theta = rope["rope_theta"].as_f64().or(text["rope_theta"].as_f64()).ok_or_else(|| anyhow!("config.json: rope_theta missing"))?;
        let (hidden, heads, kv_heads) = (num("hidden_size")?, num("num_attention_heads")?, num("num_key_value_heads")?);
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            bail!("config.json: {heads} heads over {kv_heads} key/value heads");
        }
        let head_dim = text["head_dim"].as_u64().map_or(hidden / heads, |d| d as usize);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            bail!("config.json: heads of {head_dim}");
        }
        // the release's sizing rule of the feed-forward (`lfm2_vl.MLP`)
        let mut intermediate = num("intermediate_size")?;
        if text["block_auto_adjust_ff_dim"].as_bool().unwrap_or(false) {
            intermediate = (2.0 * intermediate as f64 / 3.0) as usize;
            if let Some(m) = text["block_ffn_dim_multiplier"].as_f64() {
                let of = num("block_multiple_of")?;
                intermediate = (m * intermediate as f64) as usize;
                intermediate = of * intermediate.div_ceil(of);
            }
        }
        let conv_kernel = num("conv_L_cache")?;
        if conv_kernel == 0 {
            bail!("config.json: conv_L_cache is 0");
        }
        Ok(Spec {
            layer_types,
            hidden,
            intermediate,
            heads,
            kv_heads,
            head_dim,
            norm_eps: text["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            conv_kernel,
            vocab: num("vocab_size")?,
            rope_theta,
        })
    }

    fn attn_shape(&self) -> AttnShape {
        AttnShape { heads: self.heads as u32, kv_heads: self.kv_heads as u32, head_dim: self.head_dim as u32, reserved: 0 }
    }
}

enum Operator {
    Conv { q_in: usize, w_in: usize, kernel: Tensor, q_out: usize, w_out: usize },
    Attention { q_in: usize, w_qkv: usize, q_norm: Tensor, k_norm: Tensor, q_out: usize, w_o: usize },
}

struct Layer {
    operator_norm: Tensor,
    op: Operator,
    ffn_norm: Tensor,
    q_ffn_in: usize,
    w13: usize,
    q_ffn_mid: usize,
    w2: usize,
}

pub struct Model {
    pub dev: Device,
    pub caps: Caps,
    pub spec: Spec,
    pub manifest: Manifest,
    embed: Tensor,
    final_norm: Tensor,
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
    blocks: Vec<Block>,
    graph: Option<Graph>,
}

impl Drop for Model {
    fn drop(&mut self) {
        self.graph = None;
        self.blocks.clear();
    }
}

/// What a level needs of a backend beyond feature level 1, one causal row per question.
fn needs(level: Level) -> Features {
    let blocks = (1 << BLOCK_CONV) | (1 << BLOCK_GATED_ATTENTION) | (1 << BLOCK_FFN);
    match level {
        Level::Stages => Features { level: 2, ops: OP_ADD | OP_ATTENTION_ROPE, block_kinds: 0, flags: 0 },
        Level::Blocks | Level::Graph => Features { level: 2, ops: 0, block_kinds: blocks, flags: FEATURE_PRENORM | FEATURE_UNGATED },
    }
}

/// What it needs further to run a request as one branched sequence.
fn needs_branched(level: Level) -> Features {
    match level {
        Level::Stages => Features { level: 2, ops: OP_MASK_BRANCH | OP_CONV_BRANCH, block_kinds: 0, flags: 0 },
        Level::Blocks | Level::Graph => Features { level: 2, ops: 0, block_kinds: 1 << BLOCK_CONV_BRANCH, flags: FEATURE_BRANCH },
    }
}

impl Model {
    /// Upload a d1q container to the device. Refuses a backend that lacks an
    /// operation the graph needs, and a file holding a precision pair the
    /// device does not multiply natively. `branch` = run a request as one
    /// branched sequence when the backend can.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>, branch: bool) -> Result<Model> {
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
                match offered.iter().find(|l| have.missing(&needs(**l)).is_none()).or(offered.first()) {
                    Some(l) => *l,
                    None => bail!("backend `{}` reports no usable level", dev.name()),
                }
            }
        };
        dev.require(&needs(level), "the lfm2 family (LFM2.5 trunk)")?;
        let branched = branch && have.missing(&needs_branched(level)).is_none();
        if let Err(why) = manifest.cost(&caps, dev.name()) {
            bail!("{why}; refusing to load a file the backend would have to unpack");
        }
        let mut ld = Loader::new(dev, st, &manifest, "float.".to_string());
        let d = spec.hidden;
        let embed = ld.float("embed_tokens.weight", spec.vocab, d)?;
        let final_norm = ld.float("embedding_norm.weight", 1, d)?;
        let mut layers = Vec::new();
        for (i, kind) in spec.layer_types.iter().enumerate() {
            let p = format!("layers.{i}.");
            let l = |s: &str| format!("L{i}.{s}");
            let op = match kind {
                LayerKind::Conv => {
                    let q_in = ld.quant(&l("conv_in"))?;
                    let w_in = ld.weight(&[l("conv.in_proj")], q_in)?;
                    let q_out = ld.quant(&l("conv_out"))?;
                    let w_out = ld.weight(&[l("conv.out_proj")], q_out)?;
                    let kernel = ld.float(&format!("{p}conv.conv.weight"), d, spec.conv_kernel)?;
                    Operator::Conv { q_in, w_in, kernel, q_out, w_out }
                }
                LayerKind::Attention => {
                    let q_in = ld.quant(&l("attn_in"))?;
                    let w_qkv = ld.weight(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q_in)?;
                    let q_out = ld.quant(&l("attn_out"))?;
                    let w_o = ld.weight(&[l("self_attn.out_proj")], q_out)?;
                    Operator::Attention {
                        q_in,
                        w_qkv,
                        q_norm: ld.float(&format!("{p}self_attn.q_layernorm.weight"), 1, spec.head_dim)?,
                        k_norm: ld.float(&format!("{p}self_attn.k_layernorm.weight"), 1, spec.head_dim)?,
                        q_out,
                        w_o,
                    }
                }
            };
            let q_ffn_in = ld.quant(&l("ffn_in"))?;
            let w13 = ld.weight(&[l("feed_forward.w1"), l("feed_forward.w3")], q_ffn_in)?;
            let q_ffn_mid = ld.quant(&l("ffn_mid"))?;
            let w2 = ld.weight(&[l("feed_forward.w2")], q_ffn_mid)?;
            layers.push(Layer {
                operator_norm: ld.float(&format!("{p}operator_norm.weight"), 1, d)?,
                op,
                ffn_norm: ld.float(&format!("{p}ffn_norm.weight"), 1, d)?,
                q_ffn_in,
                w13,
                q_ffn_mid,
                w2,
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
                let desc = match &l.op {
                    Operator::Conv { q_in, w_in, kernel, q_out, w_out } => BlockDesc::Conv {
                        norm_in: &l.operator_norm,
                        q_in: &quants[*q_in].1,
                        w_in: &weights[*w_in],
                        kernel,
                        q_out: &quants[*q_out].1,
                        w_out: &weights[*w_out],
                        norm_out: None,
                        eps,
                        branch: branched,
                    },
                    Operator::Attention { q_in, w_qkv, q_norm, k_norm, q_out, w_o } => BlockDesc::GatedAttention {
                        norm_in: &l.operator_norm,
                        q_in: &quants[*q_in].1,
                        w_qkv: &weights[*w_qkv],
                        w_gate: None,
                        q_norm,
                        k_norm,
                        q_out: &quants[*q_out].1,
                        w_o: &weights[*w_o],
                        eps,
                        shape: spec.attn_shape(),
                        rope_theta: spec.rope_theta,
                        rope_dim: spec.head_dim as u32,
                        branch: branched,
                        full: false,
                    },
                };
                blocks.push(dev.block(&desc)?);
                blocks.push(dev.block(&BlockDesc::Ffn {
                    norm_in: &l.ffn_norm,
                    q_in: &quants[l.q_ffn_in].1,
                    w_ab: &weights[l.w13],
                    q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w2],
                    norm_out: None,
                    eps,
                })?);
            }
            if level == Level::Graph {
                graph = Some(dev.graph(&blocks, &embed, &final_norm, eps)?);
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, embed, final_norm, layers, weights, quants, linears, attention_rows, level, branched, blocks, graph })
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
    /// branch). Returns the logits of the vocabulary rows `tokens` at the
    /// rows `slots`, [slots.len() * tokens.len()]. `features`: rows that
    /// replace the embedding of the tokens at the given positions (the vision
    /// tower's, for the placeholders).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ids: &[i32],
        branches: Option<(usize, &[i32])>,
        slots: &[i32],
        tokens: &[i32],
        features: Option<(&Buffer, &[i32])>,
        cancel: Option<&AtomicBool>,
        mut trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        let rows = match branches {
            Some((state_len, group)) => {
                if group.len() != t || state_len > t {
                    bail!("forward: {t} ids, {} groups, state {state_len}", group.len());
                }
                if !self.branched && state_len < t {
                    bail!("forward: a branched sequence on a model loaded for one row per question");
                }
                Rows::Branched { state_len, group }
            }
            None => Rows::Chain,
        };
        if t == 0 || slots.is_empty() || tokens.is_empty() || slots.iter().any(|r| *r < 0 || *r as usize >= t) {
            bail!("forward: {t} ids, rows read {slots:?}, {} tokens scored", tokens.len());
        }
        let (dev, s) = (&self.dev, &self.spec);
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        if let Some((f, at)) = features {
            if f.rows != at.len() || f.cols != s.hidden || at.iter().any(|r| *r < 0 || *r as usize >= t) {
                bail!("forward: {} feature rows of width {} for {} positions", f.rows, f.cols, at.len());
            }
        }
        // the whole-forward call takes tokens only: a sequence with pictures is run block by block
        if let Some(graph) = self.graph.as_ref().filter(|_| features.is_none()) {
            return match rows {
                Rows::Branched { state_len, group } => dev.graph_run(graph, ids, state_len, group, slots, tokens),
                Rows::Chain => dev.graph_run(graph, ids, t, &vec![-1; t], slots, tokens),
            };
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let (d, eps) = (s.hidden, s.norm_eps);
        let h = dev.buffer(t, d)?;
        dev.embed(&self.embed, ids, &h)?;
        if let Some((f, at)) = features {
            dev.scatter(f, at, &h)?;
        }
        let finish = |h: &Buffer| -> Result<Vec<f32>> {
            let picked = dev.buffer(slots.len(), d)?;
            dev.gather(h, slots, &picked)?;
            dev.rmsnorm(&picked, &self.final_norm, eps, None, &picked)?;
            dev.head(&picked, &self.embed, tokens)
        };
        if self.level != Level::Stages {
            for block in &self.blocks {
                check()?;
                dev.block_run_rows(block, rows, &h)?;
            }
            return finish(&h);
        }

        let shape = s.attn_shape();
        let (n, y) = (dev.buffer(t, d)?, dev.buffer(t, d)?);
        let (ab, mid) = (dev.buffer(t, 2 * s.intermediate)?, dev.buffer(t, s.intermediate)?);
        // convolution: B, C, X and the gated result; attention: projections and output
        let mut conv: Option<[Buffer; 2]> = None;
        let mut attn: Option<[Buffer; 2]> = None;
        let positions: Option<Vec<i32>> = match rows {
            Rows::Chain => None,
            Rows::Branched { state_len, group } => {
                let mut pos = vec![0i32; t];
                for i in 1..t {
                    let first = i >= state_len && (i == state_len || group[i] != group[i - 1]);
                    pos[i] = if first { state_len as i32 } else { pos[i - 1] + 1 };
                }
                Some(pos)
            }
        };
        let mask = match rows {
            Rows::Chain => Mask::Window(u32::MAX),
            Rows::Branched { state_len, .. } if state_len == t => Mask::Window(u32::MAX),
            Rows::Branched { state_len, group } => Mask::Branch { state_len, group },
        };
        let mut pool = CodesPool::new(dev, t);
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.operator_norm, eps, None, &n)?;
            match &layer.op {
                Operator::Conv { q_in, w_in, kernel, q_out, w_out } => {
                    if conv.is_none() {
                        conv = Some([dev.buffer(t, 3 * d)?, dev.buffer(t, d)?]);
                    }
                    let [bcx, gated] = conv.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_in], bcx)?;
                    match rows {
                        Rows::Branched { state_len, .. } if state_len < t => dev.conv_gate_branch(bcx, kernel, rows, gated)?,
                        _ => dev.conv_gate(bcx, kernel, gated)?,
                    }
                    let c = pool.quantize(gated, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_out], &y)?;
                }
                Operator::Attention { q_in, w_qkv, q_norm, k_norm, q_out, w_o } => {
                    if attn.is_none() {
                        attn = Some([dev.buffer(t, (s.heads + 2 * s.kv_heads) * s.head_dim)?, dev.buffer(t, s.heads * s.head_dim)?]);
                    }
                    let [qkv, out] = attn.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.attention_prepare_rope(qkv, &shape, q_norm, k_norm, eps, s.rope_theta, s.head_dim as u32, positions.as_deref())?;
                    let mut q0 = 0;
                    while q0 < t {
                        check()?;
                        let nq = self.attention_rows.min(t - q0);
                        dev.attention(qkv, None, &shape, &mask, q0, nq, out)?;
                        q0 += nq;
                    }
                    let c = pool.quantize(out, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_o], &y)?;
                }
            }
            dev.add(&h, &y, &h)?;
            check()?;
            dev.rmsnorm(&h, &layer.ffn_norm, eps, None, &n)?;
            let c = pool.quantize(&n, &self.quants[layer.q_ffn_in], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w13], &ab)?;
            dev.swiglu(&ab, &mid)?;
            let c = pool.quantize(&mid, &self.quants[layer.q_ffn_mid], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w2], &y)?;
            dev.add(&h, &y, &h)?;
        }
        check()?;
        finish(&h)
    }
}
