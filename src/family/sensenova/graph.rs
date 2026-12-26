//! SenseNova's device graph. The trunk is the release's Qwen3.5 text model:
//! pre-norm residual layers, causal gated-delta-net recurrence, and full
//! (non-causal) attention in every fourth layer. The final norm is applied
//! only to the read-out row; the separate 255-row head is float.

use crate::backend::{
    AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, GdnShape, Graph, Mask, Quant, Rows, Tensor, Weight, DTYPE_BF16, DTYPE_F16, DTYPE_F32,
    BLOCK_FFN, BLOCK_GATED_ATTENTION, BLOCK_GDN, FEATURE_FULL_ATTENTION,
    FEATURE_PRENORM, OP_ADD, OP_ATTENTION_ROPE, OP_GATE, OP_GDN,
};
use crate::d1q::{Manifest, SafeTensors};
use crate::family::load::{CodesPool, Loader};
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind { DeltaNet, Attention }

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
    pub classes: usize,
    pub rope_theta: f64,
    pub rope_dim: u32,
    pub gdn: GdnShape,
    pub conv_kernel: usize,
}

impl Spec {
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let backbone = if cfg.get("backbone").is_some() { &cfg["backbone"] } else { cfg };
        let text = if backbone.get("text_config").is_some() { &backbone["text_config"] } else { backbone };
        if text["model_type"].as_str() != Some("qwen3_5_text") {
            bail!("config: expected a Qwen3.5 text trunk");
        }
        let num = |k: &str| -> Result<usize> { text[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config: `{k}` missing")) };
        let layer_types = text["layer_types"].as_array().ok_or_else(|| anyhow!("config: `layer_types` missing"))?
            .iter().map(|t| match t.as_str() {
                Some("linear_attention") => Ok(LayerKind::DeltaNet),
                Some("full_attention") => Ok(LayerKind::Attention),
                other => Err(anyhow!("config: layer type {other:?} is not supported")),
            }).collect::<Result<Vec<_>>>()?;
        if layer_types.len() != num("num_hidden_layers")? { bail!("config: layer count mismatch"); }
        if text["attn_output_gate"].as_bool() != Some(true) { bail!("config: only attn_output_gate checkpoints are supported"); }
        if text["attention_bias"].as_bool() == Some(true) { bail!("config: attention_bias is not supported"); }
        if text["hidden_act"].as_str().unwrap_or("silu") != "silu" { bail!("config: hidden_act is not supported"); }
        if text["mlp_only_layers"].as_array().is_some_and(|a| !a.is_empty()) { bail!("config: mlp_only_layers is not supported"); }
        let rope = &text["rope_parameters"];
        if rope["rope_type"].as_str().unwrap_or("default") != "default" { bail!("config: rope_type is not supported"); }
        let (hidden, heads) = (num("hidden_size")?, num("num_attention_heads")?);
        let head_dim = text["head_dim"].as_u64().map_or(hidden / heads, |d| d as usize);
        let factor = rope["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let rope_dim = (head_dim as f64 * factor) as u32;
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim as usize > head_dim { bail!("config: invalid rotary width"); }
        let gdn = GdnShape {
            key_heads: num("linear_num_key_heads")? as u32,
            value_heads: num("linear_num_value_heads")? as u32,
            key_dim: num("linear_key_head_dim")? as u32,
            value_dim: num("linear_value_head_dim")? as u32,
        };
        if gdn.key_heads == 0 || !gdn.value_heads.is_multiple_of(gdn.key_heads) { bail!("config: invalid gated-delta-net heads"); }
        let classes = cfg["head"]["num_classes"].as_u64().map(|v| v as usize).or_else(|| cfg["num_classes"].as_u64().map(|v| v as usize)).unwrap_or(255);
        Ok(Spec {
            layer_types, hidden, intermediate: num("intermediate_size")?, heads, kv_heads: num("num_key_value_heads")?, head_dim,
            norm_eps: text["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, vocab: num("vocab_size")?, classes,
            rope_theta: rope["rope_theta"].as_f64().ok_or_else(|| anyhow!("config: rope_theta missing"))?, rope_dim, gdn,
            conv_kernel: num("linear_conv_kernel_dim")?,
        })
    }

    pub fn gdn_qkv(&self) -> usize { (2 * self.gdn.key_heads * self.gdn.key_dim + self.gdn.value_heads * self.gdn.value_dim) as usize }
    pub fn gdn_out(&self) -> usize { (self.gdn.value_heads * self.gdn.value_dim) as usize }
    fn attn_shape(&self) -> AttnShape { AttnShape { heads: self.heads as u32, kv_heads: self.kv_heads as u32, head_dim: self.head_dim as u32, reserved: 0 } }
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

pub struct Model {
    pub dev: Device,
    pub caps: Caps,
    pub spec: Spec,
    pub manifest: Manifest,
    /// Token embedding and the separate classification head in one table.
    /// Head row `i` is at `vocab + i`; this lets the existing graph ABI read
    /// both without changing its meaning.
    table: Tensor,
    final_norm: Tensor,
    layers: Vec<Layer>,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
    pub attention_rows: usize,
    pub level: Level,
    blocks: Vec<Block>,
    graph: Option<Graph>,
}

impl Drop for Model {
    fn drop(&mut self) { self.graph = None; self.blocks.clear(); }
}

/// Upload the embedding and the separate head as one table. The backend's
/// existing `glint_head` then reads head row `i` at `vocab + i`.
fn combine_table(dev: &Device, st: &SafeTensors, vocab: usize, classes: usize, d: usize) -> Result<Tensor> {
    let (embed, embed_shape) = st.bytes("float.embed_tokens.weight", st.entry("float.embed_tokens.weight")?.dtype.as_str())?;
    let (head, head_shape) = st.bytes("float.lm_head.weight", st.entry("float.lm_head.weight")?.dtype.as_str())?;
    if embed_shape != [vocab, d] || head_shape != [classes, d] { bail!("embedding/head shape mismatch"); }
    let dtype = st.entry("float.embed_tokens.weight")?.dtype.clone();
    if st.entry("float.lm_head.weight")?.dtype != dtype { bail!("embedding and head must have the same dtype"); }
    let code = match dtype.as_str() { "BF16" => DTYPE_BF16, "F16" => DTYPE_F16, "F32" => DTYPE_F32, other => bail!("unsupported table dtype {other}") };
    let mut bytes = Vec::with_capacity(embed.len() + head.len());
    bytes.extend_from_slice(embed);
    bytes.extend_from_slice(head);
    dev.tensor(code, &bytes, vocab + classes, d)
}

fn needs(level: Level) -> Features {
    let blocks = (1 << BLOCK_GDN) | (1 << BLOCK_GATED_ATTENTION) | (1 << BLOCK_FFN);
    match level {
        Level::Stages => Features { level: 2, ops: OP_ADD | OP_ATTENTION_ROPE | OP_GATE | OP_GDN, block_kinds: 0, flags: 0 },
        Level::Blocks => Features { level: 2, ops: 0, block_kinds: blocks, flags: FEATURE_PRENORM | FEATURE_FULL_ATTENTION },
        // every question is its own complete sequence: one chain, so no branching is needed
        Level::Graph => Features { level: 2, ops: 0, block_kinds: blocks, flags: FEATURE_PRENORM | FEATURE_FULL_ATTENTION },
    }
}

impl Model {
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>) -> Result<Model> {
        let manifest = Manifest::from_file(st)?;
        let caps = dev.caps()?;
        let have = dev.features()?;
        let level = match level {
            Some(l) if caps.flags & l.flag() == 0 => bail!("backend `{}` does not implement the {l:?} level", dev.name()),
            Some(l) => l,
            None => {
                let preferred = match caps.preferred_level { 3 => Level::Graph, 2 => Level::Blocks, _ => Level::Stages };
                let offered: Vec<Level> = [preferred, Level::Graph, Level::Blocks, Level::Stages].into_iter().filter(|l| caps.flags & l.flag() != 0).collect();
                match offered.iter().find(|l| have.missing(&needs(**l)).is_none()).or(offered.first()) {
                    Some(l) => *l,
                    None => bail!("backend `{}` reports no usable level", dev.name()),
                }
            }
        };
        dev.require(&needs(level), "the sensenova family (Qwen3.5 trunk with full attention and a classification head)")?;
        if let Err(why) = manifest.cost(&caps, dev.name()) { bail!("{why}; refusing to load a file the backend would have to unpack"); }
        let mut ld = Loader::new(dev, st, &manifest, "float.".to_string());
        let d = spec.hidden;
        let final_norm = ld.float("norm.weight", 1, d)?;
        let table = combine_table(dev, st, spec.vocab, spec.classes, d)?;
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
                    let hv = spec.gdn.value_heads as usize;
                    Mixer::DeltaNet {
                        q_in, w_qkv, w_z, q_out, w_out,
                        ab: ld.float(&format!("{p}linear_attn.in_proj_ab.weight"), 2 * hv, d)?,
                        kernel: ld.float(&format!("{p}linear_attn.conv1d.weight"), spec.gdn_qkv(), spec.conv_kernel)?,
                        a_log: ld.float(&format!("{p}linear_attn.A_log"), 1, hv)?,
                        dt_bias: ld.float(&format!("{p}linear_attn.dt_bias"), 1, hv)?,
                        norm: ld.float(&format!("{p}linear_attn.norm.weight"), 1, spec.gdn.value_dim as usize)?,
                    }
                }
                LayerKind::Attention => {
                    let q_in = ld.quant(&l("attn_in"))?;
                    let w_qkv = ld.weight(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q_in)?;
                    let w_gate = ld.weight(&[l("self_attn.q_gate")], q_in)?;
                    let q_out = ld.quant(&l("attn_out"))?;
                    let w_o = ld.weight(&[l("self_attn.o_proj")], q_out)?;
                    Mixer::Attention {
                        q_in, w_qkv, w_gate, q_out, w_o,
                        q_norm: ld.float(&format!("{p}self_attn.q_norm.weight"), 1, spec.head_dim)?,
                        k_norm: ld.float(&format!("{p}self_attn.k_norm.weight"), 1, spec.head_dim)?,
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
                q_ffn_in, w_gate_up, q_ffn_mid, w_down,
            });
        }
        if ld.linears.len() != manifest.linears.len() { bail!("the file has {} linears, the graph uses {}", ld.linears.len(), manifest.linears.len()); }
        let Loader { weights, quants, linears, .. } = ld;
        let mut blocks = Vec::new();
        let mut graph = None;
        if level != Level::Stages {
            let eps = spec.norm_eps;
            for l in &layers {
                let desc = match &l.mixer {
                    Mixer::DeltaNet { q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out } => BlockDesc::Gdn {
                        norm_in: &l.mixer_norm, q_in: &quants[*q_in].1, w_qkv: &weights[*w_qkv], w_z: &weights[*w_z], ab, kernel, a_log, dt_bias, norm,
                        q_out: &quants[*q_out].1, w_out: &weights[*w_out], eps, shape: spec.gdn,
                    },
                    Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } => BlockDesc::GatedAttention {
                        norm_in: &l.mixer_norm, q_in: &quants[*q_in].1, w_qkv: &weights[*w_qkv], w_gate: &weights[*w_gate], q_norm, k_norm,
                        q_out: &quants[*q_out].1, w_o: &weights[*w_o], eps, shape: spec.attn_shape(), rope_theta: spec.rope_theta, rope_dim: spec.rope_dim,
                        branch: false, full: true,
                    },
                };
                blocks.push(dev.block(&desc)?);
                blocks.push(dev.block(&BlockDesc::Ffn {
                    norm_in: &l.ffn_norm, q_in: &quants[l.q_ffn_in].1, w_ab: &weights[l.w_gate_up], q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w_down], norm_out: None, eps,
                })?);
            }
            if level == Level::Graph {
                graph = Some(dev.graph(&blocks, &table, &final_norm, eps)?);
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, table, final_norm, layers, weights, quants, linears, attention_rows, level, blocks, graph })
    }

    pub fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        let r = *self.linears.get(name)?;
        Some((&self.weights[r.weight], r, &self.quants[r.quant].1))
    }
    pub fn linear_names(&self) -> Vec<String> { let mut v: Vec<String> = self.linears.keys().cloned().collect(); v.sort(); v }

    /// One complete question sequence. `slots` is the read-out row and `tokens`
    /// are row indices in the separate 255-row head (not tokenizer IDs).
    pub fn forward(&self, ids: &[i32], slots: &[i32], tokens: &[i32], cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<f32>> {
        let t = ids.len();
        if t == 0 || slots.iter().any(|r| *r < 0 || *r as usize >= t) { bail!("forward: invalid read-out rows"); }
        let (dev, s) = (&self.dev, &self.spec);
        if ids.iter().any(|id| *id < 0 || *id as usize >= s.vocab) || tokens.iter().any(|id| *id < 0 || *id as usize >= s.classes) {
            bail!("forward: token or classification-head row out of range");
        }
        if self.level != Level::Stages && trace.is_some() { bail!("intermediate values can only be traced at the stages level"); }
        if let Some(graph) = &self.graph {
            let head_tokens: Vec<i32> = tokens.iter().map(|id| *id + s.vocab as i32).collect();
            // `state_len == T` is the ABI's single-chain sentinel for GDN.
            // Full-attention blocks still receive the group IDs and use an
            // empty state, so their set mask remains non-causal.
            return dev.graph_run(graph, ids, t, &vec![1; t], slots, &head_tokens);
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return Err(Cancelled.into()); }
            Ok(())
        };
        let (d, eps) = (s.hidden, s.norm_eps);
        let h = dev.buffer(t, d)?;
        dev.embed(&self.table, ids, &h)?;
        let finish = |h: &Buffer| -> Result<Vec<f32>> {
            let picked = dev.buffer(slots.len(), d)?;
            dev.gather(h, slots, &picked)?;
            dev.rmsnorm(&picked, &self.final_norm, eps, None, &picked)?;
            let head_tokens: Vec<i32> = tokens.iter().map(|id| *id + s.vocab as i32).collect();
            dev.head(&picked, &self.table, &head_tokens)
        };
        if self.level == Level::Blocks {
            let groups = vec![1; t];
            // One complete question is one chain for the causal GDN. The
            // full-attention blocks interpret the same context as an empty
            // state plus one group, which is non-causal attention.
            let rows = Rows::Branched { state_len: t, group: &groups };
            for block in &self.blocks {
                check()?;
                dev.block_run_rows(block, rows, &h)?;
            }
            return finish(&h);
        }
        let shape = s.attn_shape();
        let (n, y) = (dev.buffer(t, d)?, dev.buffer(t, d)?);
        let (ffn_ab, ffn_mid) = (dev.buffer(t, 2 * s.intermediate)?, dev.buffer(t, s.intermediate)?);
        let mut gdn: Option<[Buffer; 4]> = None;
        let mut attn: Option<[Buffer; 3]> = None;
        let groups = vec![1; t];
        let mask = Mask::Set { state_len: 0, group: &groups };
        let mut pool = CodesPool::new(dev, t);
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.mixer_norm, eps, None, &n)?;
            match &layer.mixer {
                Mixer::DeltaNet { q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out } => {
                    if gdn.is_none() { gdn = Some([dev.buffer(t, s.gdn_qkv())?, dev.buffer(t, s.gdn_out())?, dev.buffer(t, 2 * s.gdn.value_heads as usize)?, dev.buffer(t, s.gdn_out())?]); }
                    let [qkv, z, gates, out] = gdn.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.gemm(c, &self.weights[*w_z], z)?;
                    dev.linear(&n, ab, gates)?;
                    dev.gdn(qkv, z, gates, &s.gdn, kernel, a_log, dt_bias, norm, eps, Rows::Chain, out)?;
                    let c = pool.quantize(out, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_out], &y)?;
                }
                Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } => {
                    if attn.is_none() {
                        let wide = s.heads * s.head_dim;
                        attn = Some([dev.buffer(t, (s.heads + 2 * s.kv_heads) * s.head_dim)?, dev.buffer(t, wide)?, dev.buffer(t, wide)?]);
                    }
                    let [qkv, gate, out] = attn.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.gemm(c, &self.weights[*w_gate], gate)?;
                    dev.attention_prepare_rope(qkv, &shape, q_norm, k_norm, eps, s.rope_theta, s.rope_dim, None)?;
                    let mut q0 = 0;
                    while q0 < t {
                        check()?;
                        let nq = self.attention_rows.min(t - q0);
                        dev.attention(qkv, None, &shape, &mask, q0, nq, out)?;
                        q0 += nq;
                    }
                    dev.gate(out, gate, out)?;
                    let c = pool.quantize(out, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_o], &y)?;
                }
            }
            dev.add(&h, &y, &h)?;
            check()?;
            dev.rmsnorm(&h, &layer.ffn_norm, eps, None, &n)?;
            let c = pool.quantize(&n, &self.quants[layer.q_ffn_in], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_gate_up], &ffn_ab)?;
            dev.swiglu(&ffn_ab, &ffn_mid)?;
            let c = pool.quantize(&ffn_mid, &self.quants[layer.q_ffn_mid], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_down], &y)?;
            dev.add(&h, &y, &h)?;
        }
        check()?;
        finish(&h)
    }
}
