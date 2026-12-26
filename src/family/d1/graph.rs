//! The d1 model: what a d1q container holds on the device, and the layer
//! graph that drives the backend over it at the level the backend takes.
//!
//! The graph is LFM3's language model as the release runs it for a decision
//! (`modeling_lfm3.py`): sandwich RMSNorm around a gated short convolution or
//! gated attention, then around a SwiGLU feed-forward; the final norm is
//! applied only to the rows that are read.

use crate::backend::{AttnShape, Block, BlockDesc, Buffer, Caps, Codes, Device, Graph, Mask, Quant, Tensor, Weight, DTYPE_BF16};
use crate::d1q::{Manifest, SafeTensors};
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Conv,
    FullAttention,
    SlidingAttention,
}

/// The architecture and prompt settings a release's `config.json` records.
#[derive(Clone, Debug)]
pub struct Spec {
    pub layer_types: Vec<LayerKind>,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub sliding_window: u32,
    pub conv_kernel: usize,
    pub vocab: usize,
    /// (theta, rotated angle count) for full and sliding attention layers.
    pub rope_full: (f64, u32),
    pub rope_sliding: (f64, u32),
    /// Option-code scheme (`d1_codes`).
    pub codes: u32,
    /// Most questions packed after one state (`d1_set_size`).
    pub set_size: usize,
    /// What the template writes between the assistant header and the answer.
    pub lead: String,
}

impl Spec {
    /// From the release's `config.json`.
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let text = cfg.get("text_config").unwrap_or(cfg);
        let num = |v: &Value, k: &str| -> Result<u64> { v[k].as_u64().ok_or_else(|| anyhow!("config.json: `{k}` missing")) };
        let layer_types = text["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json: `layer_types` missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("conv") => Ok(LayerKind::Conv),
                Some("full_attention") => Ok(LayerKind::FullAttention),
                Some("sliding_attention") => Ok(LayerKind::SlidingAttention),
                other => Err(anyhow!("config.json: layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = num(text, "hidden_size")? as usize;
        let heads = num(text, "num_attention_heads")? as usize;
        let head_dim = text["head_dim"].as_u64().map_or(hidden / heads, |d| d as usize);
        let rope = |kind: &str| -> Result<(f64, u32)> {
            let p = &text["rope_parameters"][kind];
            if p.is_null() {
                return Ok((10000.0, (head_dim / 2) as u32));
            }
            if p["rope_type"].as_str().unwrap_or("default") != "default" {
                bail!("config.json: rope_type {} is not supported", p["rope_type"]);
            }
            let theta = p["rope_theta"].as_f64().ok_or_else(|| anyhow!("config.json: rope_theta missing for {kind}"))?;
            let factor = p["partial_rotary_factor"].as_f64().unwrap_or(1.0);
            Ok((theta, ((factor * head_dim as f64) as u32) / 2))
        };
        let attention = cfg["d1_attention"].as_str().unwrap_or("causal");
        if attention != "set" {
            bail!("config.json: d1_attention is `{attention}`; this gds serves `set` checkpoints only");
        }
        if text["conv_bias"].as_bool().unwrap_or(false) {
            bail!("config.json: conv_bias is not supported");
        }
        if !text["use_sandwich_norm"].as_bool().unwrap_or(false) {
            bail!("config.json: only sandwich-norm checkpoints are supported");
        }
        if cfg["d1_prompt"].as_u64().unwrap_or(1) != 1 {
            bail!("config.json: d1_prompt {} is not supported (prompt 1 only)", cfg["d1_prompt"]);
        }
        let model_type = cfg["model_type"].as_str().unwrap_or("");
        let lead = match model_type {
            "lfm3" | "lfm3_vl" | "lfm3_omni" => "<think></think>".to_string(),
            other => bail!("config.json: model_type `{other}` has no known answer lead"),
        };
        Ok(Spec {
            layer_types,
            hidden,
            intermediate: num(text, "intermediate_size")? as usize,
            heads,
            kv_heads: num(text, "num_key_value_heads")? as usize,
            head_dim,
            norm_eps: text["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            sliding_window: text["sliding_window"].as_u64().unwrap_or(0) as u32,
            conv_kernel: text["conv_L_cache"].as_u64().unwrap_or(0) as usize,
            vocab: num(text, "vocab_size")? as usize,
            rope_full: rope("full_attention")?,
            rope_sliding: rope("sliding_attention")?,
            codes: cfg["d1_codes"].as_u64().unwrap_or(1) as u32,
            set_size: cfg["d1_set_size"].as_u64().unwrap_or(4) as usize,
            lead,
        })
    }
}

enum Operator {
    Conv { q_in: usize, w_in: usize, kernel: Tensor, q_out: usize, w_out: usize },
    Attention { q_in: usize, w_qkv: usize, gate: Tensor, q_norm: Tensor, k_norm: Tensor, q_out: usize, w_o: usize, sliding: bool },
}

struct Layer {
    operator_norm: Tensor,
    post_operator_norm: Tensor,
    ffn_norm: Tensor,
    post_ffn_norm: Tensor,
    op: Operator,
    q_ffn_in: usize,
    w13: usize,
    q_ffn_mid: usize,
    w2: usize,
}

struct CodesPool<'a> {
    dev: &'a Device,
    rows: usize,
    map: HashMap<(usize, u32), Codes>,
}

impl CodesPool<'_> {
    /// Rotate and quantize `x` into this request's codes of the quantizer's shape.
    fn quantize(&mut self, x: &Buffer, q: &(String, Quant), trace: &mut Option<Trace>) -> Result<&Codes> {
        let key = (q.1.cols, q.1.bits);
        if !self.map.contains_key(&key) {
            self.map.insert(key, self.dev.codes(self.rows, q.1.cols, q.1.bits)?);
        }
        let codes = &self.map[&key];
        self.dev.quantize(x, &q.1, codes)?;
        if let Some(f) = trace.as_mut() {
            f(&q.0, codes)?;
        }
        Ok(codes)
    }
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
    // Declared after the handles they are made from are declared above, but
    // dropped explicitly first (`Drop for Model`).
    blocks: Vec<Block>,
    graph: Option<Graph>,
}

impl Drop for Model {
    fn drop(&mut self) {
        // The graph refers to the blocks, the blocks to the tensors and weights.
        self.graph = None;
        self.blocks.clear();
    }
}

struct Loader<'a> {
    dev: &'a Device,
    st: &'a SafeTensors,
    manifest: &'a Manifest,
    prefix: String,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
}

impl Loader<'_> {
    fn float(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor> {
        let full = format!("{}{name}", self.prefix);
        let (bytes, shape) = self.st.bytes(&full, "BF16")?;
        if shape.iter().product::<usize>() != rows * cols {
            bail!("{full}: shape {shape:?}, expected {rows} x {cols}");
        }
        self.dev.tensor(DTYPE_BF16, bytes, rows, cols)
    }

    fn quant(&mut self, group: &str) -> Result<usize> {
        let g = self.manifest.groups.get(group).ok_or_else(|| anyhow!("GEMM input `{group}` is not in the manifest"))?;
        let signs = self.st.i8(&format!("{group}.signs"))?;
        if signs.len() != g.width {
            bail!("{group}.signs: {} values, expected {}", signs.len(), g.width);
        }
        let q = self.dev.quant(signs, g.alpha as f32, g.act_bits)?;
        self.quants.push((group.to_string(), q));
        Ok(self.quants.len() - 1)
    }

    /// The named linears, which read one input, stacked by rows into one weight.
    fn weight(&mut self, names: &[String], quant: usize) -> Result<usize> {
        let group = &self.quants[quant].0;
        let mut bits = 0;
        let mut cols = 0;
        let mut rows = 0;
        for n in names {
            let l = self.manifest.linears.get(n).ok_or_else(|| anyhow!("linear `{n}` is not in the manifest"))?;
            if &l.input != group {
                bail!("linear {n} reads {}, expected {group}", l.input);
            }
            if bits != 0 && (bits != l.weight_bits || cols != l.shape[1]) {
                bail!("linears {names:?} read one input but differ in width or bits; cannot stack them");
            }
            bits = l.weight_bits;
            cols = l.shape[1];
            rows += l.shape[0];
        }
        let dtype = if bits == 4 { "U8" } else { "I8" };
        let index = self.weights.len();
        let mut codes: Vec<u8> = Vec::new();
        let mut scale: Vec<f32> = Vec::with_capacity(rows);
        let mut row0 = 0;
        for n in names {
            let l = &self.manifest.linears[n];
            let (bytes, _) = self.st.bytes(&format!("{n}.codes"), dtype)?;
            let stride = if bits == 4 { cols.div_ceil(2) } else { cols };
            if bytes.len() != l.shape[0] * stride {
                bail!("{n}.codes: {} bytes for {:?} at {bits} bits", bytes.len(), l.shape);
            }
            if names.len() > 1 {
                codes.extend_from_slice(bytes);
            }
            let s = self.st.f32(&format!("{n}.scale"))?;
            if s.len() != l.shape[0] {
                bail!("{n}.scale: {} values for {} rows", s.len(), l.shape[0]);
            }
            scale.extend_from_slice(&s);
            self.linears.insert(n.clone(), LinearRef { weight: index, row0, rows: l.shape[0], quant });
            row0 += l.shape[0];
        }
        let w = if names.len() > 1 {
            self.dev.weight(bits, &codes, rows, cols, &scale)?
        } else {
            let (bytes, _) = self.st.bytes(&format!("{}.codes", names[0]), dtype)?;
            self.dev.weight(bits, bytes, rows, cols, &scale)?
        };
        self.weights.push(w);
        Ok(index)
    }
}

impl Model {
    /// Upload a d1q container to the device. Refuses a file holding a
    /// precision pair the device does not multiply natively.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>) -> Result<Model> {
        let manifest = Manifest::from_file(st)?;
        let caps = dev.caps()?;
        let level = match level {
            Some(l) if caps.flags & l.flag() == 0 => bail!("backend `{}` does not implement the {l:?} level", dev.name()),
            Some(l) => l,
            None => {
                let preferred = match caps.preferred_level {
                    3 => Level::Graph,
                    2 => Level::Blocks,
                    _ => Level::Stages,
                };
                [preferred, Level::Graph, Level::Blocks, Level::Stages]
                    .into_iter()
                    .find(|l| caps.flags & l.flag() != 0)
                    .ok_or_else(|| anyhow!("backend `{}` reports no usable level", dev.name()))?
            }
        };
        if let Err(why) = manifest.cost(&caps, dev.name()) {
            bail!("{why}; refusing to load a file the backend would have to unpack");
        }
        let embed_key = st
            .entries
            .keys()
            .find(|k| k.starts_with("float.") && k.ends_with("embed_tokens.weight"))
            .ok_or_else(|| anyhow!("no token embedding in the file"))?;
        let prefix = embed_key.trim_end_matches("embed_tokens.weight").to_string();
        let mut ld = Loader { dev, st, manifest: &manifest, prefix, weights: Vec::new(), quants: Vec::new(), linears: HashMap::new() };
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
                LayerKind::FullAttention | LayerKind::SlidingAttention => {
                    let q_in = ld.quant(&l("attn_in"))?;
                    let w_qkv = ld.weight(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q_in)?;
                    let q_out = ld.quant(&l("attn_out"))?;
                    let w_o = ld.weight(&[l("self_attn.o_proj")], q_out)?;
                    Operator::Attention {
                        q_in,
                        w_qkv,
                        gate: ld.float(&format!("{p}self_attn.gate_proj.weight"), spec.heads, d)?,
                        q_norm: ld.float(&format!("{p}self_attn.q_norm.weight"), 1, spec.head_dim)?,
                        k_norm: ld.float(&format!("{p}self_attn.k_norm.weight"), 1, spec.head_dim)?,
                        q_out,
                        w_o,
                        sliding: *kind == LayerKind::SlidingAttention,
                    }
                }
            };
            let q_ffn_in = ld.quant(&l("ffn_in"))?;
            let w13 = ld.weight(&[l("feed_forward.w1"), l("feed_forward.w3")], q_ffn_in)?;
            let q_ffn_mid = ld.quant(&l("ffn_mid"))?;
            let w2 = ld.weight(&[l("feed_forward.w2")], q_ffn_mid)?;
            layers.push(Layer {
                operator_norm: ld.float(&format!("{p}operator_norm.weight"), 1, d)?,
                post_operator_norm: ld.float(&format!("{p}post_operator_norm.weight"), 1, d)?,
                ffn_norm: ld.float(&format!("{p}ffn_norm.weight"), 1, d)?,
                post_ffn_norm: ld.float(&format!("{p}post_ffn_norm.weight"), 1, d)?,
                op,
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
            let shape = AttnShape { heads: spec.heads as u32, kv_heads: spec.kv_heads as u32, head_dim: spec.head_dim as u32, reserved: 0 };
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
                        norm_out: &l.post_operator_norm,
                        eps,
                    },
                    Operator::Attention { q_in, w_qkv, gate, q_norm, k_norm, q_out, w_o, sliding } => {
                        let (rope_theta, rope_angles) = if *sliding { spec.rope_sliding } else { spec.rope_full };
                        BlockDesc::Attention {
                            norm_in: &l.operator_norm,
                            q_in: &quants[*q_in].1,
                            w_qkv: &weights[*w_qkv],
                            gate,
                            q_norm,
                            k_norm,
                            q_out: &quants[*q_out].1,
                            w_o: &weights[*w_o],
                            norm_out: &l.post_operator_norm,
                            eps,
                            shape,
                            rope_theta,
                            rope_angles,
                            window: sliding.then_some(spec.sliding_window),
                        }
                    }
                };
                blocks.push(dev.block(&desc)?);
                blocks.push(dev.block(&BlockDesc::Ffn {
                    norm_in: &l.ffn_norm,
                    q_in: &quants[l.q_ffn_in].1,
                    w_ab: &weights[l.w13],
                    q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w2],
                    norm_out: Some(&l.post_ffn_norm),
                    eps,
                })?);
            }
            if level == Level::Graph {
                graph = Some(dev.graph(&blocks, &embed, &final_norm, eps)?);
            }
        }
        dev.sync().context("uploading the model")?;
        // the largest range the backend takes: it may redo per-call work for every range
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model {
            dev: dev.clone(),
            caps,
            spec,
            manifest,
            embed,
            final_norm,
            layers,
            weights,
            quants,
            linears,
            attention_rows,
            level,
            blocks,
            graph,
        })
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

    /// One pass. `ids` is the packed sequence, `group` each token's question
    /// (any value on the first `state_len` tokens), `slots` the rows read,
    /// `tokens` the vocabulary rows scored there. Returns logits
    /// [slots.len() * tokens.len()].
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ids: &[i32],
        state_len: usize,
        group: &[i32],
        slots: &[i32],
        tokens: &[i32],
        cancel: Option<&AtomicBool>,
        mut trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        if t == 0 || group.len() != t || state_len > t {
            bail!("forward: {} ids, {} groups, state {state_len}", t, group.len());
        }
        let (dev, s) = (&self.dev, &self.spec);
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        if let Some(graph) = &self.graph {
            return dev.graph_run(graph, ids, state_len, group, slots, tokens);
        }
        if self.level == Level::Blocks {
            let h = dev.buffer(t, s.hidden)?;
            dev.embed(&self.embed, ids, &h)?;
            for block in &self.blocks {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(Cancelled.into());
                }
                dev.block_run(block, state_len, group, &h)?;
            }
            let picked = dev.buffer(slots.len(), s.hidden)?;
            dev.gather(&h, slots, &picked)?;
            dev.rmsnorm(&picked, &self.final_norm, s.norm_eps, None, &picked)?;
            return dev.head(&picked, &self.embed, tokens);
        }
        let (d, inter) = (s.hidden, s.intermediate);
        let shape = AttnShape { heads: s.heads as u32, kv_heads: s.kv_heads as u32, head_dim: s.head_dim as u32, reserved: 0 };
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };

        let h = dev.buffer(t, d)?;
        let n = dev.buffer(t, d)?;
        let y = dev.buffer(t, d)?;
        let y2 = dev.buffer(t, d)?;
        let ab = dev.buffer(t, 2 * inter)?;
        let mid = dev.buffer(t, inter)?;
        let mut bcx: Option<Buffer> = None;
        let mut qkv: Option<Buffer> = None;
        let mut gate_buf: Option<Buffer> = None;
        let mut pool = CodesPool { dev, rows: t, map: HashMap::new() };

        dev.embed(&self.embed, ids, &h)?;
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.operator_norm, s.norm_eps, None, &n)?;
            match &layer.op {
                Operator::Conv { q_in, w_in, kernel, q_out, w_out } => {
                    if bcx.is_none() {
                        bcx = Some(dev.buffer(t, 3 * d)?);
                    }
                    let bcx = bcx.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_in], bcx)?;
                    dev.conv_gate(bcx, kernel, &y)?;
                    let c = pool.quantize(&y, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_out], &y2)?;
                }
                Operator::Attention { q_in, w_qkv, gate, q_norm, k_norm, q_out, w_o, sliding } => {
                    if qkv.is_none() {
                        qkv = Some(dev.buffer(t, (s.heads + 2 * s.kv_heads) * s.head_dim)?);
                        gate_buf = Some(dev.buffer(t, s.heads)?);
                    }
                    let (qkv, gate_buf) = (qkv.as_ref().unwrap(), gate_buf.as_ref().unwrap());
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.linear(&n, gate, gate_buf)?;
                    let (theta, angles) = if *sliding { s.rope_sliding } else { s.rope_full };
                    dev.attention_prepare(qkv, &shape, q_norm, k_norm, s.norm_eps, theta, angles, 0)?;
                    let mask = if *sliding { Mask::Window(s.sliding_window) } else { Mask::Set { state_len, group } };
                    let mut q0 = 0;
                    while q0 < t {
                        check()?;
                        let nq = self.attention_rows.min(t - q0);
                        dev.attention(qkv, Some(gate_buf), &shape, &mask, q0, nq, &y)?;
                        q0 += nq;
                    }
                    let c = pool.quantize(&y, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_o], &y2)?;
                }
            }
            dev.rmsnorm(&y2, &layer.post_operator_norm, s.norm_eps, Some(&h), &h)?;
            check()?;
            dev.rmsnorm(&h, &layer.ffn_norm, s.norm_eps, None, &n)?;
            let c = pool.quantize(&n, &self.quants[layer.q_ffn_in], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w13], &ab)?;
            dev.swiglu(&ab, &mid)?;
            let c = pool.quantize(&mid, &self.quants[layer.q_ffn_mid], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w2], &y2)?;
            dev.rmsnorm(&y2, &layer.post_ffn_norm, s.norm_eps, Some(&h), &h)?;
        }
        check()?;
        let picked = dev.buffer(slots.len(), d)?;
        dev.gather(&h, slots, &picked)?;
        dev.rmsnorm(&picked, &self.final_norm, s.norm_eps, None, &picked)?;
        dev.head(&picked, &self.embed, tokens)
    }
}
