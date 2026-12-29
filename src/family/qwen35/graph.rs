//! The trunk's layers on a device: what a d1q container holds of it, and the
//! layer graph that drives the backend over it at the level the backend takes.
//!
//! `Qwen3_5TextModel` as HF transformers runs it (`modeling_qwen3_5.py`).
//! Every layer is two pre-norm residual halves:
//!
//! ```text
//!   h += mixer(rmsnorm(h, input_layernorm))            gated delta net, or gated attention
//!   h += down(silu(gate(n)) * up(n)),  n = rmsnorm(h, post_attention_layernorm)
//! ```
//!
//! and the final norm is applied only to the rows that are read. The integer
//! GEMMs are the ten weight matrices of a layer (the container's linears);
//! everything else is float on the device: the embedding, the norms (stored
//! as 1 + w, which is what the trunk multiplies by), the gated delta net's
//! convolution, gates, recurrence and output norm, the attention products,
//! and the read-out.
//!
//! What the models on this trunk do differently is a [`Use`]: whether the
//! attention layers are causal, whether a request may run as one branched
//! sequence, and how the final hidden state is read.

use crate::backend::{
    AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, GdnShape, Graph, HeadNorm, Mask, Pointer, Quant, Rows, Tensor, Weight, BLOCK_FFN, BLOCK_GATED_ATTENTION,
    BLOCK_GDN, CAP_BLOCKS, CAP_STAGES, DTYPE_BF16, DTYPE_F16, DTYPE_F32, FEATURE_BRANCH, FEATURE_FULL_ATTENTION, FEATURE_GRAPH_POINTER, FEATURE_GRAPH_POINTER_LAYERNORM, FEATURE_GRAPH_TAPS, FEATURE_PRENORM, OP_ADD, OP_ATTENTION_AXES, OP_ATTENTION_ROPE,
    OP_GATE, OP_GDN, OP_GDN_BRANCH, OP_LAYERNORM, OP_MASK_BRANCH, OP_POINTER_HEAD, OP_SCATTER,
};
use crate::d1q::{Manifest, SafeTensors};
use crate::family::load::{CodesPool, Loader};
use crate::family::Sequence;
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention`: the gated delta net.
    DeltaNet,
    /// `full_attention`: attention with an output gate, causal or not (`Use::full_attention`).
    Attention,
}

/// The architecture a release's config records of the text trunk.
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
    /// `mrope_section`: how many of the rotary pairs go by time, by height and by width, where a picture's rows differ in
    /// them. Text has all three the same.
    pub mrope: [usize; 3],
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
        let mrope = match &rope["mrope_section"] {
            Value::Null => [11, 11, 10],
            v => match v.as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|n| n as usize).collect::<Vec<_>>()).as_deref() {
                Some([t, h, w]) => [*t, *h, *w],
                _ => bail!("config.json: mrope_section {v} is not three numbers"),
            },
        };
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
            mrope,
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
    /// Per rotary pair, the axis it goes by (`apply_interleaved_mrope`): time, height, width in turn, and time again
    /// once the height's and the width's share is used up.
    pub fn axis_of(&self) -> Vec<u32> {
        (0..self.rope_dim as usize / 2)
            .map(|i| match i % 3 {
                a @ (1 | 2) if i < 3 * self.mrope[a] => a as u32,
                _ => 0,
            })
            .collect()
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

struct Head {
    wq: Tensor,
    bq: Tensor,
    wk: Tensor,
    bk: Tensor,
    scale: f32,
    /// A layer norm (weight, bias) in front of the two linears (`ReadOut::Pointer { norm: true }`).
    norm: Option<(Tensor, Tensor)>,
}

/// torch.nn.LayerNorm's default, which the heads with a layer norm keep.
const HEAD_NORM_EPS: f32 = 1e-5;

impl Head {
    fn norm(&self) -> Option<HeadNorm<'_>> {
        self.norm.as_ref().map(|(weight, bias)| HeadNorm { weight, bias, eps: HEAD_NORM_EPS })
    }
    fn pointer(&self) -> Pointer<'_> {
        Pointer { wq: &self.wq, bq: &self.bq, wk: &self.wk, bk: &self.bk, scale: self.scale }
    }
}

/// What reads the final hidden states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadOut {
    /// A pointer head (the file's `pointer.*` tensors): option rows against a decide row, `norm` = behind a layer norm
    /// of its own (`pointer.norm.*`).
    Pointer { norm: bool },
    /// Logits of chosen vocabulary rows, the embedding being the head (`tie_word_embeddings`).
    Vocabulary,
    /// Logits of chosen rows of a separate head of this many rows (the file's `lm_head.weight`).
    Classes(usize),
}

/// How a family uses the trunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Use {
    /// The family's name for itself, said when a backend cannot run it.
    pub who: &'static str,
    /// The attention layers see every row, not only the rows before (the gated delta nets run forward as ever). Such a
    /// model takes one chain at a time.
    pub full_attention: bool,
    /// Run a request as one branched sequence when the backend can.
    pub branch: bool,
    pub read: ReadOut,
    /// The hidden state is read as well after each of these numbers of layers, ascending from 1
    /// (`Model::forward_tapped`). Usually none.
    pub taps: Vec<usize>,
}

/// What one pass reads.
#[derive(Clone, Copy, Debug)]
pub enum Ask<'a> {
    /// `ReadOut::Pointer`: how many of the rows read belong to each question, its decide row first, then its options.
    /// The logits are the options', one question after another.
    Options(&'a [u32]),
    /// The other read-outs: the logits of these rows of the head at every row read, [rows read, these].
    Head(&'a [i32]),
    /// Any read-out: no logits but the hidden states themselves at the rows read, after the final norm. Run by blocks or
    /// stages: a whole graph gives logits only.
    States,
}

/// A picture's rows in a sequence, or one time step's of a video: `height` x `width` tokens from row `at` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub at: usize,
    pub height: usize,
    pub width: usize,
}

/// Pictures in a sequence: their features, [tokens, hidden], and the rows those take the place of.
pub struct Placed<'a> {
    pub features: &'a Buffer,
    /// Ascending, and not overlapping.
    pub runs: Vec<Run>,
}

impl Placed<'_> {
    fn rows(&self) -> Vec<i32> {
        self.runs.iter().flat_map(|r| r.at..r.at + r.height * r.width).map(|i| i as i32).collect()
    }
}

/// What a backend needs beside a model's own level to run a sequence with pictures in it (`Model::pass`).
pub fn media_needs() -> Features {
    Features { level: 3, ops: OP_ADD | OP_GATE | OP_SCATTER | OP_ATTENTION_AXES, block_kinds: 0, flags: 0 }
}

/// Every row's position in time, height and width, one axis after another (`get_rope_index`). A text token is one step on
/// in all three from the token before; a picture's tokens stand at one time, each at its own row and column, and the text
/// after it goes on past the picture's longer side. Every branch goes on from the state's end.
fn positions_on_axes(t: usize, branches: Option<(usize, &[i32])>, runs: &[Run]) -> Vec<i32> {
    let mut out = vec![0i32; 3 * t];
    let (mut now, mut fork, mut i) = (0i32, 0i32, 0);
    let mut runs = runs.iter().peekable();
    while i < t {
        if let Some((state_len, group)) = branches {
            if i == state_len {
                fork = now;
            } else if i > state_len && group[i] != group[i - 1] {
                now = fork;
            }
        }
        if let Some(r) = runs.next_if(|r| r.at == i) {
            for k in 0..r.height * r.width {
                out[i + k] = now;
                out[t + i + k] = now + (k / r.width) as i32;
                out[2 * t + i + k] = now + (k % r.width) as i32;
            }
            now += r.height.max(r.width) as i32;
            i += r.height * r.width;
        } else {
            for axis in 0..3 {
                out[axis * t + i] = now;
            }
            now += 1;
            i += 1;
        }
    }
    out
}

pub struct Model {
    pub dev: Device,
    pub caps: Caps,
    pub spec: Spec,
    pub manifest: Manifest,
    /// The token embedding; under `ReadOut::Classes` the separate head's rows follow it, so that the backend's one table
    /// serves both.
    embed: Tensor,
    final_norm: Tensor,
    /// The pointer head, under `ReadOut::Pointer`.
    head: Option<Head>,
    uses: Use,
    layers: Vec<Layer>,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
    /// Query rows per attention call (stages level).
    pub attention_rows: usize,
    pub level: Level,
    /// A request runs as one branched sequence; else as one causal row per question.
    pub branched: bool,
    /// Chains that have nothing to do with each other may share a pass (`Model::chains`).
    together: bool,
    // Dropped explicitly before the handles they are made from (`Drop for Model`).
    blocks: Vec<Block>,
    /// On a model that does not branch: its attention blocks again, with the branch mask, for a pass of several chains
    /// (`None` at the other blocks). Empty where `blocks` already serve.
    apart: Vec<Option<Block>>,
    graph: Option<Graph>,
}

impl Drop for Model {
    fn drop(&mut self) {
        self.graph = None;
        self.apart.clear();
        self.blocks.clear();
    }
}

/// Where a chain begins in a pass that several share: at a multiple of this many rows. The backends walk the keys of
/// attention in blocks of 16 rows from a chain's first block, and sum a block at once: a chain that begins inside a
/// block would have its keys summed in another grouping than when it runs alone, and its float values would differ in
/// the last digit.
pub const CHAIN_ALIGN: usize = 16;

/// Request memory a row of a pass takes, in bytes for each unit of the trunk's width: what `Model::pass_rows` divides a
/// backend's limit by. Measured 58 on the CUDA backend at the blocks level (230 MiB for 4,096 rows 1,024 wide); the
/// rest is room for that backend's size classes.
pub const PASS_BYTES: usize = 96;

/// One chain of a pass that several share: its tokens, and the rows read of it (under a pointer head its decide row,
/// then its options' rows: one question).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    pub ids: Vec<i32>,
    pub read: Vec<i32>,
}

/// What a level needs of a backend beyond feature level 1. Reading rows of
/// the embedding (`glint_head`, `glint_graph_run`) is feature level 1.
fn needs(level: Level, uses: &Use) -> Features {
    let (pointer, norm) = match uses.read {
        ReadOut::Pointer { norm } => (true, norm),
        _ => (false, false),
    };
    let when = |yes: bool, bit: u64| if yes { bit } else { 0 };
    let kinds = (1 << BLOCK_GDN) | (1 << BLOCK_GATED_ATTENTION) | (1 << BLOCK_FFN);
    let blocks = FEATURE_PRENORM | when(uses.full_attention, FEATURE_FULL_ATTENTION);
    let head = when(pointer, OP_POINTER_HEAD) | when(norm, OP_LAYERNORM);
    match level {
        Level::Stages => Features { level: 2, ops: OP_ADD | OP_ATTENTION_ROPE | OP_GATE | OP_GDN | head, block_kinds: 0, flags: 0 },
        Level::Blocks => Features { level: 2, ops: head, block_kinds: kinds, flags: blocks },
        Level::Graph => Features { level: 2, ops: 0, block_kinds: kinds, flags: blocks | when(pointer, FEATURE_GRAPH_POINTER) | when(norm, FEATURE_GRAPH_POINTER_LAYERNORM) | when(!uses.taps.is_empty(), FEATURE_GRAPH_TAPS) },
    }
}

/// The rows `Model::pass` kept, appended to `out`.
fn read_all(kept: &[Buffer], out: Option<&mut Vec<f32>>) -> Result<()> {
    if let Some(out) = out {
        for b in kept {
            out.extend(b.read(0, b.rows)?);
        }
    }
    Ok(())
}

/// The embedding and a separate head as one table: head row `i` is at `vocab + i`.
fn combine_table(dev: &Device, st: &SafeTensors, vocab: usize, classes: usize, d: usize) -> Result<Tensor> {
    let dtype = st.entry("float.embed_tokens.weight")?.dtype.clone();
    if st.entry("float.lm_head.weight")?.dtype != dtype {
        bail!("embedding and head must have the same dtype");
    }
    let (embed, embed_shape) = st.bytes("float.embed_tokens.weight", &dtype)?;
    let (head, head_shape) = st.bytes("float.lm_head.weight", &dtype)?;
    if embed_shape != [vocab, d] || head_shape != [classes, d] {
        bail!("the embedding is {embed_shape:?} and the head {head_shape:?}, expected {vocab} and {classes} rows of {d}");
    }
    let code = match dtype.as_str() {
        "BF16" => DTYPE_BF16,
        "F16" => DTYPE_F16,
        "F32" => DTYPE_F32,
        other => bail!("unsupported table dtype {other}"),
    };
    dev.tensor(code, &[embed, head].concat(), vocab + classes, d)
}

impl Model {
    /// Upload a d1q container to the device. Refuses a backend that lacks an
    /// operation the graph needs, and a file holding a precision pair the
    /// device does not multiply natively.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>, uses: Use) -> Result<Model> {
        if uses.full_attention && uses.branch {
            bail!("full attention reads one chain at a time, not a branched sequence");
        }
        if !uses.taps.windows(2).all(|w| w[0] < w[1]) || uses.taps.first() == Some(&0) || uses.taps.last().is_some_and(|l| *l > spec.layer_types.len()) {
            bail!("the hidden state after layers {:?} of {}", uses.taps, spec.layer_types.len());
        }
        if !uses.taps.is_empty() && matches!(uses.read, ReadOut::Pointer { .. }) {
            bail!("the hidden state between layers is read beside vocabulary logits, not beside a pointer head");
        }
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
                match offered.iter().find(|l| have.missing(&needs(**l, &uses)).is_none()).or(offered.first()) {
                    Some(l) => *l,
                    None => bail!("backend `{}` reports no usable level", dev.name()),
                }
            }
        };
        dev.require(&needs(level, &uses), uses.who)?;
        let branched = uses.branch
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
        let embed = match uses.read {
            ReadOut::Classes(n) => combine_table(dev, st, spec.vocab, n, d)?,
            _ => ld.float("embed_tokens.weight", spec.vocab, d)?,
        };
        let final_norm = ld.float("norm.weight", 1, d)?;
        let head = if let ReadOut::Pointer { norm } = uses.read {
            // a file of the other kind would load and answer wrongly
            if st.has("float.pointer.norm.weight") != norm {
                bail!("the file has {} layer norm in front of its pointer head, and {} has {}", if norm { "no" } else { "a" }, uses.who, if norm { "one" } else { "none" });
            }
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
                norm: if norm { Some((ld.float("pointer.norm.weight", 1, d)?, ld.float("pointer.norm.bias", 1, d)?)) } else { None },
            })
        } else {
            None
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
        // chains side by side are branches of an empty state: the same operations, the same flags
        let together = !uses.full_attention
            && match level {
                Level::Stages => have.ops & (OP_MASK_BRANCH | OP_GDN_BRANCH) == (OP_MASK_BRANCH | OP_GDN_BRANCH),
                _ => have.flags & FEATURE_BRANCH != 0 && caps.flags & CAP_BLOCKS != 0,
            };
        let mut blocks = Vec::new();
        let mut apart = Vec::new();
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
                        w_gate: Some(&weights[*w_gate]),
                        q_norm,
                        k_norm,
                        q_out: &quants[*q_out].1,
                        w_o: &weights[*w_o],
                        eps,
                        shape: spec.attn_shape(),
                        rope_theta: spec.rope_theta,
                        rope_dim: spec.rope_dim,
                        branch: branched,
                        full: uses.full_attention,
                    },
                };
                apart.push(match &l.mixer {
                    Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } if together && !branched => Some(dev.block(&BlockDesc::GatedAttention {
                        norm_in: &l.mixer_norm,
                        q_in: &quants[*q_in].1,
                        w_qkv: &weights[*w_qkv],
                        w_gate: Some(&weights[*w_gate]),
                        q_norm,
                        k_norm,
                        q_out: &quants[*q_out].1,
                        w_o: &weights[*w_o],
                        eps,
                        shape: spec.attn_shape(),
                        rope_theta: spec.rope_theta,
                        rope_dim: spec.rope_dim,
                        branch: true,
                        full: false,
                    })?),
                    _ => None,
                });
                apart.push(None);
                blocks.push(dev.block(&desc)?);
                blocks.push(dev.block(&BlockDesc::Ffn {
                    norm_in: &l.ffn_norm,
                    q_in: &quants[l.q_ffn_in].1,
                    w_ab: &weights[l.w_gate_up],
                    q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w_down],
                    norm_out: None,
                    eps,
                })?);
            }
            if level == Level::Graph {
                graph = Some(match &head {
                    Some(h) => dev.graph_pointer(&blocks, &embed, &final_norm, eps, h.norm(), &h.pointer())?,
                    None => dev.graph(&blocks, &embed, &final_norm, eps)?,
                });
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, embed, final_norm, head, uses, layers, weights, quants, linears, attention_rows, level, branched, together, blocks, apart, graph })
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

    /// The rows of one request's sequence, branch by branch: `branches[k]` lists the rows read of branch k (a question,
    /// or one level of a score), whose last token is among them. One branched pass, or on a model loaded without branches
    /// one causal row per branch, as the releases run it: the state, then that branch. `head` = the head's rows to score,
    /// `None` = the pointer head, each branch's decide row first. `media` = the state's pictures. Returns every branch's
    /// logits.
    pub fn branches(&self, seq: &Sequence, branches: &[Vec<usize>], head: Option<&[i32]>, media: Option<&Placed>, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let per = |b: &Vec<usize>| head.map_or(b.len() - 1, |h| h.len() * b.len());
        if branches.is_empty() || branches.iter().any(Vec::is_empty) {
            bail!("branches: nothing to read");
        }
        if self.branched {
            let rows: Vec<i32> = branches.iter().flatten().map(|r| *r as i32).collect();
            let counts: Vec<u32> = branches.iter().map(|b| b.len() as u32).collect();
            let all = self.pass(&ids, Some((seq.state_len, &seq.group)), &rows, head.map_or(Ask::Options(&counts), Ask::Head), media, None, cancel, trace)?;
            let mut rest = all.as_slice();
            return Ok(branches
                .iter()
                .map(|b| {
                    let (own, after) = rest.split_at(per(b));
                    rest = after;
                    own.to_vec()
                })
                .collect());
        }
        if media.is_some_and(|m| m.runs.iter().any(|r| r.at >= seq.state_len)) {
            bail!("branches: a picture outside the state");
        }
        let mut out = Vec::with_capacity(branches.len());
        let mut from = seq.state_len;
        for b in branches {
            let end = *b.iter().max().expect("not empty") + 1;
            if end > ids.len() || b.iter().any(|r| *r < from) {
                bail!("branches: rows {b:?} of a branch that begins at {from}, of {} tokens", ids.len());
            }
            let row: Vec<i32> = ids[..seq.state_len].iter().chain(&ids[from..end]).copied().collect();
            let rows: Vec<i32> = b.iter().map(|r| (r - from + seq.state_len) as i32).collect();
            let counts = [b.len() as u32];
            out.push(self.pass(&row, None, &rows, head.map_or(Ask::Options(&counts), Ask::Head), media, None, cancel, trace.as_mut().map(|t| &mut **t as Trace))?);
            from = end;
        }
        Ok(out)
    }

    /// Most rows of a pass that several chains share, from the request memory the backend says a pass should fit
    /// (`Caps::request_mb`); `usize::MAX` where it names none.
    pub fn pass_rows(&self) -> usize {
        match self.caps.request_mb as usize {
            0 => usize::MAX,
            mb => ((mb << 20) / (PASS_BYTES * self.spec.hidden)).max(1),
        }
    }

    /// How `chains` cuts these chains into passes: the number of consecutive chains in each. A pass has at most `rows`
    /// rows and at most `pass_rows`; a chain with more is a pass of its own.
    pub fn passes(&self, chains: &[Chain], rows: usize) -> Vec<usize> {
        let rows = rows.min(self.pass_rows());
        let mut out = Vec::new();
        let mut at = 0;
        while at < chains.len() {
            let mut n = 1;
            let mut t = chains[at].ids.len();
            while self.together && at + n < chains.len() && t.next_multiple_of(CHAIN_ALIGN) + chains[at + n].ids.len() <= rows {
                t = t.next_multiple_of(CHAIN_ALIGN) + chains[at + n].ids.len();
                n += 1;
            }
            out.push(n);
            at += n;
        }
        out
    }

    /// Whether chains that have nothing to do with each other can share a pass on this backend.
    pub fn runs_together(&self) -> bool {
        self.together
    }

    /// One chain a branch of a request's sequence, as a model without branches runs it: the state, then that branch
    /// (`Model::branches` has what `branches` lists).
    pub fn unbranched(seq: &Sequence, branches: &[Vec<usize>]) -> Result<Vec<Chain>> {
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let mut out = Vec::with_capacity(branches.len());
        let mut from = seq.state_len;
        for b in branches {
            let Some(end) = b.iter().max().map(|m| m + 1) else { bail!("branches: nothing to read") };
            if end > ids.len() || b.iter().any(|r| *r < from) {
                bail!("branches: rows {b:?} of a branch that begins at {from}, of {} tokens", ids.len());
            }
            out.push(Chain { ids: ids[..seq.state_len].iter().chain(&ids[from..end]).copied().collect(), read: b.iter().map(|r| (r - from + seq.state_len) as i32).collect() });
            from = end;
        }
        Ok(out)
    }

    /// Chains that have nothing to do with each other (other requests' among them), in as few passes as hold them at
    /// `rows` rows a pass (and at most `pass_rows`): in a pass every chain is a branch of an empty state, so no row of one sees a row of another.
    /// Each chain begins at a multiple of `CHAIN_ALIGN` rows: the chain before it goes on for up to 15 rows that
    /// nothing reads, which no row before them can see (the model is causal). `head` as for `branches`; under the
    /// pointer head a chain is one question. Returns each chain's logits: what it gives run alone. Integer sums are
    /// the same; the float stages are too where a backend's sums for a row do not depend on the rows around it (the
    /// CPU, SYCL and CUDA backends: bit for bit).
    pub fn chains(&self, chains: &[Chain], head: Option<&[i32]>, rows: usize, cancel: Option<&AtomicBool>) -> Result<Vec<Vec<f32>>> {
        if chains.iter().any(|c| c.ids.is_empty() || c.read.is_empty()) {
            bail!("chains: a chain with nothing in it or nothing to read");
        }
        let mut out = Vec::with_capacity(chains.len());
        let mut at = 0;
        for n in self.passes(chains, rows) {
            let pass = &chains[at..at + n];
            at += n;
            let t = pass.iter().fold(0, |t: usize, c| t.next_multiple_of(CHAIN_ALIGN) + c.ids.len());
            let counts: Vec<u32> = pass.iter().map(|c| c.read.len() as u32).collect();
            let ask = head.map_or(Ask::Options(&counts), Ask::Head);
            if let [alone] = pass {
                out.push(self.pass(&alone.ids, None, &alone.read, ask, None, None, cancel, None)?);
                continue;
            }
            let (mut ids, mut group, mut read) = (Vec::with_capacity(t), Vec::with_capacity(t), Vec::new());
            for (k, c) in pass.iter().enumerate() {
                // the chain before goes on to the next multiple, with its own last token
                let last = ids.last().copied().unwrap_or(0);
                ids.resize(ids.len().next_multiple_of(CHAIN_ALIGN), last);
                group.resize(ids.len(), k as i32);
                read.extend(c.read.iter().map(|r| r + ids.len() as i32));
                ids.extend(&c.ids);
                group.resize(ids.len(), k as i32 + 1);
            }
            let all = self.pass(&ids, Some((0, &group)), &read, ask, None, None, cancel, None)?;
            let mut rest = all.as_slice();
            for c in pass {
                let (own, after) = rest.split_at(head.map_or(c.read.len() - 1, |h| h.len() * c.read.len()));
                rest = after;
                out.push(own.to_vec());
            }
        }
        Ok(out)
    }

    /// One pass over `ids`: one chain (`branches` = `None`), or a state of
    /// `state_len` tokens followed by branches (`group` = each token's
    /// branch). Returns the logits `ask` describes at the rows `read`.
    pub fn forward(
        &self,
        ids: &[i32],
        branches: Option<(usize, &[i32])>,
        read: &[i32],
        ask: Ask,
        cancel: Option<&AtomicBool>,
        trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        self.pass(ids, branches, read, ask, None, None, cancel, trace)
    }

    /// As `forward` on one chain, with pictures in it.
    pub fn forward_with(&self, ids: &[i32], read: &[i32], ask: Ask, media: Option<&Placed>, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Vec<f32>> {
        self.pass(ids, None, read, ask, media, None, cancel, trace)
    }

    /// One chain, read at its last row: the logits of the head's rows `head`, and that row's hidden state as it is
    /// after each of `Use::taps` layers (before any norm), one depth after another.
    pub fn forward_tapped(&self, ids: &[i32], head: &[i32], media: Option<&Placed>, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut tapped = Vec::with_capacity(self.uses.taps.len() * self.spec.hidden);
        let logits = self.pass(ids, None, &[ids.len() as i32 - 1], Ask::Head(head), media, Some(&mut tapped), cancel, trace)?;
        Ok((logits, tapped))
    }

    /// The pass itself. With pictures in the sequence the attention layers are driven by stages whatever the level: their
    /// rotary positions differ by axis, which neither the attention block nor the whole graph takes. The other blocks see
    /// no positions and run as they are.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        ids: &[i32],
        branches: Option<(usize, &[i32])>,
        read: &[i32],
        ask: Ask,
        media: Option<&Placed>,
        tapped: Option<&mut Vec<f32>>,
        cancel: Option<&AtomicBool>,
        mut trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        let (dev, s, t) = (&self.dev, &self.spec, ids.len());
        if t == 0 || read.iter().any(|r| *r < 0 || *r as usize >= t) {
            bail!("forward: {t} ids, rows read {read:?}");
        }
        if let Some(id) = ids.iter().find(|i| **i < 0 || **i as usize >= s.vocab) {
            bail!("forward: token {id} is not in a vocabulary of {}", s.vocab);
        }
        // the rows of `embed` to score: a separate head's follow the vocabulary's
        let head_rows: Vec<i32> = match (self.uses.read, ask) {
            (ReadOut::Pointer { .. }, Ask::Options(_)) => Vec::new(),
            (ReadOut::Vocabulary | ReadOut::Classes(_), Ask::Head(rows)) => {
                let (first, n) = if let ReadOut::Classes(n) = self.uses.read { (s.vocab, n) } else { (0, s.vocab) };
                if let Some(bad) = rows.iter().find(|r| **r < 0 || **r as usize >= n) {
                    bail!("forward: row {bad} of a head of {n} rows");
                }
                rows.iter().map(|r| r + first as i32).collect()
            }
            (_, Ask::States) => Vec::new(),
            (read, _) => bail!("forward: this model is read by {read:?}"),
        };
        // one chain as the backend's blocks and graphs take it: all state, one group
        let whole = vec![1i32; if branches.is_none() { t } else { 0 }];
        let rows = match branches {
            Some(_) if self.uses.full_attention => bail!("forward: full attention reads one chain, not a branched sequence"),
            Some((state_len, group)) => {
                if group.len() != t || state_len > t {
                    bail!("forward: {t} ids, {} groups, state {state_len}", group.len());
                }
                Rows::Branched { state_len, group }
            }
            None if self.uses.full_attention => Rows::Branched { state_len: t, group: &whole },
            None => Rows::Chain,
        };
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        if let Some(m) = media {
            let ascending = m.runs.iter().try_fold(0, |end, r| (r.at >= end).then_some(r.at + r.height * r.width));
            if ascending.is_none_or(|end| end > t) || m.features.rows != m.runs.iter().map(|r| r.height * r.width).sum::<usize>() {
                bail!("forward: {} picture features for {:?} in {t} rows", m.features.rows, m.runs);
            }
            if self.caps.flags & CAP_STAGES == 0 {
                bail!("backend `{}` has no stage level, which pictures are run at", dev.name());
            }
        }
        // several chains on a model loaded to run one: the blocks made for that, never the graph
        let apart = branches.is_some() && !self.branched;
        if apart && (!self.together || media.is_some()) {
            bail!("forward: this model on this backend runs one chain at a time");
        }
        if let (Some(graph), None, false, false) = (&self.graph, media, matches!(ask, Ask::States), apart) {
            return match ask {
                Ask::Options(counts) => dev.graph_run_pointer(graph, ids, rows, read, counts),
                Ask::Head(_) if tapped.is_some() => {
                    let after: Vec<u32> = self.uses.taps.iter().map(|l| 2 * *l as u32).collect(); // two blocks a layer
                    let (logits, hidden) = dev.graph_run_taps(graph, ids, read, &head_rows, &after, read)?;
                    tapped.into_iter().for_each(|t| t.extend(&hidden));
                    Ok(logits)
                }
                Ask::Head(_) => {
                    let (state_len, group) = branches.unwrap_or((t, &whole));
                    dev.graph_run(graph, ids, state_len, group, read, &head_rows)
                }
                Ask::States => unreachable!("not asked of a graph"),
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
        if let Some(m) = media {
            dev.scatter(m.features, &m.rows(), &h)?;
        }
        // the rows read, kept on the device until the pass is over
        let mut kept: Vec<Buffer> = Vec::new();
        let taps: &[usize] = if tapped.is_some() { &self.uses.taps } else { &[] };
        let mut tap = |layers_run: usize, h: &Buffer| -> Result<()> {
            if taps.contains(&layers_run) {
                let rows = dev.buffer(read.len(), d)?;
                dev.gather(h, read, &rows)?;
                kept.push(rows);
            }
            Ok(())
        };
        let finish = |h: &Buffer| -> Result<Vec<f32>> {
            let picked = dev.buffer(read.len(), d)?;
            dev.gather(h, read, &picked)?;
            dev.rmsnorm(&picked, &self.final_norm, eps, None, &picked)?;
            match (ask, &self.head) {
                (Ask::States, _) => picked.read(0, picked.rows),
                (Ask::Options(counts), Some(head)) => {
                    if let Some(n) = head.norm() {
                        dev.layernorm(&picked, n.weight, n.bias, n.eps, &picked)?;
                    }
                    dev.pointer_head(&picked, &head.pointer(), counts)
                }
                _ => dev.head(&picked, &self.embed, &head_rows),
            }
        };
        if (self.level == Level::Blocks || (apart && self.level == Level::Graph)) && media.is_none() {
            for (i, block) in self.blocks.iter().enumerate() {
                check()?;
                let block = if apart { self.apart[i].as_ref().unwrap_or(block) } else { block };
                dev.block_run_rows(block, rows, &h)?;
                if i % 2 == 1 {
                    tap(i / 2 + 1, &h)?;
                }
            }
            let logits = finish(&h)?;
            read_all(&kept, tapped)?;
            return Ok(logits);
        }

        // with pictures: the blocks that have no positions, where the backend has blocks
        let blocks = if self.level != Level::Stages && self.caps.flags & CAP_BLOCKS != 0 { &self.blocks[..] } else { &[] };
        let block_rows = rows;
        // only attention tells a full chain from a causal one
        let rows = if self.uses.full_attention { Rows::Chain } else { rows };
        let shape = s.attn_shape();
        let (n, y) = (dev.buffer(t, d)?, dev.buffer(t, d)?);
        let mut ffn: Option<[Buffer; 2]> = None;
        // gated delta net: convolved projection, output gate input, decay and write gates, output
        let mut gdn: Option<[Buffer; 4]> = None;
        // attention: projections, output gate, output
        let mut attn: Option<[Buffer; 3]> = None;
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
        let mask = match rows {
            _ if self.uses.full_attention => Mask::Set { state_len: 0, group: &whole },
            Rows::Chain => Mask::Window(u32::MAX),
            Rows::Branched { state_len, group } => Mask::Branch { state_len, group },
        };
        let on_axes = media.map(|m| (s.axis_of(), positions_on_axes(t, branches, &m.runs)));
        let mut pool = CodesPool::new(dev, t);
        for (i, layer) in self.layers.iter().enumerate() {
            check()?;
            match &layer.mixer {
                Mixer::DeltaNet { .. } if !blocks.is_empty() => dev.block_run_rows(&blocks[2 * i], block_rows, &h)?,
                Mixer::DeltaNet { q_in, w_qkv, w_z, ab, kernel, a_log, dt_bias, norm, q_out, w_out } => {
                    dev.rmsnorm(&h, &layer.mixer_norm, eps, None, &n)?;
                    if gdn.is_none() {
                        gdn = Some([dev.buffer(t, s.gdn_qkv())?, dev.buffer(t, s.gdn_out())?, dev.buffer(t, 2 * s.gdn.value_heads as usize)?, dev.buffer(t, s.gdn_out())?]);
                    }
                    let [qkv, z, gates, out] = gdn.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.gemm(c, &self.weights[*w_z], z)?;
                    dev.linear(&n, ab, gates)?;
                    dev.gdn(qkv, z, gates, &s.gdn, kernel, a_log, dt_bias, norm, eps, rows, out)?;
                    let c = pool.quantize(out, &self.quants[*q_out], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_out], &y)?;
                    dev.add(&h, &y, &h)?;
                }
                Mixer::Attention { q_in, w_qkv, w_gate, q_norm, k_norm, q_out, w_o } => {
                    dev.rmsnorm(&h, &layer.mixer_norm, eps, None, &n)?;
                    if attn.is_none() {
                        let wide = s.heads * s.head_dim;
                        attn = Some([dev.buffer(t, (s.heads + 2 * s.kv_heads) * s.head_dim)?, dev.buffer(t, wide)?, dev.buffer(t, wide)?]);
                    }
                    let [qkv, gate, out] = attn.as_ref().unwrap();
                    let c = pool.quantize(&n, &self.quants[*q_in], &mut trace)?;
                    dev.gemm(c, &self.weights[*w_qkv], qkv)?;
                    dev.gemm(c, &self.weights[*w_gate], gate)?;
                    match &on_axes {
                        Some((axis_of, at)) => dev.attention_prepare_axes(qkv, &shape, Some((q_norm, k_norm)), eps, s.rope_theta, s.rope_dim, axis_of, at)?,
                        None => dev.attention_prepare_rope(qkv, &shape, q_norm, k_norm, eps, s.rope_theta, s.rope_dim, positions.as_deref())?,
                    }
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
                    dev.add(&h, &y, &h)?;
                }
            }
            check()?;
            if let Some(block) = blocks.get(2 * i + 1) {
                dev.block_run_rows(block, block_rows, &h)?;
                tap(i + 1, &h)?;
                continue;
            }
            if ffn.is_none() {
                ffn = Some([dev.buffer(t, 2 * s.intermediate)?, dev.buffer(t, s.intermediate)?]);
            }
            let [ffn_ab, ffn_mid] = ffn.as_ref().unwrap();
            dev.rmsnorm(&h, &layer.ffn_norm, eps, None, &n)?;
            let c = pool.quantize(&n, &self.quants[layer.q_ffn_in], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_gate_up], ffn_ab)?;
            dev.swiglu(ffn_ab, ffn_mid)?;
            let c = pool.quantize(ffn_mid, &self.quants[layer.q_ffn_mid], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_down], &y)?;
            dev.add(&h, &y, &h)?;
            tap(i + 1, &h)?;
        }
        check()?;
        let logits = finish(&h)?;
        read_all(&kept, tapped)?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_s_rows_have_a_place_in_height_and_width() {
        // two tokens, a 2 x 3 picture, two tokens; as transformers' `get_rope_index`
        let runs = [Run { at: 2, height: 2, width: 3 }];
        let p = positions_on_axes(10, None, &runs);
        assert_eq!(p[..10], [0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(p[10..20], [0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(p[20..], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        // two branches, each going on from the state's end
        let group = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2];
        let p = positions_on_axes(12, Some((8, &group)), &runs);
        assert_eq!(p[8..12], [5, 6, 5, 6]);
        assert_eq!(positions_on_axes(3, None, &[]), [0, 1, 2, 0, 1, 2, 0, 1, 2]);
    }
}
