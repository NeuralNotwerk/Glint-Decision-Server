//! laya on a device: what its d1q container holds, and the layer graph that
//! drives the backend over it at the level the backend takes.
//!
//! The trunk is `ModernBertModel` as HF transformers runs it
//! (`modeling_modernbert.py`), the head `torch.nn.TransformerEncoderLayer`
//! with `norm_first` and ReLU. Both are pre-norm residual halves:
//!
//! ```text
//!   h  = layernorm(embed(ids))
//!   h += Wo(attention(Wqkv(layernorm(h))))      the first layer takes h as it is; rotary, no norms on Q and K;
//!                                               whole sequence, or 64 rows each way
//!   h += Wo(gelu(act(n)) * gate(n)),  n = layernorm(h)
//!   h  = layernorm(h) + type vector
//!   h += out_proj(attention(in_proj(layernorm(h))))      no rotary, whole sequence, biases
//!   h += linear2(relu(linear1(layernorm(h))))            biases
//!   logit = w2 . gelu(w1 layernorm(h[marker]) + b1) + b2
//! ```
//!
//! The integer GEMMs are the four matrices of every trunk and head layer
//! (`Wi` as its two halves). The rest is float on the device.

use crate::backend::{
    Activation, AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, Graph, Mask, Quant, Rows, Scorer, Tensor, Weight, BLOCK_ENCODER_ATTENTION,
    BLOCK_ENCODER_FFN, FEATURE_BRANCH, FEATURE_GRAPH_SCORER, OP_ACTIVATE, OP_ADD, OP_GELU, OP_LAYERNORM, OP_LINEAR_BIAS, OP_MASK_NEAR, OP_ROPE_NO_NORM,
};
use crate::d1q::{Manifest, SafeTensors};
use crate::family::load::{CodesPool, Loader};
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// The architecture: `encoder/config.json` and the release's own settings.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Per trunk layer: rotary theta, and rows seen each way (`u32::MAX`: all).
    pub layers: Vec<(f64, u32)>,
    pub head_layers: usize,
    pub hidden: usize,
    /// The feed-forward width in the container: the model's, up to a multiple of 128.
    pub intermediate: usize,
    pub heads: usize,
    pub norm_eps: f32,
    pub vocab: usize,
}

impl Spec {
    pub fn from_config(cfg: &Value, own: &Value) -> Result<Spec> {
        let num = |k: &str| -> Result<usize> { cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("encoder config: `{k}` missing")) };
        if cfg["model_type"] != "modernbert" {
            bail!("encoder config: model_type {} is not ModernBERT", cfg["model_type"]);
        }
        // what the graph below assumes, checked so that another checkpoint is refused and not misread
        for k in ["attention_bias", "mlp_bias", "norm_bias"] {
            if cfg[k].as_bool() == Some(true) {
                bail!("encoder config: `{k}` is not supported");
            }
        }
        if cfg["hidden_activation"].as_str().unwrap_or("gelu") != "gelu" {
            bail!("encoder config: hidden_activation {} is not supported", cfg["hidden_activation"]);
        }
        let window = (num("local_attention")? / 2) as u32;
        let rope = |kind: &str| -> Result<f64> {
            let r = &cfg["rope_parameters"][kind];
            if r["rope_type"].as_str().unwrap_or("default") != "default" {
                bail!("encoder config: rope_type {} is not supported", r["rope_type"]);
            }
            r["rope_theta"].as_f64().ok_or_else(|| anyhow!("encoder config: rope_parameters.{kind}.rope_theta missing"))
        };
        let layers = cfg["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("encoder config: `layer_types` missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some(k @ "full_attention") => Ok((rope(k)?, u32::MAX)),
                Some(k @ "sliding_attention") => Ok((rope(k)?, window)),
                other => Err(anyhow!("encoder config: layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        if layers.len() != num("num_hidden_layers")? {
            bail!("encoder config: {} layer types for {} layers", layers.len(), num("num_hidden_layers")?);
        }
        let (hidden, heads) = (num("hidden_size")?, num("num_attention_heads")?);
        // the decision head has one head per 64 of the width, whatever the trunk has
        if heads == 0 || hidden != heads * 64 {
            bail!("encoder config: {heads} heads over a width of {hidden}; only heads of 64 are supported");
        }
        let head_layers = own["head_layers"].as_u64().ok_or_else(|| anyhow!("the model's settings have no `head_layers`"))? as usize;
        Ok(Spec {
            layers,
            head_layers,
            hidden,
            intermediate: num("intermediate_size")?.next_multiple_of(128),
            heads,
            norm_eps: cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            vocab: num("vocab_size")?,
        })
    }

    fn attn_shape(&self) -> AttnShape {
        AttnShape { heads: self.heads as u32, kv_heads: self.heads as u32, head_dim: 64, reserved: 0 }
    }
}

struct Norm {
    weight: Tensor,
    bias: Option<Tensor>,
}

/// One layer of the trunk or of the head. Quantizers and weights are indices into the model's.
struct Layer {
    attn_norm: Option<Norm>,
    q_in: usize,
    w_qkv: usize,
    b_qkv: Option<Tensor>,
    q_out: usize,
    w_o: usize,
    b_o: Option<Tensor>,
    rope: Option<f64>,
    window: u32,
    ffn_norm: Norm,
    q_ffn_in: usize,
    w_in: usize,
    b_in: Option<Tensor>,
    q_ffn_mid: usize,
    w_out: usize,
    b_out: Option<Tensor>,
    activation: Activation,
}

/// Everything around the layers.
struct Ends {
    embed: Tensor,
    embed_norm: Tensor,
    final_norm: Tensor,
    types: Tensor,
    score_norm: Tensor,
    score_bias: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: f32,
    /// The bias of a LayerNorm that has none, for the stages.
    zero: Tensor,
}

pub struct Model {
    pub dev: Device,
    pub caps: Caps,
    pub spec: Spec,
    pub manifest: Manifest,
    ends: Ends,
    layers: Vec<Layer>,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
    /// Query rows per attention call (stages level).
    pub attention_rows: usize,
    pub level: Level,
    /// Several questions run in one pass; else one pass per question.
    pub packed: bool,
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

/// What a level needs of a backend beyond feature level 1.
fn needs(level: Level) -> Features {
    let ends = OP_ADD | OP_LAYERNORM | OP_LINEAR_BIAS | OP_GELU;
    let blocks = (1 << BLOCK_ENCODER_ATTENTION) | (1 << BLOCK_ENCODER_FFN);
    match level {
        Level::Stages => Features { level: 4, ops: ends | OP_ACTIVATE | OP_MASK_NEAR | OP_ROPE_NO_NORM, block_kinds: 0, flags: 0 },
        Level::Blocks => Features { level: 4, ops: ends, block_kinds: blocks, flags: 0 },
        Level::Graph => Features { level: 4, ops: 0, block_kinds: blocks, flags: FEATURE_GRAPH_SCORER },
    }
}

impl Model {
    /// Upload a d1q container to the device. Refuses a backend that lacks an
    /// operation the graph needs, and a file holding a precision pair the
    /// device does not multiply natively. `pack` = run several questions in
    /// one pass when the backend can.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>, pack: bool) -> Result<Model> {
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
        dev.require(&needs(level), "the laya family (ModernBERT encoder with a scorer head)")?;
        let packed = pack && have.flags & FEATURE_BRANCH != 0;
        if let Err(why) = manifest.cost(&caps, dev.name()) {
            bail!("{why}; refusing to load a file the backend would have to unpack");
        }
        let mut ld = Loader::new(dev, st, &manifest, "float.".to_string());
        let d = spec.hidden;
        let b2 = st.f32("float.scorer.3.bias")?;
        if b2.len() != 1 {
            bail!("float.scorer.3.bias: {} values, expected one", b2.len());
        }
        let ends = Ends {
            embed: ld.float("embed.weight", spec.vocab, d)?,
            embed_norm: ld.float("embed_norm.weight", 1, d)?,
            final_norm: ld.float("final_norm.weight", 1, d)?,
            types: ld.float("type_emb.weight", 3, d)?,
            score_norm: ld.float("scorer.0.weight", 1, d)?,
            score_bias: ld.float("scorer.0.bias", 1, d)?,
            w1: ld.float("scorer.1.weight", d, d)?,
            b1: ld.float("scorer.1.bias", 1, d)?,
            w2: ld.float("scorer.3.weight", 1, d)?,
            b2: b2[0],
            zero: dev.tensor_f32(&vec![0.0; d], 1, d)?,
        };
        let mut layers = Vec::new();
        for (i, (theta, window)) in spec.layers.iter().enumerate() {
            let l = |s: &str| format!("L{i}.{s}");
            let norm = |ld: &Loader, s: &str| -> Result<Norm> { Ok(Norm { weight: ld.float(&format!("layers.{i}.{s}.weight"), 1, d)?, bias: None }) };
            let (q_in, q_out) = (ld.quant(&l("attn_in"))?, ld.quant(&l("attn_out"))?);
            let (q_ffn_in, q_ffn_mid) = (ld.quant(&l("ffn_in"))?, ld.quant(&l("ffn_mid"))?);
            layers.push(Layer {
                // the first layer's attention reads the normalised embedding as it is
                attn_norm: if i == 0 { None } else { Some(norm(&ld, "attn_norm")?) },
                q_in,
                w_qkv: ld.weight(&[l("attn.Wqkv")], q_in)?,
                b_qkv: None,
                q_out,
                w_o: ld.weight(&[l("attn.Wo")], q_out)?,
                b_o: None,
                rope: Some(*theta),
                window: *window,
                ffn_norm: norm(&ld, "mlp_norm")?,
                q_ffn_in,
                w_in: ld.weight(&[l("mlp.act"), l("mlp.gate")], q_ffn_in)?,
                b_in: None,
                q_ffn_mid,
                w_out: ld.weight(&[l("mlp.Wo")], q_ffn_mid)?,
                b_out: None,
                activation: Activation::Geglu,
            });
        }
        for i in 0..spec.head_layers {
            let l = |s: &str| format!("H{i}.{s}");
            let f = |ld: &Loader, s: &str, n: usize| ld.float(&format!("head.{i}.{s}"), 1, n);
            let norm = |ld: &Loader, s: &str| -> Result<Norm> { Ok(Norm { weight: f(ld, &format!("{s}.weight"), d)?, bias: Some(f(ld, &format!("{s}.bias"), d)?) }) };
            let (q_in, q_out) = (ld.quant(&l("attn_in"))?, ld.quant(&l("attn_out"))?);
            let (q_ffn_in, q_ffn_mid) = (ld.quant(&l("ffn_in"))?, ld.quant(&l("ffn_mid"))?);
            layers.push(Layer {
                attn_norm: Some(norm(&ld, "norm1")?),
                q_in,
                w_qkv: ld.weight(&[l("in_proj")], q_in)?,
                b_qkv: Some(f(&ld, "in_proj.bias", 3 * d)?),
                q_out,
                w_o: ld.weight(&[l("out_proj")], q_out)?,
                b_o: Some(f(&ld, "out_proj.bias", d)?),
                rope: None,
                window: u32::MAX,
                ffn_norm: norm(&ld, "norm2")?,
                q_ffn_in,
                w_in: ld.weight(&[l("linear1")], q_ffn_in)?,
                b_in: Some(f(&ld, "linear1.bias", 4 * d)?),
                q_ffn_mid,
                w_out: ld.weight(&[l("linear2")], q_ffn_mid)?,
                b_out: Some(f(&ld, "linear2.bias", d)?),
                activation: Activation::Relu,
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
                let norm = l.attn_norm.as_ref();
                blocks.push(dev.block(&BlockDesc::EncoderAttention {
                    norm: norm.map(|n| &n.weight),
                    norm_bias: norm.and_then(|n| n.bias.as_ref()),
                    q_in: &quants[l.q_in].1,
                    w_qkv: &weights[l.w_qkv],
                    b_qkv: l.b_qkv.as_ref(),
                    q_out: &quants[l.q_out].1,
                    w_o: &weights[l.w_o],
                    b_o: l.b_o.as_ref(),
                    eps,
                    shape: spec.attn_shape(),
                    rope: l.rope.map(|theta| (theta, 64)),
                    window: l.window,
                })?);
                blocks.push(dev.block(&BlockDesc::EncoderFfn {
                    norm: Some(&l.ffn_norm.weight),
                    norm_bias: l.ffn_norm.bias.as_ref(),
                    q_in: &quants[l.q_ffn_in].1,
                    w_in: &weights[l.w_in],
                    b_in: l.b_in.as_ref(),
                    q_mid: &quants[l.q_ffn_mid].1,
                    w_out: &weights[l.w_out],
                    b_out: l.b_out.as_ref(),
                    eps,
                    activation: l.activation,
                })?);
            }
            if level == Level::Graph {
                graph = Some(dev.graph_scorer(
                    &blocks,
                    &Scorer {
                        embed: &ends.embed,
                        embed_norm: &ends.embed_norm,
                        trunk_blocks: 2 * spec.layers.len(),
                        final_norm: &ends.final_norm,
                        types: &ends.types,
                        score_norm: &ends.score_norm,
                        score_bias: &ends.score_bias,
                        w1: &ends.w1,
                        b1: &ends.b1,
                        w2: &ends.w2,
                        b2: ends.b2,
                        eps,
                    },
                )?);
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, ends, layers, weights, quants, linears, attention_rows, level, packed, blocks, graph })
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

    /// One pass: a question's sequence (`group` = `None`), or several, one
    /// after another, told apart by `group`. `types` is each row's question
    /// type, `read` the options' rows. Returns one logit per row read.
    pub fn forward(
        &self,
        ids: &[i32],
        types: &[i32],
        group: Option<&[i32]>,
        read: &[i32],
        cancel: Option<&AtomicBool>,
        mut trace: Option<Trace>,
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        if t == 0 || types.len() != t || group.is_some_and(|g| g.len() != t) || read.is_empty() || read.iter().any(|r| *r < 0 || *r as usize >= t) {
            bail!("forward: {t} ids, {} types, {:?} groups, rows read {read:?}", types.len(), group.map(<[i32]>::len));
        }
        let (dev, s, e) = (&self.dev, &self.spec, &self.ends);
        let rows = group.map_or(Rows::Chain, |group| Rows::Branched { state_len: 0, group });
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        if let Some(graph) = &self.graph {
            return dev.graph_run_scorer(graph, ids, types, rows, read);
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let (d, eps) = (s.hidden, s.norm_eps);
        let h = dev.buffer(t, d)?;
        dev.embed(&e.embed, ids, &h)?;
        dev.layernorm(&h, &e.embed_norm, &e.zero, eps, &h)?;
        // between the trunk and the head
        let turn = |h: &Buffer| -> Result<()> {
            dev.layernorm(h, &e.final_norm, &e.zero, eps, h)?;
            let kinds = dev.buffer(t, d)?;
            dev.embed(&e.types, types, &kinds)?;
            dev.add(h, &kinds, h)
        };
        let finish = |h: &Buffer| -> Result<Vec<f32>> {
            let (x, y) = (dev.buffer(read.len(), d)?, dev.buffer(read.len(), d)?);
            dev.gather(h, read, &x)?;
            dev.layernorm(&x, &e.score_norm, &e.score_bias, eps, &x)?;
            dev.linear_bias(&x, &e.w1, &e.b1, &y)?;
            dev.gelu(&y, &y)?;
            // the scorer's last row as a table of one entry; its bias, the same for every option, in float32
            Ok(dev.head(&y, &e.w2, &[0])?.into_iter().map(|v| v + e.b2).collect())
        };
        if self.level == Level::Blocks {
            for (i, block) in self.blocks.iter().enumerate() {
                check()?;
                if i == 2 * s.layers.len() {
                    turn(&h)?;
                }
                dev.block_run_rows(block, rows, &h)?;
            }
            if s.head_layers == 0 {
                turn(&h)?;
            }
            return finish(&h);
        }

        let shape = s.attn_shape();
        let (n, y, qkv) = (dev.buffer(t, d)?, dev.buffer(t, d)?, dev.buffer(t, 3 * d)?);
        // feed-forward buffers by width: the trunk's gated pair and the head's
        let mut wide: HashMap<usize, Buffer> = HashMap::new();
        for l in &self.layers {
            for c in [self.weights[l.w_in].rows, self.weights[l.w_out].cols] {
                if let std::collections::hash_map::Entry::Vacant(v) = wide.entry(c) {
                    v.insert(dev.buffer(t, c)?);
                }
            }
        }
        // every row's position in its own sequence
        let positions: Option<Vec<i32>> = group.map(|g| {
            let mut pos = vec![0i32; t];
            for i in 1..t {
                pos[i] = if g[i] == g[i - 1] { pos[i - 1] + 1 } else { 0 };
            }
            pos
        });
        let mut pool = CodesPool::new(dev, t);
        let normed = |norm: &Norm| dev.layernorm(&h, &norm.weight, norm.bias.as_ref().unwrap_or(&e.zero), eps, &n);
        let biased = |x: &Buffer, bias: &Option<Tensor>| bias.as_ref().map_or(Ok(()), |b| dev.activate(x, Activation::None, Some(b), x));
        for (i, l) in self.layers.iter().enumerate() {
            check()?;
            if i == s.layers.len() {
                turn(&h)?;
            }
            let x = match &l.attn_norm {
                Some(norm) => {
                    normed(norm)?;
                    &n
                }
                None => &h,
            };
            let c = pool.quantize(x, &self.quants[l.q_in], &mut trace)?;
            dev.gemm(c, &self.weights[l.w_qkv], &qkv)?;
            biased(&qkv, &l.b_qkv)?;
            if let Some(theta) = l.rope {
                dev.attention_rope(&qkv, &shape, theta, shape.head_dim, positions.as_deref())?;
            }
            let mask = Mask::Near { window: l.window, group };
            let mut q0 = 0;
            while q0 < t {
                check()?;
                let nq = self.attention_rows.min(t - q0);
                dev.attention(&qkv, None, &shape, &mask, q0, nq, &y)?;
                q0 += nq;
            }
            let c = pool.quantize(&y, &self.quants[l.q_out], &mut trace)?;
            dev.gemm(c, &self.weights[l.w_o], &n)?;
            biased(&n, &l.b_o)?;
            dev.add(&h, &n, &h)?;
            check()?;
            normed(&l.ffn_norm)?;
            let c = pool.quantize(&n, &self.quants[l.q_ffn_in], &mut trace)?;
            let (v, mid) = (&wide[&self.weights[l.w_in].rows], &wide[&self.weights[l.w_out].cols]);
            dev.gemm(c, &self.weights[l.w_in], v)?;
            dev.activate(v, l.activation, l.b_in.as_ref(), mid)?;
            let c = pool.quantize(mid, &self.quants[l.q_ffn_mid], &mut trace)?;
            dev.gemm(c, &self.weights[l.w_out], &n)?;
            biased(&n, &l.b_out)?;
            dev.add(&h, &n, &h)?;
        }
        check()?;
        if s.head_layers == 0 {
            turn(&h)?;
        }
        finish(&h)
    }
}
