//! Nemotron-Decision on a device: what its d1q container holds, and the
//! layer graph that drives the backend over it at the level the backend takes.
//!
//! The trunk is `Ministral3Model` as HF transformers runs it
//! (`modeling_ministral3.py`) with `is_causal` off. Every layer is two
//! pre-norm residual halves:
//!
//! ```text
//!   h += o(attention(q(n), k(n), v(n))),   n = rmsnorm(h, input_layernorm)
//!   h += down(silu(gate(n)) * up(n)),      n = rmsnorm(h, post_attention_layernorm)
//! ```
//!
//! Every token attends to every token. Q and K are rotated by a frequency
//! table (YaRN) and Q is scaled by `1 + beta ln(1 + floor(pos / span))`;
//! neither is normalised. The integer GEMMs are the seven weight matrices of
//! a layer; everything else is float on the device.
//!
//! The head is a matrix of its own, not the embedding. A file holds one float
//! table, `tokens.weight`: the embedding's rows, then the head's rows for the
//! option codes alone (`arch.decision.head_tokens` names them, in order), so
//! the whole forward (`glint_graph_run`), which embeds from and reads with one
//! table, serves this model as it is.

use crate::backend::{
    AttnShape, Block, BlockDesc, Buffer, Caps, Device, Features, Graph, Mask, Quant, RopeTable, Tensor, Weight, BLOCK_FFN, BLOCK_PLAIN_ATTENTION, FEATURE_PRENORM,
    OP_ADD, OP_ATTENTION_TABLE,
};
use crate::d1q::{Manifest, SafeTensors};
use crate::family::load::{CodesPool, Loader};
use crate::model::{Cancelled, Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// The architecture a release's `config.json` records.
#[derive(Clone, Debug)]
pub struct Spec {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub vocab: usize,
    /// The rotary frequencies by formula, against which the file's are checked.
    pub inv_freq: Vec<f64>,
    pub scale_span: u32,
    pub scale_beta: f64,
    /// Vocabulary token of each head row the file holds; empty for a bare `config.json`.
    pub head_tokens: Vec<u32>,
}

/// `arch.decision.head_tokens` of a model file's manifest.
pub fn head_tokens(arch: &Value) -> Result<Option<Vec<u32>>> {
    match &arch["decision"]["head_tokens"] {
        Value::Null => Ok(None),
        v => {
            let t: Option<Vec<u32>> = v.as_array().and_then(|a| a.iter().map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok())).collect());
            Ok(Some(t.ok_or_else(|| anyhow!("arch.decision.head_tokens is not a list of token ids"))?))
        }
    }
}

/// YaRN's inverse frequencies (transformers' `_compute_yarn_parameters`, `truncate` on).
fn yarn(theta: f64, dim: usize, factor: f64, original: f64, beta_fast: f64, beta_slow: f64) -> Vec<f64> {
    let correction = |rotations: f64| dim as f64 * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
    let low = correction(beta_fast).floor().max(0.0);
    let mut high = correction(beta_slow).ceil().min(dim as f64 - 1.0);
    if high == low {
        high += 0.001;
    }
    (0..dim / 2)
        .map(|i| {
            let plain = 1.0 / theta.powf(2.0 * i as f64 / dim as f64);
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            plain / factor * ramp + plain * (1.0 - ramp)
        })
        .collect()
}

impl Spec {
    pub fn from_config(cfg: &Value) -> Result<Spec> {
        let num = |k: &str| -> Result<usize> { cfg[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config.json: `{k}` missing")) };
        match cfg["model_type"].as_str() {
            Some("ministral3") => {}
            other => bail!("config.json: model_type {other:?} is not a Ministral-3 text trunk"),
        }
        // what the graph below assumes, checked so that another checkpoint is refused and not misread
        if cfg["is_causal"].as_bool() != Some(false) {
            bail!("config.json: `is_causal` is not false; only the trunk read both ways is supported");
        }
        for k in ["attention_bias", "mlp_bias", "tie_word_embeddings"] {
            if cfg[k].as_bool() == Some(true) {
                bail!("config.json: `{k}` is not supported");
            }
        }
        if !cfg["sliding_window"].is_null() {
            bail!("config.json: sliding_window is not supported");
        }
        if cfg["hidden_act"].as_str().unwrap_or("silu") != "silu" {
            bail!("config.json: hidden_act {} is not supported", cfg["hidden_act"]);
        }
        let rope = &cfg["rope_parameters"];
        if rope["rope_type"].as_str() != Some("yarn") {
            bail!("config.json: rope_type {} is not supported (yarn is)", rope["rope_type"]);
        }
        let f = |k: &str| rope[k].as_f64().filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| anyhow!("config.json: rope_parameters.{k} missing"));
        // cos and sin carry no factor only when the two mscales agree
        if !rope["attention_factor"].is_null() && rope["attention_factor"].as_f64() != Some(1.0) || f("mscale")? != f("mscale_all_dim")? {
            bail!("config.json: a YaRN attention factor other than 1 is not supported");
        }
        if !rope["partial_rotary_factor"].is_null() && rope["partial_rotary_factor"].as_f64() != Some(1.0) || rope["truncate"].as_bool() == Some(false) {
            bail!("config.json: partial_rotary_factor and truncate = false are not supported");
        }
        let (hidden, heads, kv_heads) = (num("hidden_size")?, num("num_attention_heads")?, num("num_key_value_heads")?);
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            bail!("config.json: {heads} heads over {kv_heads} key/value heads");
        }
        let head_dim = cfg["head_dim"].as_u64().map_or(hidden / heads, |d| d as usize);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            bail!("config.json: head_dim {head_dim}");
        }
        let original = f("original_max_position_embeddings")?;
        let beta = |k: &str, default: f64| rope[k].as_f64().filter(|v| *v > 0.0).unwrap_or(default);
        Ok(Spec {
            layers: num("num_hidden_layers")?,
            hidden,
            intermediate: num("intermediate_size")?,
            heads,
            kv_heads,
            head_dim,
            norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            vocab: num("vocab_size")?,
            inv_freq: yarn(f("rope_theta")?, head_dim, f("factor")?, original, beta("beta_fast", 32.0), beta("beta_slow", 1.0)),
            scale_span: original as u32,
            scale_beta: rope["llama_4_scaling_beta"].as_f64().ok_or_else(|| anyhow!("config.json: rope_parameters.llama_4_scaling_beta missing"))?,
            head_tokens: head_tokens(cfg)?.unwrap_or_default(),
        })
    }

    fn attn_shape(&self) -> AttnShape {
        AttnShape { heads: self.heads as u32, kv_heads: self.kv_heads as u32, head_dim: self.head_dim as u32, reserved: 0 }
    }
}

struct Layer {
    attn_norm: Tensor,
    q_in: usize,
    w_qkv: usize,
    q_out: usize,
    w_o: usize,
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
    /// The embedding's rows, then the head's rows of `spec.head_tokens`.
    table: Tensor,
    final_norm: Tensor,
    rope: RopeTable,
    head_row: HashMap<u32, i32>,
    layers: Vec<Layer>,
    weights: Vec<Weight>,
    quants: Vec<(String, Quant)>,
    linears: HashMap<String, LinearRef>,
    /// Query rows per attention call (stages level).
    pub attention_rows: usize,
    pub level: Level,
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
    match level {
        Level::Stages => Features { level: 2, ops: OP_ADD | OP_ATTENTION_TABLE, block_kinds: 0, flags: 0 },
        _ => Features { level: 2, ops: 0, block_kinds: (1 << BLOCK_PLAIN_ATTENTION) | (1 << BLOCK_FFN), flags: FEATURE_PRENORM },
    }
}

impl Model {
    /// Upload a d1q container to the device. Refuses a backend that lacks an
    /// operation the graph needs, and a file holding a precision pair the
    /// device does not multiply natively.
    pub fn load(dev: &Device, st: &SafeTensors, spec: Spec, level: Option<Level>) -> Result<Model> {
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
        dev.require(&needs(level), "the nemotron family (Ministral-3 trunk with two-way attention)")?;
        if let Err(why) = manifest.cost(&caps, dev.name()) {
            bail!("{why}; refusing to load a file the backend would have to unpack");
        }
        if spec.head_tokens.is_empty() {
            bail!("the file's manifest names no head rows (arch.decision.head_tokens)");
        }
        let inv_freq = st.f32("float.rope.inv_freq")?;
        if inv_freq.len() != spec.inv_freq.len() || inv_freq.iter().zip(&spec.inv_freq).any(|(a, b)| ((*a as f64 - b) / b).abs() > 1e-5) {
            bail!("float.rope.inv_freq is not the frequency table arch.rope_parameters describes");
        }
        let rope = RopeTable { inv_freq, scale_span: spec.scale_span, scale_beta: spec.scale_beta };
        let mut ld = Loader::new(dev, st, &manifest, "float.".to_string());
        let d = spec.hidden;
        let table = ld.float("tokens.weight", spec.vocab + spec.head_tokens.len(), d)?;
        let head_row: HashMap<u32, i32> = spec.head_tokens.iter().enumerate().map(|(i, t)| (*t, (spec.vocab + i) as i32)).collect();
        let final_norm = ld.float("norm.weight", 1, d)?;
        let mut layers = Vec::new();
        for i in 0..spec.layers {
            let l = |s: &str| format!("L{i}.{s}");
            let q_in = ld.quant(&l("attn_in"))?;
            let w_qkv = ld.weight(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q_in)?;
            let q_out = ld.quant(&l("attn_out"))?;
            let w_o = ld.weight(&[l("self_attn.o_proj")], q_out)?;
            let q_ffn_in = ld.quant(&l("ffn_in"))?;
            let w_gate_up = ld.weight(&[l("mlp.gate_proj"), l("mlp.up_proj")], q_ffn_in)?;
            let q_ffn_mid = ld.quant(&l("ffn_mid"))?;
            let w_down = ld.weight(&[l("mlp.down_proj")], q_ffn_mid)?;
            layers.push(Layer {
                attn_norm: ld.float(&format!("layers.{i}.input_layernorm.weight"), 1, d)?,
                q_in,
                w_qkv,
                q_out,
                w_o,
                ffn_norm: ld.float(&format!("layers.{i}.post_attention_layernorm.weight"), 1, d)?,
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
                blocks.push(dev.block(&BlockDesc::PlainAttention {
                    norm_in: &l.attn_norm,
                    q_in: &quants[l.q_in].1,
                    w_qkv: &weights[l.w_qkv],
                    q_out: &quants[l.q_out].1,
                    w_o: &weights[l.w_o],
                    eps,
                    shape: spec.attn_shape(),
                    rope: &rope,
                })?);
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
                graph = Some(dev.graph(&blocks, &table, &final_norm, eps)?);
            }
        }
        dev.sync().context("uploading the model")?;
        let attention_rows = if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX };
        Ok(Model { dev: dev.clone(), caps, spec, manifest, table, final_norm, rope, head_row, layers, weights, quants, linears, attention_rows, level, blocks, graph })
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

    /// One pass over `ids`, one two-way sequence. Returns the head's logits of
    /// `tokens` (vocabulary ids among `spec.head_tokens`) at row `read`.
    pub fn forward(&self, ids: &[i32], read: usize, tokens: &[u32], cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<f32>> {
        let t = ids.len();
        if read >= t {
            bail!("forward: {t} ids, row {read} read");
        }
        let rows: Vec<i32> = tokens
            .iter()
            .map(|k| self.head_row.get(k).copied().ok_or_else(|| anyhow!("the file holds no head row for token {k}")))
            .collect::<Result<_>>()?;
        let (dev, s) = (&self.dev, &self.spec);
        if self.level != Level::Stages && trace.is_some() {
            bail!("intermediate values can only be traced at the stages level");
        }
        // one chain, one group: every row sees every row
        let group = vec![0i32; t];
        if let Some(graph) = &self.graph {
            return dev.graph_run(graph, ids, t, &group, &[read as i32], &rows);
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let (d, eps) = (s.hidden, s.norm_eps);
        let h = dev.buffer(t, d)?;
        dev.embed(&self.table, ids, &h)?;
        let finish = |h: &Buffer| -> Result<Vec<f32>> {
            let picked = dev.buffer(1, d)?;
            dev.gather(h, &[read as i32], &picked)?;
            dev.rmsnorm(&picked, &self.final_norm, eps, None, &picked)?;
            dev.head(&picked, &self.table, &rows)
        };
        if self.level == Level::Blocks {
            for block in &self.blocks {
                check()?;
                dev.block_run(block, t, &group, &h)?;
            }
            return finish(&h);
        }

        let shape = s.attn_shape();
        let mask = Mask::Set { state_len: t, group: &group };
        let wide = s.heads * s.head_dim;
        let (n, y) = (dev.buffer(t, d)?, dev.buffer(t, d)?);
        let (qkv, out) = (dev.buffer(t, wide + 2 * s.kv_heads * s.head_dim)?, dev.buffer(t, wide)?);
        let (ffn_ab, ffn_mid) = (dev.buffer(t, 2 * s.intermediate)?, dev.buffer(t, s.intermediate)?);
        let mut pool = CodesPool::new(dev, t);
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.attn_norm, eps, None, &n)?;
            let c = pool.quantize(&n, &self.quants[layer.q_in], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_qkv], &qkv)?;
            dev.attention_prepare_table(&qkv, &shape, &self.rope, None)?;
            let mut q0 = 0;
            while q0 < t {
                check()?;
                let nq = self.attention_rows.min(t - q0);
                dev.attention(&qkv, None, &shape, &mask, q0, nq, &out)?;
                q0 += nq;
            }
            let c = pool.quantize(&out, &self.quants[layer.q_out], &mut trace)?;
            dev.gemm(c, &self.weights[layer.w_o], &y)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub fn config() -> Value {
        json!({"model_type": "ministral3", "is_causal": false, "attention_bias": false, "mlp_bias": false, "tie_word_embeddings": false, "sliding_window": null,
               "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 34, "num_attention_heads": 32, "num_key_value_heads": 8,
               "head_dim": 128, "rms_norm_eps": 1e-5, "vocab_size": 131072,
               "rope_parameters": {"rope_type": "yarn", "factor": 16.0, "rope_theta": 5000000.0, "original_max_position_embeddings": 16384, "beta_fast": 32.0, "beta_slow": 1.0,
                                   "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1}})
    }

    #[test]
    fn yarn_frequencies_are_transformers() {
        // transformers 5.23.0, Ministral3RotaryEmbedding(config).inv_freq (float32) at the pairs named
        let s = Spec::from_config(&config()).unwrap();
        assert_eq!(s.inv_freq.len(), 64);
        for (i, want) in YARN {
            assert!((s.inv_freq[i] / want - 1.0).abs() < 1e-6, "pair {i}: {} against {want}", s.inv_freq[i]);
        }
    }
    const YARN: [(usize, f64); 11] = [(0, 1.000000000e+00), (1, 7.858300209e-01), (12, 5.545530841e-02), (20, 7.056347094e-03), (24, 1.922057127e-03), (28, 4.397763696e-04), (32, 5.590170258e-05), (36, 1.065882589e-05), (40, 4.064655514e-06), (48, 5.910885079e-07), (63, 1.590674792e-08)];

    #[test]
    fn another_trunk_is_refused() {
        let e = |k: &str, v: Value| {
            let mut c = config();
            match k.strip_prefix("rope.") {
                Some(r) => c["rope_parameters"][r] = v,
                None => c[k] = v,
            }
            Spec::from_config(&c).err().unwrap_or_else(|| panic!("{k} should be refused")).to_string()
        };
        assert!(e("model_type", json!("qwen3")).contains("Ministral-3"));
        assert!(e("is_causal", json!(true)).contains("is_causal"));
        assert!(e("is_causal", Value::Null).contains("is_causal"));
        assert!(e("tie_word_embeddings", json!(true)).contains("tie_word_embeddings"));
        assert!(e("sliding_window", json!(4096)).contains("sliding_window"));
        assert!(e("rope.rope_type", json!("default")).contains("rope_type"));
        assert!(e("rope.mscale", json!(0.5)).contains("attention factor"));
        assert!(e("rope.llama_4_scaling_beta", Value::Null).contains("llama_4_scaling_beta"));
    }
}
