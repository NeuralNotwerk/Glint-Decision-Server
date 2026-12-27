//! d1's vision tower and projector (LFM3-VL, `modeling_lfm3_vl.py`), in
//! float on the device: one frame's patches in, the language model's
//! embedding rows for that frame's placeholder tokens out.
//!
//! ```text
//! x = rmsnorm(linear(pixels, patchifier), embedding_norm)
//! per layer (pre-norm, no output norm):
//!   conv:       x += linear(conv2d_gate(linear(rmsnorm(x), in_proj)), out_proj)
//!   attention:  x += linear(attention(prepare_axial(linear(rmsnorm(x), [q; k; v]))), out_proj)
//!   both:       x += linear(swiglu(linear(rmsnorm(x), [w1; w3])), w2)
//! features = linear_bias(gelu(linear_bias(merge_rows(layernorm(x), m * m), l1)), l2)
//! ```
//!
//! Frames do not see each other in any layer, so each is run on its own: a
//! picture is one frame, a video one per time step.
//!
//! The weights are the release's own tensors in their own precision
//! (`vision.*`, written by `calib/vision_pack.py`): nothing is quantized.
//! They sit in the model file, or in a file of their own shared by every
//! build of the model.

use crate::backend::*;
use crate::d1q::SafeTensors;
use crate::family::Frame;
use crate::model::Cancelled;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug)]
pub struct TowerSpec {
    pub hidden: usize,
    pub intermediate: usize,
    /// Per layer: attention (true) or convolution.
    pub attention: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub kernel: usize,
    pub rope_theta: f64,
    pub merge: usize,
    pub patch_dim: usize,
    pub projector_hidden: usize,
    pub projector_eps: f32,
    /// The language model's width.
    pub out: usize,
}

impl TowerSpec {
    /// From the architecture (`config.json`); None when it has no vision tower.
    pub fn from_config(cfg: &Value) -> Result<Option<TowerSpec>> {
        let v = &cfg["vision_config"];
        if !v.is_object() {
            return Ok(None);
        }
        let n = |o: &Value, key: &str| -> Result<usize> { o[key].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config.json: {key} missing")) };
        let attention = v["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json: vision_config.layer_types missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("conv") => Ok(false),
                Some("full_attention") => Ok(true),
                other => Err(anyhow!("config.json: vision layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        let rope = &v["rope_parameters"];
        if rope["rope_type"].as_str() != Some("axial") {
            bail!("config.json: vision rope_type {} is not supported (axial only)", rope["rope_type"]);
        }
        if cfg["projector_hidden_act"].as_str() != Some("gelu") {
            bail!("config.json: projector_hidden_act {} is not supported (gelu only)", cfg["projector_hidden_act"]);
        }
        if cfg["projector_bias"].as_bool() != Some(true) {
            bail!("config.json: a projector without bias is not supported");
        }
        let (hidden, heads) = (n(v, "hidden_size")?, n(v, "num_attention_heads")?);
        let merge = n(v, "spatial_merge_size")?;
        if cfg["downsample_factor"].as_u64() != Some(merge as u64) {
            bail!("config.json: downsample_factor differs from the tower's spatial_merge_size");
        }
        let head_dim = hidden / heads;
        if head_dim % 4 != 0 {
            bail!("config.json: the vision head width {head_dim} is not a multiple of 4");
        }
        Ok(Some(TowerSpec {
            hidden,
            intermediate: n(v, "intermediate_size")?,
            attention,
            heads,
            kv_heads: n(v, "num_key_value_heads")?,
            head_dim,
            norm_eps: v["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            kernel: n(v, "conv_kernel_size")?,
            rope_theta: rope["rope_theta"].as_f64().ok_or_else(|| anyhow!("config.json: vision rope_theta missing"))?,
            merge,
            patch_dim: n(v, "in_channels")? * n(v, "temporal_patch_size")? * n(v, "patch_size")? * n(v, "patch_size")?,
            projector_hidden: n(cfg, "projector_hidden_size")?,
            projector_eps: cfg["projector_layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            out: n(&cfg["text_config"], "hidden_size")?,
        }))
    }

    /// What a backend must list to run the tower at the stage level.
    pub fn needs() -> Features {
        Features {
            level: 3,
            ops: OP_ADD | OP_LINEAR_BIAS | OP_SCATTER | OP_LAYERNORM | OP_GELU | OP_MERGE_ROWS | OP_CONV2D_GATE | OP_ATTENTION_AXIAL,
            block_kinds: 0,
            flags: 0,
        }
    }
}

enum Op {
    Conv { in_proj: Tensor, kernel: Tensor, out_proj: Tensor },
    Attention { qkv: Tensor, q_norm: Tensor, k_norm: Tensor, out_proj: Tensor },
}

struct Layer {
    operator_norm: Tensor,
    ffn_norm: Tensor,
    op: Op,
    w13: Tensor,
    w2: Tensor,
}

pub struct Tower {
    dev: Device,
    pub spec: TowerSpec,
    patchifier: Tensor,
    embedding_norm: Tensor,
    layers: Vec<Layer>,
    ln_weight: Tensor,
    ln_bias: Tensor,
    l1: (Tensor, Tensor),
    l2: (Tensor, Tensor),
    attention_rows: usize,
    /// The tower's buffers are float32 buffers of a backend whose working precision is narrower.
    f32_buffers: bool,
}

/// Whether a file carries a vision section.
pub fn has_section(st: &SafeTensors) -> bool {
    st.entries.keys().any(|k| k.starts_with("vision."))
}

/// Tensors of one input stacked by rows into one weight on the device: a copy
/// of the file's bytes, in the file's precision.
pub(super) fn float(dev: &Device, st: &SafeTensors, names: &[String], rows: usize, cols: usize) -> Result<Tensor> {
    let mut code = None;
    let mut bytes: Vec<u8> = Vec::new();
    for name in names {
        let (c, b) = raw(st, name)?;
        if code.is_some_and(|k| k != c) {
            bail!("{names:?} differ in precision; cannot stack them");
        }
        code = Some(c);
        bytes.extend_from_slice(b);
    }
    let code = code.ok_or_else(|| anyhow!("no tensor named"))?;
    let width = if code == DTYPE_F32 { 4 } else { 2 };
    if bytes.len() != rows * cols * width {
        bail!("{names:?}: {} values, expected {rows} x {cols}", bytes.len() / width);
    }
    dev.tensor(code, &bytes, rows, cols)
}

/// A float tensor's type for the backend and its bytes.
pub(super) fn raw<'a>(st: &'a SafeTensors, name: &str) -> Result<(u32, &'a [u8])> {
    let dtype = st.entry(name)?.dtype.clone();
    let code = match dtype.as_str() {
        "BF16" => DTYPE_BF16,
        "F32" => DTYPE_F32,
        other => bail!("{name}: float tensors are BF16 or F32, not {other}"),
    };
    Ok((code, st.bytes(name, &dtype)?.0))
}

/// A buffer of a media encoder: float32 where the backend has them. In float16
/// buffers the features land 1e-3 to 9e-3 from the float model
/// (docs/multimodal.md, section 9).
pub(super) fn buffer(dev: &Device, rows: usize, cols: usize) -> Result<Buffer> {
    if dev.caps()?.float_bits < 32 && dev.features()?.flags & FEATURE_BUFFER_F32 != 0 { dev.buffer_f32(rows, cols) } else { dev.buffer(rows, cols) }
}

impl Tower {
    /// Upload the vision section of `st` (the model file, or a file holding only the section).
    pub fn load(dev: &Device, st: &SafeTensors, spec: TowerSpec) -> Result<Tower> {
        dev.require(&TowerSpec::needs(), "the vision tower")?;
        let caps = dev.caps()?;
        if caps.flags & CAP_STAGES == 0 {
            bail!("backend `{}` has no stage level, which the vision tower is driven at", dev.name());
        }
        let find = |tail: &str| -> Result<String> {
            let key = st.entries.keys().find(|k| k.starts_with("vision.") && k.ends_with(tail)).ok_or_else(|| anyhow!("no `vision.*{tail}` in the file"))?;
            Ok(key.trim_end_matches(tail).to_string())
        };
        let (tower, projector) = (find("vision_tower.patchifier.weight")? + "vision_tower.", find("multi_modal_projector.linear_1.weight")? + "multi_modal_projector.");
        let float = |names: &[String], rows: usize, cols: usize| float(dev, st, names, rows, cols);
        let t = |name: &str, rows: usize, cols: usize| float(&[format!("{tower}{name}")], rows, cols);
        let p = |name: &str, rows: usize, cols: usize| float(&[format!("{projector}{name}")], rows, cols);
        let (d, inter, hd) = (spec.hidden, spec.intermediate, spec.head_dim);
        let (q, kv) = (spec.heads * hd, spec.kv_heads * hd);
        let mut layers = Vec::with_capacity(spec.attention.len());
        for (i, attention) in spec.attention.iter().enumerate() {
            let l = |s: &str| format!("{tower}layers.{i}.{s}");
            let op = if *attention {
                Op::Attention {
                    qkv: float(&[l("self_attn.q_proj.weight"), l("self_attn.k_proj.weight"), l("self_attn.v_proj.weight")], q + 2 * kv, d)?,
                    q_norm: float(&[l("self_attn.q_layernorm.weight")], 1, hd)?,
                    k_norm: float(&[l("self_attn.k_layernorm.weight")], 1, hd)?,
                    out_proj: float(&[l("self_attn.out_proj.weight")], d, q)?,
                }
            } else {
                Op::Conv {
                    in_proj: float(&[l("conv.in_proj.weight")], 3 * d, d)?,
                    kernel: float(&[l("conv.spatial_conv.weight")], d, spec.kernel * spec.kernel)?,
                    out_proj: float(&[l("conv.out_proj.weight")], d, d)?,
                }
            };
            layers.push(Layer {
                operator_norm: float(&[l("operator_norm.weight")], 1, d)?,
                ffn_norm: float(&[l("ffn_norm.weight")], 1, d)?,
                op,
                w13: float(&[l("feed_forward.w1.weight"), l("feed_forward.w3.weight")], 2 * inter, d)?,
                w2: float(&[l("feed_forward.w2.weight")], d, inter)?,
            });
        }
        let merged = d * spec.merge * spec.merge;
        let tower = Tower {
            dev: dev.clone(),
            patchifier: t("patchifier.weight", d, spec.patch_dim)?,
            embedding_norm: t("embedding_norm.weight", 1, d)?,
            layers,
            ln_weight: p("layer_norm.weight", 1, d)?,
            ln_bias: p("layer_norm.bias", 1, d)?,
            l1: (p("linear_1.weight", spec.projector_hidden, merged)?, p("linear_1.bias", 1, spec.projector_hidden)?),
            l2: (p("linear_2.weight", spec.out, spec.projector_hidden)?, p("linear_2.bias", 1, spec.out)?),
            attention_rows: if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX },
            f32_buffers: caps.float_bits < 32 && dev.features()?.flags & FEATURE_BUFFER_F32 != 0,
            spec,
        };
        dev.sync().context("uploading the vision tower")?;
        Ok(tower)
    }

    /// The float precision the tower's buffers are held in on this backend.
    pub fn float_bits(&self) -> u32 {
        if self.f32_buffers { 32 } else { self.dev.caps().map_or(0, |c| c.float_bits) }
    }

    /// A buffer of the tower: float32 where the backend has them. In float16
    /// buffers the features land 1e-3 to 9e-3 from the float model
    /// (docs/multimodal.md, section 9).
    fn buffer(&self, rows: usize, cols: usize) -> Result<Buffer> {
        if self.f32_buffers { self.dev.buffer_f32(rows, cols) } else { self.dev.buffer(rows, cols) }
    }

    /// One frame through the tower: its hidden states [patches, hidden], before the projector.
    pub fn encode(&self, frame: &Frame, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        let (d, inter, hd) = (s.hidden, s.intermediate, s.head_dim);
        let t = frame.grid_h * frame.grid_w;
        if t == 0 || frame.grid_h % s.merge != 0 || frame.grid_w % s.merge != 0 || frame.pixels.len() != t * s.patch_dim {
            bail!("vision frame: a {} x {} grid with {} values", frame.grid_h, frame.grid_w, frame.pixels.len());
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let grid = Grid { height: frame.grid_h as u32, width: frame.grid_w as u32, merge: s.merge as u32, reserved: 0 };
        let (ys, xs) = grid.positions();
        let shape = AttnShape { heads: s.heads as u32, kv_heads: s.kv_heads as u32, head_dim: hd as u32, reserved: 0 };
        let everyone = vec![0i32; t];

        let h = self.buffer(t, d)?;
        {
            let px = self.buffer(t, s.patch_dim)?;
            px.write(&frame.pixels)?;
            dev.linear(&px, &self.patchifier, &h)?;
        }
        dev.rmsnorm(&h, &self.embedding_norm, s.norm_eps, None, &h)?;
        let (n, y, y2) = (self.buffer(t, d)?, self.buffer(t, d)?, self.buffer(t, d)?);
        let (ab, mid) = (self.buffer(t, 2 * inter)?, self.buffer(t, inter)?);
        let mut bcx: Option<Buffer> = None;
        let mut qkv: Option<Buffer> = None;
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.operator_norm, s.norm_eps, None, &n)?;
            match &layer.op {
                Op::Conv { in_proj, kernel, out_proj } => {
                    if bcx.is_none() {
                        bcx = Some(self.buffer(t, 3 * d)?);
                    }
                    let bcx = bcx.as_ref().unwrap();
                    dev.linear(&n, in_proj, bcx)?;
                    dev.conv2d_gate(bcx, kernel, &grid, &y)?;
                    dev.linear(&y, out_proj, &y2)?;
                }
                Op::Attention { qkv: w, q_norm, k_norm, out_proj } => {
                    if qkv.is_none() {
                        qkv = Some(self.buffer(t, (s.heads + 2 * s.kv_heads) * hd)?);
                    }
                    let qkv = qkv.as_ref().unwrap();
                    dev.linear(&n, w, qkv)?;
                    dev.attention_prepare_axial(qkv, &shape, Some(q_norm), Some(k_norm), s.norm_eps, s.rope_theta, &ys, &xs)?;
                    // every patch of the frame sees every patch: the set mask with the whole frame as its state
                    let mask = Mask::Set { state_len: t, group: &everyone };
                    let mut q0 = 0;
                    while q0 < t {
                        check()?;
                        let nq = self.attention_rows.min(t - q0);
                        dev.attention(qkv, None, &shape, &mask, q0, nq, &y)?;
                        q0 += nq;
                    }
                    dev.linear(&y, out_proj, &y2)?;
                }
            }
            dev.add(&h, &y2, &h)?;
            check()?;
            dev.rmsnorm(&h, &layer.ffn_norm, s.norm_eps, None, &n)?;
            dev.linear(&n, &layer.w13, &ab)?;
            dev.swiglu(&ab, &mid)?;
            dev.linear(&mid, &layer.w2, &y2)?;
            dev.add(&h, &y2, &h)?;
        }
        Ok(h)
    }

    /// The projector: a frame's hidden states to its language tokens [patches / merge^2, out].
    pub fn project(&self, h: &Buffer) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        let block = s.merge * s.merge;
        dev.layernorm(h, &self.ln_weight, &self.ln_bias, s.projector_eps, h)?;
        let merged = self.buffer(h.rows / block, s.hidden * block)?;
        dev.merge_rows(h, block, &merged)?;
        let p = self.buffer(merged.rows, s.projector_hidden)?;
        dev.linear_bias(&merged, &self.l1.0, &self.l1.1, &p)?;
        dev.gelu(&p, &p)?;
        let out = self.buffer(merged.rows, s.out)?;
        dev.linear_bias(&p, &self.l2.0, &self.l2.1, &out)?;
        Ok(out)
    }

    /// Every frame of a picture or video, in order: the features [tokens, out] that replace the placeholder tokens.
    pub fn features<'a>(&self, frames: impl Iterator<Item = &'a Frame> + Clone, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let block = self.spec.merge * self.spec.merge;
        let total: usize = frames.clone().map(|f| f.grid_h * f.grid_w / block).sum();
        let all = self.buffer(total, self.spec.out)?;
        let mut at = 0i32;
        for frame in frames {
            let f = self.project(&self.encode(frame, cancel)?)?;
            let rows: Vec<i32> = (at..at + f.rows as i32).collect();
            self.dev.scatter(&f, &rows, &all)?;
            at += f.rows as i32;
        }
        Ok(all)
    }
}
