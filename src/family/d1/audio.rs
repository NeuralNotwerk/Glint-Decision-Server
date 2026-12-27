//! The omni checkpoints' audio encoder and projector (LFM3-Omni,
//! `modeling_lfm3_omni.py`), in float on the device: one clip's log-mel
//! frames in, the language model's embedding rows for its placeholder tokens
//! out.
//!
//! ```text
//! x = silu(conv 3x3 / 2 of the mel plane, 1 -> C channels)
//! twice: x = silu(linear_bias(conv2d_depthwise(x, 3x3 / 2)))
//! x = linear_bias(merge_rows(x, mel / 8))              one row a token
//! per layer (pre-norm, no output norm):
//!   conv:       x += linear(conv_gate(linear(rmsnorm(x), in_proj)), out_proj)
//!   attention:  x += linear(attention(prepare(linear(rmsnorm(x), [q; k; v])), window), out_proj)
//!   both:       x += linear(swiglu(linear(rmsnorm(x), [w1; w3])), w2)
//! x = rmsnorm(x, embedding_norm)
//! features = linear_bias(gelu(linear_bias(layernorm(x), l1)), l2)
//! ```
//!
//! The mel plane is a grid in raster order with time down and mel across.
//! The convolutions hold many rows a token (an hour of rows before the first
//! layer would be gigabytes), so they run over the clip in pieces; a token
//! depends on seven mel frames either side of its own eight, so a piece with
//! one token of margin gives the same values as the whole clip.
//!
//! The weights are the release's own tensors in their own precision
//! (`audio.*`, written by `calib/audio_pack.py`): nothing is quantized. The
//! checkpoint's speech output (its codebook embedding and depth decoder) is
//! not part of the file and not served.

use crate::family::load::{buffer, float, raw};
use crate::backend::*;
use crate::d1q::SafeTensors;
use crate::family::Mel;
use crate::model::Cancelled;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

/// Mel frames a token: three convolutions of stride 2.
const STRIDE: usize = 8;
/// Tokens the convolutions make at a time.
const PIECE: usize = 64;
/// The audio projector's LayerNorm epsilon, torch's default (the release sets none).
const PROJECTOR_EPS: f32 = 1e-5;

#[derive(Clone, Debug)]
pub struct EncoderSpec {
    pub bands: usize,
    pub channels: usize,
    pub hidden: usize,
    /// Per layer: attention (true) or convolution.
    pub attention: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kernel: usize,
    pub window: usize,
    pub norm_eps: f32,
    pub rope_theta: f64,
    /// The language model's width.
    pub out: usize,
}

impl EncoderSpec {
    /// From the architecture (`config.json`); None when it has no audio encoder.
    pub fn from_config(cfg: &Value) -> Result<Option<EncoderSpec>> {
        let a = &cfg["audio_encoder_config"];
        if !a.is_object() {
            return Ok(None);
        }
        let t = &a["text_config"];
        let n = |o: &Value, key: &str| -> Result<usize> {
            o[key].as_u64().filter(|x| *x > 0).map(|x| x as usize).ok_or_else(|| anyhow!("config.json: audio encoder {key} missing"))
        };
        if t["model_type"].as_str() != Some("lfm2") {
            bail!("config.json: an audio encoder of `{}` layers is not supported (lfm2 only)", t["model_type"]);
        }
        let attention = t["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json: audio encoder layer_types missing"))?
            .iter()
            .map(|t| match t.as_str() {
                Some("conv") => Ok(false),
                Some("full_attention") => Ok(true),
                other => Err(anyhow!("config.json: audio layer type {other:?} is not supported")),
            })
            .collect::<Result<Vec<_>>>()?;
        let rope = &t["rope_parameters"];
        if rope["rope_type"].as_str() != Some("default") {
            bail!("config.json: audio rope_type {} is not supported (default only)", rope["rope_type"]);
        }
        if t["conv_bias"].as_bool() == Some(true) {
            bail!("config.json: audio convolutions with a bias are not supported");
        }
        let (hidden, heads) = (n(a, "hidden_size")?, n(t, "num_attention_heads")?);
        if n(t, "hidden_size")? != hidden || hidden % heads != 0 {
            bail!("config.json: the audio encoder's widths do not agree");
        }
        let bands = n(a, "num_mel_bins")?;
        if bands % STRIDE != 0 {
            bail!("config.json: {bands} mel bins is not a multiple of {STRIDE}");
        }
        Ok(Some(EncoderSpec {
            bands,
            channels: n(a, "conv_channels")?,
            hidden,
            attention,
            heads,
            kv_heads: n(t, "num_key_value_heads")?,
            head_dim: hidden / heads,
            kernel: n(t, "conv_L_cache")?,
            window: n(a, "sliding_window")?,
            norm_eps: t["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: rope["rope_theta"].as_f64().ok_or_else(|| anyhow!("config.json: audio rope_theta missing"))?,
            out: n(&cfg["text_config"], "hidden_size")?,
        }))
    }

    /// What a backend must list to run the encoder at the stage level.
    pub fn needs() -> Features {
        Features {
            level: 3,
            ops: OP_ADD | OP_LINEAR_BIAS | OP_SCATTER | OP_LAYERNORM | OP_GELU | OP_MERGE_ROWS | OP_CONV2D_DEPTHWISE | OP_SILU,
            block_kinds: 0,
            flags: FEATURE_BUFFER_F32 | FEATURE_CAUSAL_F32,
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

type Affine = (Tensor, Tensor);

pub struct Encoder {
    dev: Device,
    pub spec: EncoderSpec,
    conv_in: Affine,
    /// The two depthwise convolutions, each with the linear after it.
    halve: [(Affine, Affine); 2],
    lin_out: Affine,
    layers: Vec<Layer>,
    intermediate: usize,
    last_norm: Tensor,
    layer_norm: Affine,
    l1: Affine,
    l2: Affine,
    attention_rows: usize,
    piece: usize,
}

/// Whether a file carries an audio section.
pub fn has_section(st: &SafeTensors) -> bool {
    st.entries.keys().any(|k| k.starts_with("audio."))
}

impl Encoder {
    /// Upload the audio section of `st` (the model file, or a file holding only the section).
    pub fn load(dev: &Device, st: &SafeTensors, spec: EncoderSpec) -> Result<Encoder> {
        dev.require(&EncoderSpec::needs(), "the audio encoder")?;
        let caps = dev.caps()?;
        if caps.flags & CAP_STAGES == 0 {
            bail!("backend `{}` has no stage level, which the audio encoder is driven at", dev.name());
        }
        let find = |tail: &str| -> Result<String> {
            let key = st.entries.keys().find(|k| k.starts_with("audio.") && k.ends_with(tail)).ok_or_else(|| anyhow!("no `audio.*{tail}` in the file"))?;
            Ok(key.trim_end_matches(tail).to_string())
        };
        let (enc, projector) = (find("audio_encoder.downsample.conv_in.weight")? + "audio_encoder.", find("audio_projector.linear_1.weight")? + "audio_projector.");
        let t = |names: &[String], rows: usize, cols: usize| float(dev, st, names, rows, cols);
        let (c, d, hd) = (spec.channels, spec.hidden, spec.head_dim);
        let down = |name: &str| format!("{enc}downsample.{name}");
        // A weight with its columns in another order: column i of the device's is column `from(i)` of the file's.
        let turned = |name: &str, rows: usize, cols: usize, from: &dyn Fn(usize) -> usize| -> Result<Affine> {
            let (code, bytes) = raw(st, &format!("{name}.weight"))?;
            let width = if code == DTYPE_F32 { 4 } else { 2 };
            if bytes.len() != rows * cols * width {
                bail!("{name}: {} values, expected {rows} x {cols}", bytes.len() / width);
            }
            let mut out = Vec::with_capacity(bytes.len());
            for row in bytes.chunks_exact(cols * width) {
                for i in 0..cols {
                    out.extend_from_slice(&row[from(i) * width..][..width]);
                }
            }
            Ok((dev.tensor(code, &out, rows, cols)?, t(&[format!("{name}.bias")], 1, rows)?))
        };
        // a 3 x 3 kernel is [mel][time] in the file and [time][mel] over a grid with time down
        let depthwise = |name: &str| turned(&down(name), c, 9, &|i| i % 3 * 3 + i / 3);
        // lin_out's inputs run [channel][mel] in the file and [mel][channel] in merged rows
        let m = spec.bands / STRIDE;
        let lin_out = turned(&down("lin_out"), d, m * c, &|i| i % c * m + i / c)?;
        let affine = |name: &str, rows: usize, cols: usize| -> Result<Affine> { Ok((t(&[format!("{name}.weight")], rows, cols)?, t(&[format!("{name}.bias")], 1, rows)?)) };
        let (q, kv) = (spec.heads * hd, spec.kv_heads * hd);
        // the width the release derives from intermediate_size, read off the weight itself
        let intermediate = st.entry(&format!("{enc}lfm.layers.0.feed_forward.w1.weight"))?.shape[0];
        let mut layers = Vec::with_capacity(spec.attention.len());
        for (i, attention) in spec.attention.iter().enumerate() {
            let l = |s: &str| format!("{enc}lfm.layers.{i}.{s}.weight");
            let op = if *attention {
                Op::Attention {
                    qkv: t(&[l("self_attn.q_proj"), l("self_attn.k_proj"), l("self_attn.v_proj")], q + 2 * kv, d)?,
                    q_norm: t(&[l("self_attn.q_layernorm")], 1, hd)?,
                    k_norm: t(&[l("self_attn.k_layernorm")], 1, hd)?,
                    out_proj: t(&[l("self_attn.out_proj")], d, q)?,
                }
            } else {
                Op::Conv { in_proj: t(&[l("conv.in_proj")], 3 * d, d)?, kernel: t(&[l("conv.conv")], d, spec.kernel)?, out_proj: t(&[l("conv.out_proj")], d, d)? }
            };
            layers.push(Layer {
                operator_norm: t(&[l("operator_norm")], 1, d)?,
                ffn_norm: t(&[l("ffn_norm")], 1, d)?,
                op,
                w13: t(&[l("feed_forward.w1"), l("feed_forward.w3")], 2 * intermediate, d)?,
                w2: t(&[l("feed_forward.w2")], d, intermediate)?,
            });
        }
        // the most rows of a piece are the first convolution's: a quarter of the plane, with a token of margin
        let rows = if caps.max_rows > 0 { caps.max_rows as usize } else { usize::MAX };
        let piece = PIECE.min((rows / (spec.bands / 2 * STRIDE / 2)).saturating_sub(1));
        if piece == 0 {
            bail!("this device takes too few rows in one call ({rows}) for the audio encoder");
        }
        let projected = st.entry(&format!("{projector}linear_1.weight"))?.shape[0];
        let encoder = Encoder {
            dev: dev.clone(),
            conv_in: affine(&down("conv_in"), c, 9)?,
            halve: [(depthwise("conv_mid")?, affine(&down("lin_mid"), c, c)?), (depthwise("conv_end")?, affine(&down("lin_end"), c, c)?)],
            lin_out,
            layers,
            intermediate,
            last_norm: t(&[format!("{enc}lfm.embedding_norm.weight")], 1, d)?,
            layer_norm: (t(&[format!("{projector}layer_norm.weight")], 1, d)?, t(&[format!("{projector}layer_norm.bias")], 1, d)?),
            l1: affine(&format!("{projector}linear_1"), projected, d)?,
            l2: affine(&format!("{projector}linear_2"), spec.out, projected)?,
            attention_rows: if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX },
            piece,
            spec,
        };
        dev.sync().context("uploading the audio encoder")?;
        Ok(encoder)
    }

    fn buffer(&self, rows: usize, cols: usize) -> Result<Buffer> {
        buffer(&self.dev, rows, cols)
    }

    /// Mel frames [first, last) of a clip through the convolutions: one row a token.
    fn halved(&self, mel: &Mel, first: usize, last: usize) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        let (h, w, c) = (last - first, s.bands, s.channels);
        // the first convolution has one input channel: its taps as rows of nine, [mel][time] as the file's kernel
        let (mut h2, mut w2) = (h.div_ceil(2), w / 2);
        let at = |y: i64, x: i64| if y < 0 || x < 0 || y >= h as i64 || x >= w as i64 { 0.0 } else { mel.values[(first + y as usize) * w + x as usize] };
        let mut taps = Vec::with_capacity(h2 * w2 * 9);
        for y in 0..h2 as i64 {
            for x in 0..w2 as i64 {
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        taps.push(at(2 * y + dy, 2 * x + dx));
                    }
                }
            }
        }
        let tb = self.buffer(h2 * w2, 9)?;
        tb.write(&taps)?;
        let mut x = self.buffer(h2 * w2, c)?;
        dev.linear_bias(&tb, &self.conv_in.0, &self.conv_in.1, &x)?;
        dev.silu(&x, &x)?;
        for ((kernel, kb), (linear, lb)) in &self.halve {
            let (h4, w4) = (h2.div_ceil(2), w2 / 2);
            let (y, z) = (self.buffer(h4 * w4, c)?, self.buffer(h4 * w4, c)?);
            dev.conv2d_depthwise(&x, kernel, kb, h2, w2, 2, &y)?;
            dev.linear_bias(&y, linear, lb, &z)?;
            dev.silu(&z, &z)?;
            (x, h2, w2) = (z, h4, w4);
        }
        let merged = self.buffer(h2, w2 * c)?;
        dev.merge_rows(&x, w2, &merged)?;
        let out = self.buffer(h2, s.hidden)?;
        dev.linear_bias(&merged, &self.lin_out.0, &self.lin_out.1, &out)?;
        Ok(out)
    }

    /// One clip's features [tokens, out].
    pub fn features(&self, mel: &Mel, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        if mel.bands != s.bands || mel.frames == 0 || mel.values.len() != mel.frames * mel.bands {
            bail!("audio clip: {} frames of {} bands with {} values", mel.frames, mel.bands, mel.values.len());
        }
        let check = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let (d, inter, hd) = (s.hidden, self.intermediate, s.head_dim);
        let t = mel.frames.div_ceil(STRIDE);
        // The convolutions, a piece at a time, the last piece first: each
        // starts one token early, and that token, wrong for want of the frames
        // before it, is written over by the piece it belongs to.
        let h = self.buffer(t, d)?;
        for a in (0..t).step_by(self.piece).rev() {
            check()?;
            let first = a.saturating_sub(1);
            let last = (a + self.piece).min(t);
            let rows: Vec<i32> = (first as i32..last as i32).collect();
            dev.scatter(&self.halved(mel, first * STRIDE, (last * STRIDE).min(mel.frames))?, &rows, &h)?;
        }
        let shape = AttnShape { heads: s.heads as u32, kv_heads: s.kv_heads as u32, head_dim: hd as u32, reserved: 0 };
        let (n, y, y2) = (self.buffer(t, d)?, self.buffer(t, d)?, self.buffer(t, d)?);
        let (ab, mid) = (self.buffer(t, 2 * inter)?, self.buffer(t, inter)?);
        let (bcx, qkv) = (self.buffer(t, 3 * d)?, self.buffer(t, (s.heads + 2 * s.kv_heads) * hd)?);
        for layer in &self.layers {
            check()?;
            dev.rmsnorm(&h, &layer.operator_norm, s.norm_eps, None, &n)?;
            match &layer.op {
                Op::Conv { in_proj, kernel, out_proj } => {
                    dev.linear(&n, in_proj, &bcx)?;
                    dev.conv_gate(&bcx, kernel, &y)?;
                    dev.linear(&y, out_proj, &y2)?;
                }
                Op::Attention { qkv: w, q_norm, k_norm, out_proj } => {
                    dev.linear(&n, w, &qkv)?;
                    dev.attention_prepare(&qkv, &shape, q_norm, k_norm, s.norm_eps, s.rope_theta, (hd / 2) as u32, 0)?;
                    let mask = Mask::Window(s.window as u32);
                    let mut q0 = 0;
                    while q0 < t {
                        check()?;
                        let nq = self.attention_rows.min(t - q0);
                        dev.attention(&qkv, None, &shape, &mask, q0, nq, &y)?;
                        q0 += nq;
                    }
                    dev.linear(&y, out_proj, &y2)?;
                }
            }
            dev.add(&h, &y2, &h)?;
            dev.rmsnorm(&h, &layer.ffn_norm, s.norm_eps, None, &n)?;
            dev.linear(&n, &layer.w13, &ab)?;
            dev.swiglu(&ab, &mid)?;
            dev.linear(&mid, &layer.w2, &y2)?;
            dev.add(&h, &y2, &h)?;
        }
        dev.rmsnorm(&h, &self.last_norm, s.norm_eps, None, &h)?;
        dev.layernorm(&h, &self.layer_norm.0, &self.layer_norm.1, PROJECTOR_EPS, &h)?;
        let p = self.buffer(t, self.l1.0.rows)?;
        dev.linear_bias(&h, &self.l1.0, &self.l1.1, &p)?;
        dev.gelu(&p, &p)?;
        let out = self.buffer(t, s.out)?;
        dev.linear_bias(&p, &self.l2.0, &self.l2.1, &out)?;
        Ok(out)
    }
}
