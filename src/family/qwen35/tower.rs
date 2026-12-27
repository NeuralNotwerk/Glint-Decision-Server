//! The Qwen3.5 vision tower and its merger (`Qwen3_5VisionModel`,
//! `modeling_qwen3_5.py`), in float on the device: one frame's patches in,
//! the trunk's embedding rows for that frame's placeholder tokens out.
//!
//! ```text
//! x = linear_bias(pixels, patch_embed) + pos_embed resized to the frame's grid
//! per block:
//!   x += linear_bias(attention(prepare_axial(linear_bias(layernorm(x, norm1), qkv))), proj)
//!   x += linear_bias(gelu_tanh(linear_bias(layernorm(x, norm2), fc1)), fc2)
//! features = linear_bias(gelu(linear_bias(merge_rows(layernorm(x, merger.norm), 4), fc1)), fc2)
//! ```
//!
//! Every patch of a frame sees every other and no patch of another frame, so
//! frames are run one at a time: a picture is one, a video one per time step.
//!
//! The weights are the release's own tensors in their own precision
//! (`vision.*`, copied by `calib/vision_pack.py`); nothing is quantized.

use crate::backend::*;
use crate::d1q::SafeTensors;
use crate::family::load::{buffer, float, raw};
use crate::family::Frame;
use crate::model::Cancelled;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

/// The tower's layer norms, and its merger's (fixed in the model's code).
const EPS: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct TowerSpec {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub rope_theta: f64,
    pub merge: usize,
    pub patch_dim: usize,
    /// The learned position table is `side` x `side`.
    pub side: usize,
    /// The trunk's width.
    pub out: usize,
}

impl TowerSpec {
    /// From a release's `vision_config`.
    pub fn from_config(v: &Value) -> Result<TowerSpec> {
        let n = |key: &str| -> Result<usize> { v[key].as_u64().filter(|x| *x > 0).map(|x| x as usize).ok_or_else(|| anyhow!("vision_config: {key} missing")) };
        if v["hidden_act"].as_str() != Some("gelu_pytorch_tanh") {
            bail!("vision_config: hidden_act {} is not supported (gelu_pytorch_tanh only)", v["hidden_act"]);
        }
        if v["deepstack_visual_indexes"].as_array().is_some_and(|a| !a.is_empty()) {
            bail!("vision_config: deepstack features are not supported");
        }
        let rope = &v["rope_parameters"];
        if !matches!(rope["rope_type"].as_str(), None | Some("axial" | "default")) {
            bail!("vision_config: rope_type {} is not supported", rope["rope_type"]);
        }
        let (patch, merge, temporal) = (n("patch_size")?, n("spatial_merge_size")?, n("temporal_patch_size")?);
        if (patch, merge, temporal, n("in_channels")?) != (16, 2, 2, 3) {
            bail!("vision_config: patches of {patch}, merged {merge} x {merge}, {temporal} frames a time step: gds reproduces the 16, 2, 2 processor only");
        }
        let (hidden, heads, table) = (n("hidden_size")?, n("num_heads")?, n("num_position_embeddings")?);
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 {
            bail!("vision_config: {heads} heads in a width of {hidden}");
        }
        let side = table.isqrt();
        if side * side != table {
            bail!("vision_config: {table} position embeddings are not a square");
        }
        Ok(TowerSpec {
            depth: n("depth")?,
            hidden,
            intermediate: n("intermediate_size")?,
            heads,
            rope_theta: rope["rope_theta"].as_f64().unwrap_or(10000.0),
            merge,
            patch_dim: 3 * temporal * patch * patch,
            side,
            out: n("out_hidden_size")?,
        })
    }

    /// What a backend must list to run the tower at the stage level.
    pub fn needs() -> Features {
        Features {
            level: 3,
            ops: OP_ADD | OP_LINEAR_BIAS | OP_SCATTER | OP_LAYERNORM | OP_GELU | OP_GELU_TANH | OP_MERGE_ROWS | OP_ATTENTION_AXIAL,
            block_kinds: 0,
            flags: 0,
        }
    }
}

/// A weight and its bias.
struct Affine(Tensor, Tensor);

struct Layer {
    norm1: Affine,
    qkv: Affine,
    proj: Affine,
    norm2: Affine,
    fc1: Affine,
    fc2: Affine,
}

pub struct Tower {
    pub dev: Device,
    pub spec: TowerSpec,
    patch: Affine,
    /// The learned position table, [side * side, hidden].
    positions: Vec<f32>,
    layers: Vec<Layer>,
    norm: Affine,
    fc1: Affine,
    fc2: Affine,
    attention_rows: usize,
}

/// A float tensor of the file as float32.
fn on_host(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let (code, b) = raw(st, name)?;
    Ok(if code == DTYPE_F32 {
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    } else {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    })
}

/// Where position `index` of `size` falls in the table: its two neighbours and their weights
/// (`_interpolation_axis_taps_weights`: bilinear, corners aligned, in float32).
fn taps(index: i32, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
    let floor = src.floor();
    [0, 1].map(|k| ((floor as usize + k).min(side - 1), (1.0 - (src - floor - k as f32).abs()).max(0.0)))
}

impl Tower {
    /// Upload the vision section of `st`.
    pub fn load(dev: &Device, st: &SafeTensors, spec: TowerSpec) -> Result<Tower> {
        dev.require(&TowerSpec::needs(), "the vision tower")?;
        let caps = dev.caps()?;
        if caps.flags & CAP_STAGES == 0 {
            bail!("backend `{}` has no stage level, which the vision tower is driven at", dev.name());
        }
        const FIRST: &str = "visual.patch_embed.proj.weight";
        let first = st.entries.keys().find(|k| k.starts_with("vision.") && k.ends_with(FIRST)).ok_or_else(|| anyhow!("no `vision.*{FIRST}` in the file"))?;
        let root = format!("{}visual.", first.trim_end_matches(FIRST));
        let affine = |name: String, rows: usize, cols: usize| -> Result<Affine> {
            Ok(Affine(float(dev, st, &[format!("{root}{name}.weight")], rows, cols)?, float(dev, st, &[format!("{root}{name}.bias")], 1, rows)?))
        };
        let norm = |name: String| -> Result<Affine> {
            Ok(Affine(float(dev, st, &[format!("{root}{name}.weight")], 1, spec.hidden)?, float(dev, st, &[format!("{root}{name}.bias")], 1, spec.hidden)?))
        };
        let (d, inter) = (spec.hidden, spec.intermediate);
        let layers = (0..spec.depth)
            .map(|i| {
                let l = |s: &str| format!("blocks.{i}.{s}");
                Ok(Layer {
                    norm1: norm(l("norm1"))?,
                    qkv: affine(l("attn.qkv"), 3 * d, d)?,
                    proj: affine(l("attn.proj"), d, d)?,
                    norm2: norm(l("norm2"))?,
                    fc1: affine(l("mlp.linear_fc1"), inter, d)?,
                    fc2: affine(l("mlp.linear_fc2"), d, inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if st.entries.keys().any(|k| k.contains(&format!("visual.blocks.{}.", spec.depth))) {
            bail!("the file's tower has more than the {} blocks its config names", spec.depth);
        }
        let positions = on_host(st, &format!("{root}pos_embed.weight"))?;
        if positions.len() != spec.side * spec.side * d {
            bail!("{root}pos_embed.weight: {} values, expected {} x {d}", positions.len(), spec.side * spec.side);
        }
        let merged = d * spec.merge * spec.merge;
        let tower = Tower {
            dev: dev.clone(),
            patch: affine("patch_embed.proj".into(), d, spec.patch_dim)?,
            positions,
            layers,
            norm: norm("merger.norm".into())?,
            fc1: affine("merger.linear_fc1".into(), merged, merged)?,
            fc2: affine("merger.linear_fc2".into(), spec.out, merged)?,
            attention_rows: if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX },
            spec,
        };
        dev.sync().context("uploading the vision tower")?;
        Ok(tower)
    }

    /// The position table resized to a frame's grid, one row a patch.
    fn position_rows(&self, grid: &Grid) -> Vec<f32> {
        let (d, side) = (self.spec.hidden, self.spec.side);
        let (ys, xs) = grid.positions();
        let mut out = vec![0f32; ys.len() * d];
        for ((row, y), x) in out.chunks_exact_mut(d).zip(&ys).zip(&xs) {
            for (r, wy) in taps(*y, grid.height as usize, side) {
                for (c, wx) in taps(*x, grid.width as usize, side) {
                    let w = wy * wx;
                    if w != 0.0 {
                        row.iter_mut().zip(&self.positions[(r * side + c) * d..]).for_each(|(o, p)| *o += w * p);
                    }
                }
            }
        }
        out
    }

    /// One frame's features, [patches / merge^2, out].
    fn frame(&self, frame: &Frame, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        let d = s.hidden;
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
        let new = |rows: usize, cols: usize| buffer(dev, rows, cols);
        let grid = Grid { height: frame.grid_h as u32, width: frame.grid_w as u32, merge: s.merge as u32, reserved: 0 };
        let (ys, xs) = grid.positions();
        let shape = AttnShape { heads: s.heads as u32, kv_heads: s.heads as u32, head_dim: (d / s.heads) as u32, reserved: 0 };
        let everyone = vec![0i32; t];
        // every patch of the frame sees every patch: the set mask with the whole frame as its state
        let mask = Mask::Set { state_len: t, group: &everyone };

        let (h, y) = (new(t, d)?, new(t, d)?);
        {
            let px = new(t, s.patch_dim)?;
            px.write(&frame.pixels)?;
            dev.linear_bias(&px, &self.patch.0, &self.patch.1, &h)?;
        }
        y.write(&self.position_rows(&grid))?;
        dev.add(&h, &y, &h)?;
        let (n, qkv, mid) = (new(t, d)?, new(t, 3 * d)?, new(t, s.intermediate)?);
        for l in &self.layers {
            check()?;
            dev.layernorm(&h, &l.norm1.0, &l.norm1.1, EPS, &n)?;
            dev.linear_bias(&n, &l.qkv.0, &l.qkv.1, &qkv)?;
            dev.attention_prepare_axial(&qkv, &shape, None, None, 0.0, s.rope_theta, &ys, &xs)?;
            let mut q0 = 0;
            while q0 < t {
                check()?;
                let nq = self.attention_rows.min(t - q0);
                dev.attention(&qkv, None, &shape, &mask, q0, nq, &y)?;
                q0 += nq;
            }
            dev.linear_bias(&y, &l.proj.0, &l.proj.1, &n)?;
            dev.add(&h, &n, &h)?;
            check()?;
            dev.layernorm(&h, &l.norm2.0, &l.norm2.1, EPS, &n)?;
            dev.linear_bias(&n, &l.fc1.0, &l.fc1.1, &mid)?;
            dev.gelu_tanh(&mid, &mid)?;
            dev.linear_bias(&mid, &l.fc2.0, &l.fc2.1, &y)?;
            dev.add(&h, &y, &h)?;
        }
        let block = s.merge * s.merge;
        dev.layernorm(&h, &self.norm.0, &self.norm.1, EPS, &h)?;
        let (merged, wide) = (new(t / block, d * block)?, new(t / block, d * block)?);
        dev.merge_rows(&h, block, &merged)?;
        dev.linear_bias(&merged, &self.fc1.0, &self.fc1.1, &wide)?;
        dev.gelu(&wide, &wide)?;
        let out = new(t / block, s.out)?;
        dev.linear_bias(&wide, &self.fc2.0, &self.fc2.1, &out)?;
        Ok(out)
    }

    /// Every frame of a request's pictures and videos, in order: the features [tokens, out] that replace their
    /// placeholder tokens.
    pub fn features<'a>(&self, frames: impl Iterator<Item = &'a Frame> + Clone, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let block = self.spec.merge * self.spec.merge;
        let all = buffer(&self.dev, frames.clone().map(|f| f.grid_h * f.grid_w / block).sum(), self.spec.out)?;
        let mut at = 0i32;
        for frame in frames {
            let f = self.frame(frame, cancel)?;
            let rows: Vec<i32> = (at..at + f.rows as i32).collect();
            self.dev.scatter(&f, &rows, &all)?;
            at += f.rows as i32;
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub fn config() -> Value {
        json!({"depth": 2, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4, "out_hidden_size": 32, "num_position_embeddings": 2304, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3, "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []})
    }

    #[test]
    fn only_the_tower_that_is_here_is_read() {
        let s = TowerSpec::from_config(&config()).unwrap();
        assert_eq!((s.side, s.patch_dim, s.rope_theta), (48, 1536, 10000.0));
        for (k, v) in [("hidden_act", json!("silu")), ("deepstack_visual_indexes", json!([5])), ("patch_size", json!(14)), ("num_position_embeddings", json!(2300)), ("depth", json!(0))] {
            let mut c = config();
            c[k] = v;
            assert!(TowerSpec::from_config(&c).unwrap_err().to_string().contains("vision_config"), "{k}");
        }
    }

    #[test]
    fn the_position_table_is_resized_with_its_corners_kept() {
        assert_eq!(taps(0, 16, 48), [(0, 1.0), (1, 0.0)]);
        assert_eq!(taps(15, 16, 48), [(47, 1.0), (47, 0.0)]);
        assert_eq!(taps(0, 1, 48), [(0, 1.0), (1, 0.0)]);
        // 1 * 47 / 95
        let [(a, x), (b, y)] = taps(1, 96, 48);
        assert_eq!((a, b), (0, 1));
        assert!((x - 48.0 / 95.0).abs() < 1e-6 && (y - 47.0 / 95.0).abs() < 1e-6);
    }
}
