//! d1-3B's vision tower and projector (SigLIP2 with patches of 16 at the
//! picture's own shape, `modeling_siglip2.py`; `Lfm2VlMultiModalProjector`),
//! in float on the device: one tile's patches in, the trunk's embedding rows
//! for its placeholder tokens out.
//!
//! ```text
//! x = linear_bias(pixels, patch_embedding) + position_embedding resized to the tile's grid
//! per layer:
//!   x += linear_bias(attention(linear_bias(layernorm(x), [q; k; v])), out_proj)
//!   x += linear_bias(gelu_tanh(linear_bias(layernorm(x), fc1)), fc2)
//! features = linear_bias(gelu(linear_bias(merge_rows(layernorm(x), 4), linear_1)), linear_2)
//! ```
//!
//! The attention has no positions of its own: `attention_prepare_axial` with
//! every patch at (0, 0) turns by an angle of zero, which changes nothing.
//! Every patch of a tile sees every other and no patch of another tile.
//!
//! The weights are the release's own in their own precision (`vision.*`,
//! `calib/vision_pack.py`); nothing is quantized.

use crate::backend::*;
use crate::d1q::SafeTensors;
use crate::family::load::{buffer, float, on_host};
use crate::family::Frame;
use crate::model::Cancelled;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

const MERGE: usize = 2;

#[derive(Clone, Debug, PartialEq)]
pub struct TowerSpec {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub eps: f32,
    pub patch_dim: usize,
    /// The learned position table is `side` x `side`.
    pub side: usize,
    pub projector: usize,
    /// The trunk's width.
    pub out: usize,
}

impl TowerSpec {
    /// From the release's `config.json`; None when it has no vision tower.
    pub fn from_config(cfg: &Value) -> Result<Option<TowerSpec>> {
        let v = &cfg["vision_config"];
        if !v.is_object() {
            return Ok(None);
        }
        let n = |o: &Value, key: &str| -> Result<usize> { o[key].as_u64().filter(|x| *x > 0).map(|x| x as usize).ok_or_else(|| anyhow!("config.json: the vision tower's {key} is missing")) };
        let is = |o: &Value, key: &str, want: Value| -> Result<()> { if o[key] == want { Ok(()) } else { bail!("config.json: {key} {} is not supported ({want} only)", o[key]) } };
        is(v, "model_type", "siglip2_vision_model".into())?;
        is(v, "hidden_act", "gelu_pytorch_tanh".into())?;
        is(v, "vision_use_head", false.into())?;
        is(cfg, "projector_hidden_act", "gelu".into())?;
        is(cfg, "projector_bias", true.into())?;
        is(cfg, "projector_use_layernorm", false.into())?;
        is(cfg, "downsample_factor", MERGE.into())?;
        is(v, "patch_size", 16.into())?;
        let (hidden, heads, table) = (n(v, "hidden_size")?, n(v, "num_attention_heads")?, n(v, "num_patches")?);
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 {
            bail!("config.json: {heads} vision heads in a width of {hidden}");
        }
        let side = table.isqrt();
        if side * side != table {
            bail!("config.json: {table} vision positions are not a square");
        }
        Ok(Some(TowerSpec {
            depth: n(v, "num_hidden_layers")?,
            hidden,
            intermediate: n(v, "intermediate_size")?,
            heads,
            eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            patch_dim: n(v, "num_channels")? * 16 * 16,
            side,
            projector: n(cfg, "projector_hidden_size")?,
            out: n(&cfg["text_config"], "hidden_size")?,
        }))
    }

    /// What a backend must list to run the tower at the stage level.
    pub fn needs() -> Features {
        Features { level: 3, ops: OP_ADD | OP_LINEAR_BIAS | OP_SCATTER | OP_LAYERNORM | OP_GELU | OP_GELU_TANH | OP_MERGE_ROWS | OP_ATTENTION_AXIAL, block_kinds: 0, flags: 0 }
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
    dev: Device,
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

/// Per position of an axis of `size`: the first table row it reads and the weights from there on (torch's antialiased
/// bilinear `interpolate`, corners not aligned: a triangle as wide as the reduction).
fn taps(side: usize, size: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = side as f64 / size as f64;
    let reach = scale.max(1.0);
    (0..size)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let first = ((centre - reach + 0.5) as i64).max(0) as usize;
            let last = ((centre + reach + 0.5) as usize).min(side);
            let w: Vec<f64> = (first..last).map(|x| (1.0 - ((x as f64 + 0.5 - centre) / reach).abs()).max(0.0)).collect();
            let sum: f64 = w.iter().sum();
            (first, w.iter().map(|v| (v / sum) as f32).collect())
        })
        .collect()
}

impl Tower {
    /// A vision file's tower by itself, without the model it is for: the file carries the release's `config.json`.
    pub fn open(dev: &Device, path: &std::path::Path) -> Result<Tower> {
        let st = SafeTensors::open(path)?;
        let manifest: Value = serde_json::from_str(st.metadata.get("manifest").ok_or_else(|| anyhow!("the file has no manifest"))?)?;
        Tower::load(dev, &st, TowerSpec::from_config(&manifest["arch"])?.ok_or_else(|| anyhow!("the file's `arch` has no vision tower"))?)
    }

    /// Upload the vision section of `st`.
    pub fn load(dev: &Device, st: &SafeTensors, spec: TowerSpec) -> Result<Tower> {
        dev.require(&TowerSpec::needs(), "the vision tower")?;
        let caps = dev.caps()?;
        if caps.flags & CAP_STAGES == 0 {
            bail!("backend `{}` has no stage level, which the vision tower is driven at", dev.name());
        }
        const FIRST: &str = "vision_tower.vision_model.embeddings.patch_embedding.weight";
        let first = st.entries.keys().find(|k| k.starts_with("vision.") && k.ends_with(FIRST)).ok_or_else(|| anyhow!("no `vision.*{FIRST}` in the file"))?;
        let root = first.trim_end_matches(FIRST).to_string();
        // the weights and the biases of `names`, stacked
        let affine = |names: &[String], rows: usize, cols: usize| -> Result<Affine> {
            let of = |what: &str| -> Vec<String> { names.iter().map(|n| format!("{root}{n}.{what}")).collect() };
            Ok(Affine(float(dev, st, &of("weight"), rows, cols)?, float(dev, st, &of("bias"), 1, rows)?))
        };
        let norm = |name: String| -> Result<Affine> {
            Ok(Affine(float(dev, st, &[format!("{root}{name}.weight")], 1, spec.hidden)?, float(dev, st, &[format!("{root}{name}.bias")], 1, spec.hidden)?))
        };
        let model = "vision_tower.vision_model";
        let (d, inter) = (spec.hidden, spec.intermediate);
        let layers = (0..spec.depth)
            .map(|i| {
                let l = |s: &str| format!("{model}.encoder.layers.{i}.{s}");
                Ok(Layer {
                    norm1: norm(l("layer_norm1"))?,
                    qkv: affine(&["q", "k", "v"].map(|p| l(&format!("self_attn.{p}_proj"))), 3 * d, d)?,
                    proj: affine(&[l("self_attn.out_proj")], d, d)?,
                    norm2: norm(l("layer_norm2"))?,
                    fc1: affine(&[l("mlp.fc1")], inter, d)?,
                    fc2: affine(&[l("mlp.fc2")], d, inter)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if st.entries.keys().any(|k| k.contains(&format!("{model}.encoder.layers.{}.", spec.depth))) {
            bail!("the file's tower has more than the {} layers its config names", spec.depth);
        }
        let positions = on_host(st, &format!("{root}{model}.embeddings.position_embedding.weight"))?;
        if positions.len() != spec.side * spec.side * d {
            bail!("the position table has {} values, expected {} x {d}", positions.len(), spec.side * spec.side);
        }
        let tower = Tower {
            dev: dev.clone(),
            patch: affine(&[format!("{model}.embeddings.patch_embedding")], d, spec.patch_dim)?,
            positions,
            layers,
            norm: norm(format!("{model}.post_layernorm"))?,
            fc1: affine(&["multi_modal_projector.linear_1".into()], spec.projector, d * MERGE * MERGE)?,
            fc2: affine(&["multi_modal_projector.linear_2".into()], spec.out, spec.projector)?,
            attention_rows: if caps.attention_query_rows > 0 { caps.attention_query_rows as usize } else { usize::MAX },
            spec,
        };
        dev.sync().context("uploading the vision tower")?;
        Ok(tower)
    }

    /// The position table resized to a tile's grid, one row a patch.
    fn position_rows(&self, grid: &Grid) -> Vec<f32> {
        let (d, side) = (self.spec.hidden, self.spec.side);
        let (across, down) = (taps(side, grid.width as usize), taps(side, grid.height as usize));
        // each table row resized to the grid's width, then the columns to its height
        let mut wide = vec![0f32; side * across.len() * d];
        for (at, out) in wide.chunks_exact_mut(d).enumerate() {
            let (r, (first, w)) = (at / across.len(), &across[at % across.len()]);
            for (k, w) in w.iter().enumerate() {
                out.iter_mut().zip(&self.positions[(r * side + first + k) * d..]).for_each(|(o, p)| *o += w * p);
            }
        }
        let (ys, xs) = grid.positions();
        let mut rows = vec![0f32; ys.len() * d];
        for ((out, y), x) in rows.chunks_exact_mut(d).zip(&ys).zip(&xs) {
            let (first, w) = &down[*y as usize];
            for (k, w) in w.iter().enumerate() {
                out.iter_mut().zip(&wide[((first + k) * across.len() + *x as usize) * d..]).for_each(|(o, p)| *o += w * p);
            }
        }
        rows
    }

    /// One tile's features, [patches / 4, out].
    fn frame(&self, frame: &Frame, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let (dev, s) = (&self.dev, &self.spec);
        let (d, t) = (s.hidden, frame.grid_h * frame.grid_w);
        if t == 0 || frame.grid_h % MERGE != 0 || frame.grid_w % MERGE != 0 || frame.pixels.len() != t * s.patch_dim {
            bail!("vision frame: a {} x {} grid with {} values", frame.grid_h, frame.grid_w, frame.pixels.len());
        }
        let check = || -> Result<()> { if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { Err(Cancelled.into()) } else { Ok(()) } };
        let new = |rows: usize, cols: usize| buffer(dev, rows, cols);
        let grid = Grid { height: frame.grid_h as u32, width: frame.grid_w as u32, merge: MERGE as u32, reserved: 0 };
        let shape = AttnShape { heads: s.heads as u32, kv_heads: s.heads as u32, head_dim: (d / s.heads) as u32, reserved: 0 };
        let nowhere = vec![0i32; t];
        // the set mask with the whole tile as its state: every patch sees every patch
        let mask = Mask::Set { state_len: t, group: &nowhere };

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
            dev.layernorm(&h, &l.norm1.0, &l.norm1.1, s.eps, &n)?;
            dev.linear_bias(&n, &l.qkv.0, &l.qkv.1, &qkv)?;
            dev.attention_prepare_axial(&qkv, &shape, None, None, 0.0, 10000.0, &nowhere, &nowhere)?;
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
            dev.layernorm(&h, &l.norm2.0, &l.norm2.1, s.eps, &n)?;
            dev.linear_bias(&n, &l.fc1.0, &l.fc1.1, &mid)?;
            dev.gelu_tanh(&mid, &mid)?;
            dev.linear_bias(&mid, &l.fc2.0, &l.fc2.1, &y)?;
            dev.add(&h, &y, &h)?;
        }
        let block = MERGE * MERGE;
        dev.layernorm(&h, &self.norm.0, &self.norm.1, s.eps, &h)?;
        let (merged, wide, out) = (new(t / block, d * block)?, new(t / block, s.projector)?, new(t / block, s.out)?);
        dev.merge_rows(&h, block, &merged)?;
        dev.linear_bias(&merged, &self.fc1.0, &self.fc1.1, &wide)?;
        dev.gelu(&wide, &wide)?;
        dev.linear_bias(&wide, &self.fc2.0, &self.fc2.1, &out)?;
        Ok(out)
    }

    /// Every tile of a request's pictures, in order: the features [tokens, out] that replace their placeholders.
    pub fn features<'a>(&self, frames: impl Iterator<Item = &'a Frame> + Clone, cancel: Option<&AtomicBool>) -> Result<Buffer> {
        let all = buffer(&self.dev, frames.clone().map(|f| f.grid_h * f.grid_w / (MERGE * MERGE)).sum(), self.spec.out)?;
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

    #[test]
    fn only_the_tower_that_is_here_is_read() {
        let config = json!({"vision_config": {"model_type": "siglip2_vision_model", "hidden_act": "gelu_pytorch_tanh", "vision_use_head": false, "patch_size": 16, "num_channels": 3,
            "hidden_size": 64, "num_attention_heads": 4, "num_patches": 256, "num_hidden_layers": 2, "intermediate_size": 128, "layer_norm_eps": 1e-6},
            "projector_hidden_act": "gelu", "projector_bias": true, "projector_use_layernorm": false, "downsample_factor": 2, "projector_hidden_size": 32, "text_config": {"hidden_size": 48}});
        let s = TowerSpec::from_config(&config).unwrap().unwrap();
        assert_eq!((s.side, s.patch_dim, s.projector, s.out), (16, 768, 32, 48));
        assert_eq!(TowerSpec::from_config(&json!({})).unwrap(), None);
        for (k, v) in [("projector_use_layernorm", json!(true)), ("downsample_factor", json!(3)), ("projector_hidden_act", json!("silu"))] {
            let mut c = config.clone();
            c[k] = v;
            assert!(TowerSpec::from_config(&c).unwrap_err().to_string().contains(k));
        }
    }

    #[test]
    fn positions_are_resized_as_torch_does() {
        // widened: two neighbours; at the edge one
        let up = taps(16, 32);
        assert_eq!((up[0].0, up[0].1.iter().filter(|w| **w > 0.0).count()), (0, 1));
        assert_eq!(up[1], (0, vec![0.75, 0.25]));
        // narrowed: a triangle over the reduction
        let down = taps(16, 8);
        assert_eq!(down[1].1.iter().map(|w| (w * 8.0).round()).collect::<Vec<_>>(), [1.0, 3.0, 3.0, 1.0]);
        assert!(taps(16, 11).iter().chain(&taps(16, 2)).all(|(f, w)| f + w.len() <= 16 && (w.iter().sum::<f32>() - 1.0).abs() < 1e-6));
    }
}
