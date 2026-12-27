//! The release's localization heads (`model.ScalarHead`): a box's four edges
//! and a time span's two ends, each a number of 0..1 read from the hidden
//! state at a marker token of its own, and one number over all of a
//! question's markers that says how sure the answer is.
//!
//! They are a few hundred thousand multiplications a question, in float32 as
//! in the release, and run on the host. Their weights are part of the vision
//! file (`calib/vision_pack.py`): no question reads them without a picture
//! or a video.

use crate::d1q::SafeTensors;
use anyhow::{anyhow, bail, Result};

/// `norm`, `in_proj`, SiLU, `out_proj`: one value for every `slots` hidden states.
struct Scalar {
    slots: usize,
    norm: [Vec<f32>; 2],
    inner: [Vec<f32>; 2],
    outer: [Vec<f32>; 2],
}

const EPS: f32 = 1e-5; // torch's LayerNorm

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Scalar {
    fn load(st: &SafeTensors, name: &str, slots: usize, hidden: usize) -> Result<Scalar> {
        let key = st.entries.keys().find(|k| k.starts_with("vision.") && k.ends_with(&format!(".{name}.norm.weight"))).ok_or_else(|| {
            anyhow!("the vision file has no `{name}`, which this model's box and time questions are read by: write it again with calib/vision_pack.py")
        })?;
        let root = key.trim_end_matches("norm.weight");
        let pair = |part: &str| -> Result<[Vec<f32>; 2]> { Ok([values(st, &format!("{root}{part}.weight"))?, values(st, &format!("{root}{part}.bias"))?]) };
        let s = Scalar { slots, norm: pair("norm")?, inner: pair("in_proj")?, outer: pair("out_proj")? };
        let width = s.inner[1].len();
        if s.norm.iter().any(|v| v.len() != hidden) || s.inner[0].len() != width * hidden * slots || s.outer[0].len() != width || s.outer[1].len() != 1 {
            bail!("`{name}`: its shapes are not a head over {slots} states of {hidden}");
        }
        Ok(s)
    }

    /// The sigmoid of the head's value, for each `slots` rows of `states`.
    fn read(&self, states: &[f32]) -> Vec<f64> {
        let d = self.norm[0].len();
        let normed: Vec<f32> = states.chunks(d).flat_map(|row| {
            let mean = (row.iter().map(|v| *v as f64).sum::<f64>() / d as f64) as f32;
            let var = (row.iter().map(|v| ((*v - mean) as f64).powi(2)).sum::<f64>() / d as f64) as f32;
            let scale = 1.0 / (var + EPS).sqrt();
            row.iter().zip(&self.norm[0]).zip(&self.norm[1]).map(move |((v, w), b)| (v - mean) * scale * w + b)
        }).collect();
        normed.chunks(d * self.slots).map(|x| {
            let inner: Vec<f32> = self.inner[0].chunks(x.len()).zip(&self.inner[1]).map(|(w, b)| {
                let v = dot(w, x) + b;
                v / (1.0 + (-v).exp())
            }).collect();
            let v = dot(&self.outer[0], &inner) + self.outer[1][0];
            (1.0 / (1.0 + (-v).exp())) as f64
        }).collect()
    }
}

/// A tensor's values in float32, from bfloat16 or float32.
fn values(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    match st.entry(name)?.dtype.as_str() {
        "BF16" => Ok(st.bytes(name, "BF16")?.0.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()),
        _ => st.f32(name),
    }
}

/// The four heads: a box's edges and its confidence, a span's ends and its confidence.
pub struct Heads([[Scalar; 2]; 2]);

impl Heads {
    pub fn load(st: &SafeTensors, hidden: usize) -> Result<Heads> {
        let of = |name: &str, slots: usize| -> Result<[Scalar; 2]> { Ok([Scalar::load(st, &format!("{name}_head"), 1, hidden)?, Scalar::load(st, &format!("{name}_confidence_head"), slots, hidden)?]) };
        Ok(Heads([of("bbox", 4)?, of("temporal", 2)?]))
    }

    /// The marker rows' hidden states to the edges (four) or ends (two), then the confidence.
    pub fn read(&self, states: &[f32]) -> Result<Vec<f64>> {
        let [edges, sure] = self.0.iter().find(|h| h[1].slots * h[1].norm[0].len() == states.len()).ok_or_else(|| anyhow!("{} values are not a question's marker states", states.len()))?;
        let mut out = edges.read(states);
        out.extend(sure.read(states));
        if out.iter().any(|v| !v.is_finite()) {
            bail!("non-finite localization prediction");
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_is_its_formula() {
        // two states of two values: normalised to -1, 1 (times the weight, plus the bias), joined, through one unit
        let h = Scalar { slots: 2, norm: [vec![2.0, 1.0], vec![0.5, 0.0]], inner: [vec![1.0, 0.0, 0.0, 1.0], vec![0.5]], outer: [vec![3.0], vec![-1.0]] };
        let got = h.read(&[1.0, 3.0, 5.0, 9.0]);
        let v = -1.5 + 1.0 + 0.5; // -1 * 2 + 0.5, then 1 * 1 + 0
        let want = 1.0 / (1.0 + (-(3.0 * v / (1.0 + f64::exp(-v)) - 1.0)).exp());
        assert!(got.len() == 1 && (got[0] - want).abs() < 1e-5, "{got:?} {want}");
    }
}
