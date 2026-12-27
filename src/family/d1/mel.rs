//! What d1's omni checkpoints hear: a clip's samples to the log-mel frames
//! the release's feature extractor makes
//! (`feature_extraction_lfm3_omni.py`), and the clip's place in the prompt
//! (`processing_lfm3_omni.py`).
//!
//! 16 kHz, one channel, padded on the right with silence to whole windows. A
//! frame is a Hann window of 400 samples every 160, its power spectrum
//! through 128 triangular bands spaced and normalised as Slaney's, then
//! `(max(log10, floor) + offset) / divisor`. Eight frames are one token.
//!
//! The window and the bands are float32, as the release has them; the
//! transform and the sums are float64. The release's transform is float32,
//! so a band that holds nothing but the transform's own rounding (beside a
//! pure tone, some 1e-13 of its power) differs from it; bands with sound in
//! them agree.

use crate::family::{Kind, Mel, Visual};
use crate::media::sound::Sound;
use anyhow::{bail, Result};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Extractor {
    pub rate: u32,
    pub window: usize,
    pub hop: usize,
    pub bands: usize,
    /// Mel frames a token.
    pub stride: usize,
    floor: f64,
    offset: f64,
    divisor: f64,
    hann: Vec<f32>,
    /// Per band, its first frequency bin and its weights from there.
    filters: Vec<(usize, Vec<f32>)>,
    fourier: Fourier,
    pub token: String,
    pub token_id: u32,
    /// What stands before and after a clip's tokens.
    pub markers: (String, String),
}

impl Extractor {
    /// From the architecture and the release's `processor_config.json`. None
    /// when the architecture has no audio encoder.
    pub fn from_config(arch: &Value, processor: Option<&Value>) -> Result<Option<Extractor>> {
        let ec = &arch["audio_encoder_config"];
        if !ec.is_object() {
            return Ok(None);
        }
        let Some(pc) = processor else {
            bail!("the release folder has no processor_config.json: the feature extractor's settings are read from it");
        };
        let fe = &pc["feature_extractor"];
        let n = |key: &str| -> Result<usize> {
            match fe[key].as_u64() {
                Some(v) if v > 0 && v <= 1 << 20 => Ok(v as usize),
                _ => bail!("feature_extractor.{key} is missing or not a positive whole number"),
            }
        };
        let f = |key: &str| -> Result<f64> { fe[key].as_f64().ok_or_else(|| anyhow::anyhow!("feature_extractor.{key} is missing")) };
        let (rate, window, hop, bands) = (n("sampling_rate")?, n("n_fft")?, n("hop_length")?, n("feature_size")?);
        if n("win_length")? != window {
            bail!("feature_extractor.win_length differs from n_fft: gds reproduces a window as long as the transform only");
        }
        if ec["num_mel_bins"].as_u64() != Some(bands as u64) {
            bail!("feature_extractor.feature_size differs from the audio encoder's num_mel_bins");
        }
        if n("encoder_stride")? != 8 {
            bail!("feature_extractor.encoder_stride is not 8, the encoder's three convolutions of stride 2");
        }
        if fe["padding_side"].as_str().is_some_and(|s| s != "right") || fe["padding_value"].as_f64().is_some_and(|v| v != 0.0) {
            bail!("feature_extractor pads otherwise than with zeros on the right");
        }
        let text = |key: &str, default: &str| pc[key].as_str().unwrap_or(default).to_string();
        let markers = if pc["audio_markers"].as_bool() == Some(true) { (text("vision_start_token", "<|vision_start|>"), text("vision_end_token", "<|vision_end|>")) } else { Default::default() };
        let token_id = arch["audio_token_id"].as_u64().ok_or_else(|| anyhow::anyhow!("config.json: audio_token_id missing"))? as u32;
        // in float32 from the angle on, as torch.hann_window computes it: its own rounding is part of the reference
        let turn = (2.0 * std::f64::consts::PI / window as f64) as f32;
        let hann = (0..window).map(|i| (i as f32 * turn).cos() * -0.5 + 0.5).collect();
        Ok(Some(Extractor {
            rate: rate as u32,
            window,
            hop,
            bands,
            stride: 8,
            floor: f("log_floor")?,
            offset: f("normalization_offset")?,
            divisor: f("normalization_divisor")?,
            hann,
            filters: slaney_bands(rate, window, bands),
            fourier: Fourier::new(window),
            token: text("audio_token", "<|audio|>"),
            token_id,
            markers,
        }))
    }

    /// Frames of a clip of `samples` samples: whole windows, the last filled with silence.
    pub fn frames(&self, samples: usize) -> usize {
        1 + samples.saturating_sub(self.window).div_ceil(self.hop)
    }

    /// Log-mel frames [frames, bands] of samples at the extractor's rate.
    pub fn log_mel(&self, x: &[f32]) -> Mel {
        let frames = self.frames(x.len());
        let bins = self.window / 2 + 1;
        let mut values = Vec::with_capacity(frames * self.bands);
        let (mut re, mut im) = (vec![0f64; self.window], vec![0f64; self.window]);
        let (mut fr, mut fi) = (vec![0f64; self.window], vec![0f64; self.window]);
        let mut power = [vec![0f64; bins], vec![0f64; bins]];
        // two real frames are one complex transform: the first real, the second imaginary
        for pair in (0..frames).step_by(2) {
            let fill = |frame: usize, out: &mut [f64]| {
                for (i, o) in out.iter_mut().enumerate() {
                    let s = if frame < frames { x.get(frame * self.hop + i).copied().unwrap_or(0.0) } else { 0.0 };
                    *o = s as f64 * self.hann[i] as f64;
                }
            };
            fill(pair, &mut re);
            fill(pair + 1, &mut im);
            self.fourier.run(&re, &im, &mut fr, &mut fi);
            for k in 0..bins {
                let j = (self.window - k) % self.window;
                let (ar, ai) = ((fr[k] + fr[j]) / 2.0, (fi[k] - fi[j]) / 2.0);
                let (br, bi) = ((fi[k] + fi[j]) / 2.0, (fr[j] - fr[k]) / 2.0);
                power[0][k] = ar * ar + ai * ai;
                power[1][k] = br * br + bi * bi;
            }
            for p in power.iter().take(frames - pair) {
                for (first, weights) in &self.filters {
                    let sum: f64 = weights.iter().zip(&p[*first..]).map(|(w, v)| *w as f64 * v).sum();
                    values.push(((sum.log10().max(self.floor) + self.offset) / self.divisor) as f32);
                }
            }
        }
        Mel { frames, bands: self.bands, values }
    }

    /// A clip as the prompt and the encoder take it: its markup and its frames.
    pub fn clip(&self, sound: &Sound) -> (Visual, String) {
        let mel = self.log_mel(&sound.at(self.rate));
        let tokens = mel.frames.div_ceil(self.stride);
        let markup = format!("{}{}{}", self.markers.0, self.token.repeat(tokens), self.markers.1);
        (Visual { kind: Kind::Audio, frames: Vec::new(), mel: Some(mel), tokens, question: None }, markup)
    }
}

/// `count` triangular bands evenly spaced on Slaney's mel scale from 0 to
/// half the rate, each of area 1 (`transformers.audio_utils.mel_filter_bank`
/// with `norm` and `mel_scale` "slaney"): per band its first bin and its
/// weights.
fn slaney_bands(rate: usize, window: usize, count: usize) -> Vec<(usize, Vec<f32>)> {
    // linear to 1 kHz, then 27 steps to every factor of 6.4
    let step = 6.4f64.ln() / 27.0;
    let mel = |hz: f64| if hz >= 1000.0 { 15.0 + (hz / 1000.0).ln() / step } else { 3.0 * hz / 200.0 };
    let hz = |m: f64| if m >= 15.0 { 1000.0 * (step * (m - 15.0)).exp() } else { 200.0 * m / 3.0 };
    let bins = window / 2 + 1;
    let top = mel(rate as f64 / 2.0);
    let edges: Vec<f64> = (0..count + 2).map(|i| hz(top * i as f64 / (count + 1) as f64)).collect();
    let nyquist = (rate / 2) as f64;
    (0..count)
        .map(|b| {
            let (low, mid, high) = (edges[b], edges[b + 1], edges[b + 2]);
            let weights: Vec<f32> = (0..bins)
                .map(|k| {
                    let f = nyquist * k as f64 / (bins - 1) as f64;
                    (((f - low) / (mid - low)).min((high - f) / (high - mid)).max(0.0) * 2.0 / (high - low)) as f32
                })
                .collect();
            let first = weights.iter().position(|w| *w > 0.0).unwrap_or(0);
            let last = weights.iter().rposition(|w| *w > 0.0).map_or(first, |l| l + 1);
            (first, weights[first..last].to_vec())
        })
        .collect()
}

/// The discrete Fourier transform of one length, split by its prime factors.
#[derive(Clone, Debug)]
struct Fourier {
    n: usize,
    factors: Vec<usize>,
    /// exp(-2 pi i k / n)
    turn: Vec<(f64, f64)>,
}

impl Fourier {
    fn new(n: usize) -> Fourier {
        let (mut rest, mut p, mut factors) = (n, 2, Vec::new());
        while rest > 1 {
            while rest % p == 0 {
                factors.push(p);
                rest /= p;
            }
            p += 1;
        }
        let turn = (0..n).map(|k| (-2.0 * std::f64::consts::PI * k as f64 / n as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
        Fourier { n, factors, turn }
    }

    fn run(&self, re: &[f64], im: &[f64], fr: &mut [f64], fi: &mut [f64]) {
        self.split(re, im, 0, 1, fr, fi, &self.factors);
    }

    /// The transform of every `stride`-th value from `at`: one of each of its
    /// `p` interleaved parts, then the parts put together.
    #[allow(clippy::too_many_arguments)]
    fn split(&self, re: &[f64], im: &[f64], at: usize, stride: usize, fr: &mut [f64], fi: &mut [f64], factors: &[usize]) {
        let Some((p, rest)) = factors.split_first() else {
            (fr[0], fi[0]) = (re[at], im[at]);
            return;
        };
        let part = fr.len() / p;
        for q in 0..*p {
            self.split(re, im, at + q * stride, stride * p, &mut fr[q * part..(q + 1) * part], &mut fi[q * part..(q + 1) * part], rest);
        }
        // the largest factor of a window length is small: a part list on the stack for the usual ones
        let mut held = vec![(0f64, 0f64); *p];
        for k in 0..part {
            for (q, h) in held.iter_mut().enumerate() {
                *h = (fr[q * part + k], fi[q * part + k]);
            }
            for r in 0..*p {
                let (mut sr, mut si) = held[0];
                for (q, (hr, hi)) in held.iter().enumerate().skip(1) {
                    let (c, s) = self.turn[q * (k + r * part) * stride % self.n];
                    sr += hr * c - hi * s;
                    si += hr * s + hi * c;
                }
                (fr[r * part + k], fi[r * part + k]) = (sr, si);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub fn extractor() -> Extractor {
        let arch = json!({"audio_encoder_config": {"num_mel_bins": 128}, "audio_token_id": 9});
        let pc = json!({"audio_markers": true, "feature_extractor": {"sampling_rate": 16000, "n_fft": 400, "win_length": 400, "hop_length": 160,
            "feature_size": 128, "encoder_stride": 8, "log_floor": -12.0, "normalization_offset": 4.0, "normalization_divisor": 4.0,
            "padding_side": "right", "padding_value": 0.0}});
        Extractor::from_config(&arch, Some(&pc)).unwrap().unwrap()
    }

    #[test]
    fn the_transform_is_the_sum_it_stands_for() {
        for n in [1usize, 2, 15, 400, 77] {
            let x: Vec<f64> = (0..n).map(|i| ((i * i * 7 + 3) % 23) as f64 / 11.0 - 1.0).collect();
            let y: Vec<f64> = (0..n).map(|i| ((i * 5 + 1) % 17) as f64 / 8.0 - 1.0).collect();
            let (mut fr, mut fi) = (vec![0.0; n], vec![0.0; n]);
            Fourier::new(n).run(&x, &y, &mut fr, &mut fi);
            for k in 0..n {
                let (mut r, mut i) = (0.0, 0.0);
                for t in 0..n {
                    let (s, c) = (-2.0 * std::f64::consts::PI * (k * t % n) as f64 / n as f64).sin_cos();
                    r += x[t] * c - y[t] * s;
                    i += x[t] * s + y[t] * c;
                }
                assert!((fr[k] - r).abs() < 1e-10 && (fi[k] - i).abs() < 1e-10, "{n}: bin {k}");
            }
        }
    }

    #[test]
    fn clips_are_whole_windows_and_eight_frames_a_token() {
        let e = extractor();
        for (samples, frames) in [(1, 1), (400, 1), (401, 2), (560, 2), (561, 3), (16_000, 99)] {
            assert_eq!(e.frames(samples), frames, "{samples} samples");
        }
        let (v, markup) = e.clip(&Sound { samples: vec![0.0; 16_000], rate: 16_000 });
        assert_eq!((v.tokens, markup.matches("<|audio|>").count()), (13, 13));
        assert!(markup.starts_with("<|vision_start|><|audio|>") && markup.ends_with("<|audio|><|vision_end|>"));
        let mel = v.mel.unwrap();
        // silence sits on the floor: (-12 + 4) / 4
        assert_eq!((mel.frames, mel.values.len()), (99, 99 * 128));
        assert!(mel.values.iter().all(|v| *v == -2.0));
    }

    #[test]
    fn a_tone_lands_in_its_band_in_both_frames_of_a_pair() {
        let e = extractor();
        let x: Vec<f32> = (0..720).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 1000.0 / 16_000.0).sin() * 0.5).collect();
        let mel = e.log_mel(&x);
        assert_eq!(mel.frames, 3);
        let loudest = |f: usize| {
            let row = &mel.values[f * 128..(f + 1) * 128];
            (0..128).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap()
        };
        // 1 kHz is mel 15 of 45.2 up to 8 kHz, in 129 steps
        assert!((41..=43).contains(&loudest(0)), "{}", loudest(0));
        assert_eq!((loudest(1), loudest(2)), (loudest(0), loudest(0)));
    }
}
