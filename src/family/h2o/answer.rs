//! From the labels' logits to the served probabilities, as the release's shim
//! forms them (`format_answer`, `average_reads`, `calhead_head.py`,
//! `commit_noul`, `abstain_answer`), in float64 as there:
//!
//! 1. the softmax over the question's labels, at its type's temperature;
//! 2. a second read's answer averaged in, when there was one;
//! 3. the calibration head (choice and yes/no): the answer's own temperature,
//!    from how sure it is and from the residual stream at four depths;
//! 4. the yes/no floor; the "I don't know" rule.
//!
//! A yes/no answer is held as [yes, no]: its options come with the positive
//! one first.

use super::super::qwen35;
use super::settings::{Rules, HEAD_OPTIONS};
use crate::contract::Question;
use crate::d1q::SafeTensors;
use anyhow::{anyhow, bail, Result};
use serde_json::Value;

/// `FLOOR`: the least probability of an option before the temperature.
const FLOOR: f64 = 1e-12;
const TINY: f64 = 1e-300;
/// Output features the head reads: 8 of the answer, 4 of its second read.
pub const FEATURES: usize = 12;

/// `IDK_LABELS`
const IDK: [&str; 11] = ["i don't know", "i do not know", "don't know", "do not know", "dont know", "idk", "not sure", "i'm not sure", "i am not sure", "unsure", "no idea"];

fn normalise(v: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut v: Vec<f64> = v.into_iter().collect();
    let total: f64 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= total);
    v
}

fn argmax(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

/// `probabilities`: softmax(log p / t).
fn softmax(logs: &[f64], t: f64) -> Vec<f64> {
    let m = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max) / t;
    normalise(logs.iter().map(|x| (x / t - m).exp()))
}

/// The labels' log-probabilities from their logits (`letter_logprobs`, `wide_logprobs`).
fn label_logs(logits: &[f32]) -> Result<Vec<f64>> {
    Ok(qwen35::softmax(logits, 1.0)?.into_iter().map(|p| p.max(FLOOR).ln()).collect())
}

/// One read as an answer: per option, or [yes, no] for a yes/no question of any number of options.
fn read(logits: &[f32], t: f64, noul: bool) -> Result<Vec<f64>> {
    let p = softmax(&label_logs(logits)?, t);
    Ok(if noul { vec![p[0], 1.0 - p[0]] } else { p })
}

/// `average_reads`. The mean goes through a logarithm and a softmax over the
/// options again, which for a yes/no question of two options changes nothing;
/// with `n` options every one but yes gets no's log-probability.
fn average(first: &[f64], again: &[f64], noul: bool, options: usize) -> Vec<f64> {
    let mean: Vec<f64> = first.iter().zip(again).map(|(a, b)| (a + b) / 2.0).collect();
    if !noul {
        return softmax(&mean.iter().map(|p| p.max(TINY).ln()).collect::<Vec<_>>(), 1.0);
    }
    let mut logs = vec![(1.0 - mean[0]).max(TINY).ln(); options];
    logs[0] = mean[0].max(TINY).ln();
    let yes = softmax(&logs, 1.0)[0];
    vec![yes, 1.0 - yes]
}

/// `to_t1`: a probability vector formed at temperature `t`, back at 1.
fn at_one(p: &[f64], t: f64) -> Vec<f64> {
    normalise(p.iter().map(|x| x.max(TINY).powf(t)))
}

/// `features`, the ones the head reads (`FEATURE_INDEX`).
fn features(p1: &[f64], noul: bool, input_tokens: usize, t: f64, reads: Option<(&[f64], &[f64])>, pictures: bool) -> [f64; FEATURES] {
    let k = (p1.len() as f64).ln();
    let top = argmax(p1);
    let mut sorted = p1.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let entropy = -p1.iter().map(|x| x * x.max(TINY).ln()).sum::<f64>();
    let mut x = [sorted[0].max(TINY).ln(), sorted[0] - sorted[1], entropy, entropy / k, k, (noul && !pictures) as u8 as f64, pictures as u8 as f64, (input_tokens as f64).ln_1p(), 0.0, 0.0, 0.0, 0.0];
    if let Some((a, b)) = reads {
        let (a, b) = (at_one(a, t), at_one(b, t));
        x[8] = (a[top] - b[top]).abs();
        x[9] = 0.5 * a.iter().zip(&b).map(|(u, v)| (u - v).abs()).sum::<f64>();
        x[10] = (argmax(&a) != argmax(&b)) as u8 as f64;
        x[11] = 1.0;
    }
    x
}

/// A float32 value at half precision, halves to even: how the release's engine hands the residual stream over.
fn half(x: f32) -> f32 {
    let a = x.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    let e = ((a.to_bits() >> 23) as i32 - 127).max(-14) - 10;
    let unit = 2f32.powi(e);
    (x / unit).round_ties_even() * unit
}

/// The calibration head "Y_FR": the residual stream, standardised and
/// projected, beside the features, through one linear layer.
#[derive(Debug, Clone)]
pub struct Head {
    /// The depths the residual stream is taken at: after this many layers.
    pub layers: Vec<usize>,
    /// Per depth-and-channel, `[layers * hidden]`.
    mu: Vec<f32>,
    sd: Vec<f32>,
    mean: Vec<f64>,
    /// `[components, layers * hidden]`
    components: Vec<f64>,
    base_mu: Vec<f64>,
    base_sd: Vec<f64>,
    base: Vec<f64>,
    low: f64,
    high: f64,
}

impl Head {
    /// From the container's `float.calhead.*` and the manifest's `arch.h2o.calhead`.
    pub fn load(st: &SafeTensors, spec: &Value, hidden: usize, depth: usize) -> Result<Head> {
        let layers: Vec<usize> = spec["layers"].as_array().ok_or_else(|| anyhow!("arch.h2o.calhead.layers missing"))?.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect();
        let number = |k: &str| spec[k].as_f64().ok_or_else(|| anyhow!("arch.h2o.calhead.{k} missing"));
        let double = |k: &str| -> Result<Vec<f64>> {
            Ok(st.bytes(&format!("float.calhead.{k}"), "F64")?.0.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let h = Head {
            mu: st.f32("float.calhead.pca_mu")?,
            sd: st.f32("float.calhead.pca_sd")?,
            mean: double("pca_mean")?,
            components: double("pca_comp")?,
            base_mu: double("base_mu")?,
            base_sd: double("base_sd")?,
            base: double("base_th")?,
            low: number("zlo")?,
            high: number("zhi")?,
            layers,
        };
        h.check(hidden, depth)?;
        Ok(h)
    }

    fn check(&self, hidden: usize, depth: usize) -> Result<()> {
        let width = self.layers.len() * hidden;
        if self.layers.is_empty() || !self.layers.windows(2).all(|w| w[0] < w[1]) || self.layers[0] == 0 || self.layers[self.layers.len() - 1] > depth {
            bail!("the calibration head reads after layers {:?} of a model with {depth}", self.layers);
        }
        let d = self.base_mu.len().saturating_sub(FEATURES);
        if d == 0 || self.base_sd.len() != FEATURES + d || self.base.len() != 1 + FEATURES + d || self.components.len() != d * width || [self.mu.len(), self.sd.len(), self.mean.len()] != [width; 3] {
            bail!("the calibration head's tensors do not fit a residual stream of {width} values");
        }
        Ok(())
    }

    /// `YFR.z`: the logarithm of the exponent the answer is raised to.
    fn z(&self, x: &[f64; FEATURES], residual: &[f32]) -> f64 {
        let centred: Vec<f64> = residual.iter().zip(&self.mu).zip(&self.sd).zip(&self.mean).map(|(((r, m), s), c)| ((half(*r) - m) / s) as f64 - c).collect();
        let projected = self.components.chunks(centred.len()).map(|row| row.iter().zip(&centred).map(|(a, b)| a * b).sum::<f64>());
        let inputs = x.iter().copied().chain(projected);
        let sum: f64 = inputs.zip(&self.base_mu).zip(&self.base_sd).zip(&self.base[1..]).map(|(((v, m), s), t)| (v - m) / s * t).sum();
        (self.base[0] + sum).clamp(self.low, self.high)
    }

    fn apply(&self, p1: &[f64], x: &[f64; FEATURES], residual: &[f32]) -> Vec<f64> {
        let beta = self.z(x, residual).exp();
        normalise(p1.iter().map(|v| v.max(TINY).powf(beta)))
    }
}

/// `commit_noul`: a yes/no probability less sure than the floor, moved to the floor on its own side.
fn commit(yes: f64, floor: f64) -> f64 {
    if yes.max(1.0 - yes) >= floor {
        yes
    } else if yes >= 0.5 {
        floor
    } else {
        1.0 - floor
    }
}

/// `idk_option`: the one option that says "I don't know", if exactly one does.
fn idk_option(options: &[(String, Option<String>)]) -> Option<usize> {
    let says = |s: &str| {
        let s = s.replace('\u{2019}', "'").to_lowercase();
        let words: Vec<&str> = s.split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)).filter(|w| !w.is_empty()).collect();
        IDK.contains(&words.join(" ").trim_matches(|c| " .!?\"'()[]".contains(c)))
    };
    let mut hits = options.iter().enumerate().filter(|(_, (name, text))| says(text.as_deref().unwrap_or("")) || says(name)).map(|(i, _)| i);
    hits.next().filter(|_| hits.next().is_none())
}

/// `abstain_answer`: when no real option reaches `below` among the real ones, "I don't know" gets `below`.
fn abstain(p: Vec<f64>, idk: usize, below: f64) -> Vec<f64> {
    let total: f64 = p.iter().enumerate().filter(|(i, _)| *i != idk).map(|(_, v)| v).sum();
    let share = |v: f64| if total > 0.0 { v / total } else { 1.0 / (p.len() - 1) as f64 };
    let top = p.iter().enumerate().filter(|(i, _)| *i != idk).map(|(_, v)| share(*v)).fold(0.0, f64::max);
    if top >= below {
        return p;
    }
    p.iter().enumerate().map(|(i, v)| if i == idk { below } else { (1.0 - below) * share(*v) }).collect()
}

/// What a question's answer is formed with, beside its reads.
pub struct Rule<'a> {
    pub question: &'a Question,
    /// Its type's temperature for its number of options.
    pub t: f64,
    /// The request's tokens as the release counts them.
    pub input_tokens: usize,
    pub mode: Rules,
    pub head: &'a Head,
    pub noul_floor: f64,
    pub idk_below: f64,
    /// For a request with pictures, how sure an answer must be not to be read again.
    pub pictures: Option<f64>,
}

impl Rule<'_> {
    /// The served probabilities: per option, or [yes, no]. `first` is the
    /// labels' logits and the residual stream of the first read; `again` runs
    /// the second read (`None` when the request has none for this question),
    /// and is called only when the first answer is unsure.
    pub fn answer(&self, logits: &[f32], residual: &[f32], again: impl FnOnce() -> Result<Option<Vec<f32>>>) -> Result<Vec<f64>> {
        let (q, t) = (self.question, self.t);
        let noul = matches!(q, Question::Noul { .. });
        let first = read(logits, t, noul)?;
        let score = matches!(q, Question::Score { .. });
        // every kind of question about pictures is read again, and never a score about text
        let below = self.pictures.unwrap_or(if score { 0.0 } else { self.mode.reread_below });
        let unsure = first.iter().copied().fold(0.0, f64::max) < below;
        let second = if unsure { again()?.map(|l| read(&l, t, noul)).transpose()? } else { None };
        let mut p = match &second {
            Some(b) => average(&first, b, noul, if self.pictures.is_some() { 2 } else { logits.len() }),
            None => first.clone(),
        };
        if score {
            return Ok(p);
        }
        if p.len() >= 2 && logits.len() <= HEAD_OPTIONS {
            let p1 = at_one(&p, t);
            let x = features(&p1, noul, self.input_tokens, t, second.as_deref().map(|b| (first.as_slice(), b)), self.pictures.is_some());
            p = self.head.apply(&p1, &x, residual);
        }
        if noul {
            let yes = if self.mode.floor { commit(p[0], self.noul_floor) } else { p[0] };
            return Ok(vec![yes, 1.0 - yes]);
        }
        Ok(match q {
            Question::Choice { criteria, .. } if self.mode.idk && p.len() > 1 => match idk_option(criteria) {
                Some(i) => abstain(p, i, self.idk_below),
                None => p,
            },
            _ => p,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_rounds_as_numpy_does() {
        // numpy: float(np.float16(np.float32(x)))
        for (x, want) in [(0.0f32, 0.0f32), (1.0, 1.0), (0.1, 0.0999755859375), (-3.25117, -3.251953125), (2049.0, 2048.0), (2051.0, 2052.0), (65519.0, 65504.0), (65520.0, f32::INFINITY), (6e-8, 5.960464477539063e-8), (2e-8, 0.0), (1e-5, 1.0013580322265625e-5)] {
            assert_eq!(half(x), want, "{x}");
        }
    }

    #[test]
    fn the_floor_never_changes_a_side() {
        assert_eq!([0.9, 0.6, 0.5, 0.49, 0.1].map(|p| commit(p, 0.801)), [0.9, 0.801, 0.801, 1.0 - 0.801, 0.1]);
        assert_eq!(commit(0.6, 0.0), 0.6);
    }

    #[test]
    fn i_dont_know() {
        let o = |v: &[(&str, &str)]| idk_option(&v.iter().map(|(n, t)| (n.to_string(), Some(t.to_string()))).collect::<Vec<_>>());
        assert_eq!(o(&[("a", "yes"), ("b", " I  Don\u{2019}t know. ")]), Some(1));
        assert_eq!(o(&[("IDK", "cannot say"), ("b", "no")]), Some(0));
        assert_eq!(o(&[("idk", "x"), ("b", "not sure")]), None);
        assert_eq!(o(&[("a", "unknown"), ("b", "no")]), None);
        assert_eq!(abstain(vec![0.85, 0.05, 0.1], 2, 0.8), [0.85, 0.05, 0.1]);
        let p = abstain(vec![0.3, 0.1, 0.6], 2, 0.8);
        assert!((p[0] - 0.15).abs() < 1e-12 && (p[1] - 0.05).abs() < 1e-12 && p[2] == 0.8);
        assert_eq!(abstain(vec![0.0, 0.0, 1.0], 2, 0.8)[0], 0.09999999999999998);
    }

    /// Answers of the release's own shim over made-up reads
    /// (`calib/h2o/answer_cases.py`): every type and mode, second reads, the
    /// calibration head with a small one of its form, the floor, "I don't know", and pictures.
    #[test]
    fn the_answers_are_the_releases() {
        let cases: Value = serde_json::from_str(include_str!("answer_cases.json")).unwrap();
        let doubles = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>();
        let floats = |v: &Value| doubles(v).into_iter().map(|x| x as f32).collect::<Vec<_>>();
        let h = &cases["head"];
        let head = Head {
            layers: vec![1, 2],
            mu: floats(&h["pca_mu"]),
            sd: floats(&h["pca_sd"]),
            mean: doubles(&h["pca_mean"]),
            components: doubles(&h["pca_comp"]),
            base_mu: doubles(&h["base_mu"]),
            base_sd: doubles(&h["base_sd"]),
            base: doubles(&h["base_th"]),
            low: h["zlo"].as_f64().unwrap(),
            high: h["zhi"].as_f64().unwrap(),
        };
        head.check(4, 2).unwrap();
        let set = super::super::settings::Settings::for_tests();
        let (mut twice, mut n) = (0, 0);
        for c in cases["cases"].as_array().unwrap() {
            let (mode, _, pictures, asked) = super::super::prompt::parse(&c["request"], 255).unwrap();
            let q = &asked[0];
            let k = q.options.len();
            let rule = Rule {
                question: &q.question,
                t: match q.question {
                    _ if !pictures.is_empty() => set.pictures.as_ref().unwrap().temperature.at(k),
                    Question::Noul { .. } => set.noul.at(k),
                    Question::Score { .. } => set.score.at(k),
                    _ => set.choice.at(k),
                },
                input_tokens: c["input_tokens"].as_u64().unwrap() as usize,
                mode: mode.rules(),
                head: &head,
                noul_floor: set.noul_floor,
                idk_below: set.idk_below,
                pictures: set.pictures.as_ref().filter(|_| !pictures.is_empty()).map(|p| p.reread_below),
            };
            let reads = c["reads"].as_array().unwrap();
            let mut ran = 1;
            let again = || {
                ran = 2;
                assert_eq!(reads.len(), 2, "the release did not read this one twice: {}", c["request"]);
                Ok(Some(floats(&reads[1])))
            };
            let got = rule.answer(&floats(&reads[0]), &floats(&c["residual"]), again).unwrap();
            let want = doubles(&c["answer"]);
            assert_eq!((got.len(), ran), (want.len(), reads.len()), "{}", c["request"]);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-9, "{got:?}, the release {want:?}: {}", c["request"]);
            }
            twice += ran - 1;
            n += 1;
        }
        assert!(n >= 100 && twice >= 20, "{n} cases, {twice} read twice");
    }
}
