//! From the logits at an answer slot to the answer the API returns
//! (`prompt.readouts`, `calibration.py`, `api.answer` in the release).

use crate::contract::Question;
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

/// The release's `calibration.json`: a temperature for option scores, by
/// question bucket, with a default.
#[derive(Debug, Clone)]
pub struct Calibration {
    pub default: f64,
    pub temperatures: HashMap<String, f64>,
    /// The typed answers' tables: increasing (raw, calibrated) knots.
    pub tables: HashMap<String, Vec<(f64, f64)>>,
}

impl Default for Calibration {
    fn default() -> Self {
        Calibration { default: 1.0, temperatures: HashMap::new(), tables: HashMap::new() }
    }
}

/// The bucket a question's temperature is filed under.
pub fn bucket(q: &Question) -> String {
    let k = q.cardinality();
    match q {
        Question::Noul { .. } => "noul".into(),
        Question::Score { .. } => format!("score:{k}"),
        Question::Choice { .. } if k <= 3 => "choice:small".into(),
        Question::Choice { .. } if k <= 8 => "choice:mid".into(),
        Question::Choice { .. } if k <= 26 => "choice:large".into(),
        Question::Choice { .. } => "choice:inventory".into(),
        // typed answers are read without a temperature
        _ => "typed".into(),
    }
}

impl Calibration {
    pub fn load(path: &Path) -> Result<Calibration> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&serde_json::from_str(&text).with_context(|| path.display().to_string())?)
    }

    pub fn from_json(v: &Value) -> Result<Calibration> {
        let mut temperatures = HashMap::new();
        if let Some(m) = v["temperatures"].as_object() {
            for (k, t) in m {
                temperatures.insert(k.clone(), t.as_f64().with_context(|| format!("temperature {k} is not a number"))?);
            }
        }
        let mut tables = HashMap::new();
        if let Some(m) = v["tables"].as_object() {
            for (k, t) in m {
                let knots: Option<Vec<(f64, f64)>> = t.as_array().and_then(|a| a.iter().map(|k| Some((k[0].as_f64()?, k[1].as_f64()?))).collect());
                tables.insert(k.clone(), knots.with_context(|| format!("calibration table {k} is not a list of [raw, calibrated] pairs"))?);
            }
        }
        Ok(Calibration { default: v["default"].as_f64().unwrap_or(1.0), temperatures, tables })
    }

    /// A typed answer's slot is read raw; an option answer through its temperature.
    pub fn temperature(&self, q: &Question) -> f64 {
        if q.typed() {
            return 1.0;
        }
        self.temperatures.get(&bucket(q)).copied().unwrap_or(self.default)
    }

    /// `value` through the named table; as it is when the table is absent.
    pub fn through(&self, name: &str, value: f64) -> f64 {
        match self.tables.get(name) {
            Some(knots) => through(value, knots),
            None => value,
        }
    }

    /// The level whose observed share is `share`: the table read backwards.
    pub fn level(&self, name: &str, share: f64) -> f64 {
        match self.tables.get(name) {
            Some(knots) => through(share, &knots.iter().map(|(x, y)| (*y, *x)).collect::<Vec<_>>()),
            None => share,
        }
    }
}

/// `value` through increasing (raw, calibrated) knots: linear between them,
/// flat past the ends (`calibration.through`).
pub fn through(value: f64, knots: &[(f64, f64)]) -> f64 {
    if knots.is_empty() {
        return value;
    }
    let index = knots.partition_point(|(raw, _)| *raw < value);
    if index == 0 {
        return knots[0].1;
    }
    if index == knots.len() {
        return knots[knots.len() - 1].1;
    }
    let ((a, pa), (b, pb)) = (knots[index - 1], knots[index]);
    pa + (value - a) * (pb - pa) / (b - a)
}

/// Python's `math.fsum`: the correctly rounded sum (Shewchuk's partials).
pub fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    // the partials do not overlap and increase in size: summed from the
    // largest, rounding once, with the half-way case fixed as CPython does
    let mut n = partials.len();
    if n == 0 {
        return 0.0;
    }
    n -= 1;
    let mut hi = partials[n];
    let mut lo = 0.0;
    while n > 0 {
        let x = hi;
        n -= 1;
        let y = partials[n];
        hi = x + y;
        let yr = hi - x;
        lo = y - yr;
        if lo != 0.0 {
            break;
        }
    }
    if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

/// Ordered values on equally spaced bins (`grid.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    pub low: f64,
    pub high: f64,
    pub size: usize,
}

/// A box edge's grid: thousandths of the picture, 0 to 999.
pub const THOUSANDTHS: Grid = Grid { low: 0.0, high: 0.999, size: 1000 };
/// The boxes a confidence is drawn from.
const DRAWS: usize = 512;
/// A `boxes` question's blocks without `max`.
pub const INSTANCES: usize = 16;

impl Grid {
    pub fn step(&self) -> f64 {
        (self.high - self.low) / (self.size - 1) as f64
    }
    pub fn value(&self, i: usize) -> f64 {
        if i + 1 >= self.size {
            self.high
        } else {
            self.low + i as f64 * self.step()
        }
    }
    /// The value at each of `levels`: the first whose cumulative share reaches it, else the last.
    pub fn quantiles<const N: usize>(&self, p: &[f64], levels: [f64; N]) -> [f64; N] {
        let total = fsum(p.iter().copied());
        let mut out = [self.high; N];
        let mut set = [false; N];
        let mut mass = 0.0;
        for (i, v) in p.iter().enumerate() {
            mass += v / total;
            for k in 0..N {
                if !set[k] && mass >= levels[k] {
                    out[k] = self.value(i);
                    set[k] = true;
                }
            }
        }
        out
    }
}

/// Two edges of one axis, the second below or right of the first: crossed
/// ones become one bin about their middle.
fn ordered(a: f64, b: f64, grid: &Grid) -> (f64, f64) {
    if a < b {
        return (a, b);
    }
    let half = grid.step() / 2.0;
    let middle = (1.0 - half).min(half.max((a + b) / 2.0));
    (middle - half, middle + half)
}

/// top, bottom, left, right.
type Rect = [f64; 4];

fn rectangle(edges: [f64; 4], grid: &Grid) -> Rect {
    let (top, bottom) = ordered(edges[0], edges[1], grid);
    let (left, right) = ordered(edges[2], edges[3], grid);
    [top, bottom, left, right]
}

fn iou(a: &Rect, b: &Rect) -> f64 {
    let area = |r: &Rect| (r[1] - r[0]) * (r[3] - r[2]);
    let overlap = (a[1].min(b[1]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[2].max(b[2])).max(0.0);
    overlap / (area(a) + area(b) - overlap)
}

/// `DRAWS` points of a Halton sequence in four dimensions (bases 2, 3, 5, 7).
fn samples() -> &'static [[f64; 4]] {
    static POINTS: std::sync::OnceLock<Vec<[f64; 4]>> = std::sync::OnceLock::new();
    POINTS.get_or_init(|| {
        let inverse = |mut i: usize, base: usize| {
            let (mut value, mut scale) = (0.0f64, 1.0f64);
            while i > 0 {
                let digit = i % base;
                i /= base;
                scale /= base as f64;
                value += digit as f64 * scale;
            }
            value
        };
        (1..=DRAWS).map(|i| [inverse(i, 2), inverse(i, 3), inverse(i, 5), inverse(i, 7)]).collect()
    })
}

/// The share of boxes drawn from the four edge distributions with IoU >= 0.5 against `rect`.
fn box_confidence(edges: &[&[f64]], rect: &Rect, grid: &Grid) -> f64 {
    let cdfs: Vec<Vec<f64>> = edges
        .iter()
        .map(|row| {
            let total = fsum(row.iter().copied());
            let mut acc = 0.0;
            row.iter()
                .enumerate()
                .map(|(i, p)| {
                    // itertools.accumulate: the first value as it is, then running sums
                    acc = if i == 0 { p / total } else { acc + p / total };
                    acc
                })
                .collect()
        })
        .collect();
    let hits = samples()
        .iter()
        .filter(|point| {
            let mut drawn = [0.0; 4];
            for k in 0..4 {
                let at = cdfs[k].partition_point(|c| *c < point[k]);
                drawn[k] = grid.value(at.min(grid.size - 1));
            }
            iou(&rectangle(drawn, grid), rect) >= 0.5
        })
        .count();
    hits as f64 / DRAWS as f64
}

fn rect_json(r: &Rect) -> Value {
    json!({"top": r[0], "bottom": r[1], "left": r[2], "right": r[3]})
}

/// The box at the four edge distributions' medians, and its raw confidence.
fn read_box(p: &[f64], grid: &Grid) -> (Rect, f64) {
    let edges: Vec<&[f64]> = p.chunks(grid.size).collect();
    let mut at = [0.0; 4];
    for k in 0..4 {
        at[k] = grid.quantiles(edges[k], [0.5])[0];
    }
    let rect = rectangle(at, grid);
    (rect, box_confidence(&edges, &rect, grid))
}

/// A typed question's answer (`api.answer`, `box.answer`, `box.answer_many`).
/// `p` holds its slots' distributions one after another: a box's presence
/// (yes, no) and four edges a block; a multiple choice's P(yes) an option;
/// an estimate's grid.
pub fn answer_typed(q: &Question, p: &[f64], cal: &Calibration) -> Value {
    let grid = THOUSANDTHS;
    let block = 2 + 4 * grid.size;
    match q {
        Question::Box { .. } => {
            let found = cal.through("found:box", p[0]);
            if found < 0.5 {
                return json!({"type": "box", "box": null, "found": found, "confidence": 0.0});
            }
            let (rect, confidence) = read_box(&p[2..block], &grid);
            json!({"type": "box", "box": rect_json(&rect), "found": found, "confidence": cal.through("box", confidence)})
        }
        Question::Boxes { .. } => {
            let mut presence = Vec::new();
            let mut below = 1.0f64;
            for b in p.chunks(block) {
                below = below.min(cal.through("found:boxes", b[0]));
                presence.push(below);
            }
            let mut out: Vec<(Rect, f64, f64)> = Vec::new();
            for (b, found) in p.chunks(block).zip(&presence) {
                if *found < 0.5 {
                    break;
                }
                let (rect, confidence) = read_box(&b[2..], &grid);
                out.push((rect, *found, cal.through("boxes", confidence)));
            }
            out.sort_by(|a, b| (a.0[2], a.0[0]).partial_cmp(&(b.0[2], b.0[0])).unwrap_or(std::cmp::Ordering::Equal));
            let boxes: Vec<Value> = out.iter().map(|(r, found, c)| json!({"box": rect_json(r), "found": found, "confidence": c})).collect();
            json!({"type": "boxes", "boxes": boxes, "count": out.len(), "at_least": !out.is_empty() && out.len() == presence.len(), "presence": presence})
        }
        Question::Multiple { criteria, .. } => {
            let mut probs = Map::new();
            let mut choices = Vec::new();
            for ((name, _), raw) in criteria.iter().zip(p) {
                let v = cal.through("multiple", *raw);
                if v >= 0.5 {
                    choices.push(json!(name));
                }
                probs.insert(name.clone(), json!(v));
            }
            json!({"type": "choice", "choices": choices, "probabilities": probs})
        }
        Question::Estimate { unit, .. } => {
            let (low, high, size) = q.grid().expect("an estimate has a grid");
            let g = Grid { low, high, size };
            let levels = [cal.level("estimate", 0.1), cal.level("estimate", 0.5), cal.level("estimate", 0.9)];
            let [p10, median, p90] = g.quantiles(p, levels);
            json!({"type": "number", "number": median, "interval": [p10, p90], "unit": unit})
        }
        _ => answer(q, p),
    }
}

/// Option probabilities: each option's best form, divided by the
/// temperature, through a softmax over the options and nothing else.
///
/// The release takes log-probabilities over the whole vocabulary first; that
/// subtracts one constant from every option, which the softmax removes, so
/// the raw logits give the same numbers.
pub fn probabilities(groups: &[Vec<u32>], logit: impl Fn(u32) -> f32, temperature: f64) -> Vec<f64> {
    let scores: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().map(|t| logit(*t) as f64).fold(f64::NEG_INFINITY, f64::max) / temperature)
        .collect();
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

/// The first index holding the largest value (Python's `max(range(n), key=...)`).
fn argmax(p: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in p.iter().enumerate() {
        if *v > p[best] {
            best = i;
        }
    }
    best
}

/// A score's median level: the first whose cumulative probability reaches one half.
fn median_level(p: &[f64]) -> usize {
    let total: f64 = p.iter().sum();
    let total = if total == 0.0 { 1.0 } else { total };
    let mut mass = 0.0;
    for (i, v) in p.iter().enumerate() {
        mass += v / total;
        if mass >= 0.5 {
            return i;
        }
    }
    p.len() - 1
}

/// One question's answer object. Key order is the serving API's.
pub fn answer(q: &Question, p: &[f64]) -> Value {
    match q {
        Question::Noul { .. } => json!({"type": "noul", "noul": p[0]}),
        Question::Choice { criteria, .. } => {
            let best = argmax(p);
            let mut probs = Map::new();
            for ((name, _), v) in criteria.iter().zip(p) {
                probs.insert(name.clone(), json!(v));
            }
            json!({"type": "choice", "choice": criteria[best].0, "probabilities": probs, "confidence": p[best]})
        }
        Question::Score { criteria, .. } => {
            let mut probs = Map::new();
            let mut legend = Map::new();
            for (i, (text, v)) in criteria.iter().zip(p).enumerate() {
                probs.insert(i.to_string(), json!(v));
                legend.insert(i.to_string(), json!(text));
            }
            json!({"type": "score", "score": median_level(p) as f64, "legend": legend, "probabilities": probs, "confidence": p[argmax(p)]})
        }
        _ => json!({"type": "unserved"}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noul() -> Question {
        Question::Noul { instructions: "q".into(), criteria: None }
    }
    fn choice(n: usize) -> Question {
        Question::Choice { instructions: "q".into(), criteria: (0..n).map(|i| (format!("o{i}"), None)).collect() }
    }

    #[test]
    fn buckets() {
        assert_eq!(bucket(&noul()), "noul");
        assert_eq!(bucket(&choice(3)), "choice:small");
        assert_eq!(bucket(&choice(4)), "choice:mid");
        assert_eq!(bucket(&choice(8)), "choice:mid");
        assert_eq!(bucket(&choice(9)), "choice:large");
        assert_eq!(bucket(&choice(27)), "choice:inventory");
        let s = Question::Score { instructions: "q".into(), criteria: vec!["a".into(), "b".into(), "c".into()] };
        assert_eq!(bucket(&s), "score:3");
    }

    #[test]
    fn temperature_by_bucket_with_default() {
        let c = Calibration::from_json(&json!({"default": 1.3, "temperatures": {"noul": 2.0}, "tables": {}})).unwrap();
        assert_eq!(c.temperature(&noul()), 2.0);
        assert_eq!(c.temperature(&choice(5)), 1.3);
        assert_eq!(Calibration::default().temperature(&noul()), 1.0);
    }

    #[test]
    fn best_form_then_temperature_then_softmax() {
        let logits = |t: u32| [2.0f32, 5.0, 1.0, 3.0][t as usize];
        // option 0 scores max(2, 5) = 5, option 1 max(1, 3) = 3
        let p = probabilities(&[vec![0, 1], vec![2, 3]], logits, 2.0);
        let want = 1.0 / (1.0 + (-1.0f64).exp()); // sigmoid((5 - 3) / 2)
        assert!((p[0] - want).abs() < 1e-12 && (p[0] + p[1] - 1.0).abs() < 1e-12);
        // a constant added to every logit (the vocabulary's log-sum-exp) changes nothing
        let shifted = probabilities(&[vec![0, 1], vec![2, 3]], |t| logits(t) - 7.5, 2.0);
        assert!((shifted[0] - p[0]).abs() < 1e-12);
    }

    #[test]
    fn answers_have_the_served_shape() {
        assert_eq!(answer(&noul(), &[0.25, 0.75]).to_string(), r#"{"type":"noul","noul":0.25}"#);
        let a = answer(&choice(3), &[0.2, 0.4, 0.4]);
        assert_eq!(a.to_string(), r#"{"type":"choice","choice":"o1","probabilities":{"o0":0.2,"o1":0.4,"o2":0.4},"confidence":0.4}"#);
        let s = Question::Score { instructions: "q".into(), criteria: vec!["low".into(), "mid".into(), "high".into()] };
        let a = answer(&s, &[0.3, 0.3, 0.4]);
        assert_eq!(
            a.to_string(),
            r#"{"type":"score","score":1.0,"legend":{"0":"low","1":"mid","2":"high"},"probabilities":{"0":0.3,"1":0.3,"2":0.4},"confidence":0.4}"#
        );
    }

    /// The release's own answers (`box.py`, `grid.py`, its calibration
    /// tables) on inputs built from exact arithmetic: `tests/data/typed_answers.json`.
    #[test]
    fn typed_answers_equal_the_release() {
        let data: Value = serde_json::from_str(include_str!("../tests/data/typed_answers.json")).unwrap();
        let cal = Calibration::from_json(&data["calibration"]).unwrap();
        let want = &data["expected"];
        let edge = |c: f64, w: f64| -> Vec<f64> { (0..1000).map(|i| 1.0 / (1.0 + ((i as f64 - c) / w).powi(2))).collect() };
        let block = |yes: f64, t: f64, b: f64, l: f64, r: f64, w: f64| -> Vec<f64> {
            let mut p = vec![yes, 1.0 - yes];
            for c in [t, b, l, r] {
                p.extend(edge(c, w));
            }
            p
        };
        let one = Question::Box { instructions: "q".into() };
        assert_eq!(answer_typed(&one, &block(0.9, 100.0, 400.0, 250.0, 700.0, 3.0), &cal), want["box_a"]);
        assert_eq!(answer_typed(&one, &block(0.6, 100.0, 400.0, 250.0, 700.0, 60.0), &cal), want["box_wide"]);
        assert_eq!(answer_typed(&one, &block(0.99, 500.0, 300.0, 998.0, 2.0, 1.5), &cal), want["box_crossed"]);
        assert_eq!(answer_typed(&one, &block(0.05, 100.0, 400.0, 250.0, 700.0, 3.0), &cal), want["box_absent"]);
        let two = [block(0.97, 300.0, 600.0, 500.0, 800.0, 4.0), block(0.8, 100.0, 200.0, 100.0, 300.0, 9.0)].concat();
        let four = [two.clone(), block(0.9, 50.0, 80.0, 100.0, 180.0, 2.0), block(0.2, 1.0, 2.0, 3.0, 4.0, 2.0)].concat();
        assert_eq!(answer_typed(&Question::Boxes { instructions: "q".into(), max: Some(4) }, &four, &cal), want["boxes"]);
        assert_eq!(answer_typed(&Question::Boxes { instructions: "q".into(), max: Some(2) }, &two, &cal), want["boxes_full"]);
        let mut sum = vec![0.1; 10];
        sum.extend([1e16, 1.0, -1e16, 1e-9]);
        assert_eq!(fsum(sum), want["fsum"].as_f64().unwrap());
        for (v, w) in [0.0, 0.01, 0.3, 0.5, 0.97, 1.0].iter().zip(want["through"].as_array().unwrap()) {
            assert_eq!(cal.through("found:box", *v), w.as_f64().unwrap());
        }
        for (share, w) in [0.1, 0.5, 0.9].iter().zip(want["levels"].as_array().unwrap()) {
            assert_eq!(cal.level("estimate", *share), w.as_f64().unwrap());
        }
        let q = Question::Estimate { instructions: "q".into(), low: 0.0, high: 100.0, step: Some(5.0), unit: Some("%".into()) };
        let p: Vec<f64> = (0..21).map(|i| 1.0 / (1.0 + ((i as f64 - 13.0) / 2.5).powi(2))).collect();
        let e = &want["estimate"];
        assert_eq!(answer_typed(&q, &p, &cal), json!({"type": "number", "number": e["median"], "interval": [e["p10"], e["p90"]], "unit": "%"}));
        let m = Question::Multiple { instructions: "q".into(), criteria: vec![("a".into(), None), ("b".into(), None)] };
        let got = answer_typed(&m, &[0.9, 0.01], &cal);
        assert_eq!(got["choices"], json!(["a"]));
        assert_eq!(got["probabilities"]["b"], json!(cal.through("multiple", 0.01)));
    }
}
