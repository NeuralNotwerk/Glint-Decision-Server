//! `gds check`: does a backend compute what the reference computes?
//!
//! Three checks against a golden file (one real request through the CPU
//! simulation, per weight GEMM its input, codes, steps and exact int32 sums):
//!   (a) every GEMM reproduces the golden integer sums bit for bit from the
//!       golden codes;
//!   (b) the quantizer reproduces the golden codes from the golden input;
//!   (c) the request's answer, end to end.
//! And one against a request file: answer drift from expected answers.
//! `gds tokens` compares the prompt's token ids with the release's.

use crate::d1q::SafeTensors;
use crate::engine::{Engine, Refusal};
use crate::family::{Kind, Prepared, Text};
use crate::model::Level;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

/// The golden input was stored in half precision, so a quantizer fed from it
/// lands on the other side of a rounding boundary now and then. Measured on
/// the CPU reference: at most 0.56% of a GEMM input's codes differ, never by
/// more than one step, and steps agree to 4e-4; a backend is held to one
/// step, 2% and 2e-3.
pub const QUANT_MAX_CODE_DIFF: i32 = 1;
pub const QUANT_MAX_MISMATCH: f64 = 0.02;
/// An E4M3 code more than one step away must stand for a value this close, as a share of the row's largest: one unit of
/// float16's 11 bits there.
pub const QUANT_SMALL_VALUE: f64 = 1.0 / 1024.0;
pub const QUANT_STEP_REL: f64 = 2e-3;
/// A float build's GEMM output against the golden one: |difference| at most this times (|y| + rms of the row's outputs).
/// The golden is a float64 sum; a backend sums in float32 and may write float16. Measured on the CPU reference: under 3e-7.
pub fn float_gemm_tolerance(float_bits: u32) -> f64 {
    if float_bits >= 32 {
        1e-5
    } else {
        2e-3
    }
}
/// How far a backend's answers may sit from a reference run of the same
/// model file over a sample of requests.
///
/// Two correct runs do not agree answer for answer: the integer sums are
/// exact, but the float steps around them round differently (float16 or
/// float32, fused or not), a value in ten thousand lands on the other side
/// of a rounding boundary, and each crossing is a whole quantization step
/// that the following layers amplify. Measured for the 8-bit d1-2B build on
/// 639 real requests, CPU backend (float32) against the Python simulation:
/// mean 0.005, 99th percentile 0.029, largest 0.069, 14 of 3,333 decisions
/// changed (0.4%), which is the size of that build's own distance from the
/// float model. So one answer cannot be held to a small absolute difference;
/// a sample is held to statistics, about twice what a correct run shows. A
/// wrong backend misses these by an order of magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    pub mean: f64,
    pub p99: f64,
    pub max: f64,
    /// Share of decisions (noul across 0.5, choice / score pick) that may change.
    pub flips: f64,
}

/// Fewer compared answers than this are reported but not judged.
pub const MIN_JUDGED_ANSWERS: usize = 100;

impl Tolerance {
    /// By the backend's working float precision (`glint_caps.float_bits`).
    pub fn for_float_bits(bits: u32) -> Tolerance {
        if bits >= 32 {
            Tolerance { mean: 0.010, p99: 0.06, max: 0.15, flips: 0.015 }
        } else {
            Tolerance { mean: 0.012, p99: 0.07, max: 0.20, flips: 0.02 }
        }
    }

    /// Overrides as "mean=0.01,p99=0.05,max=0.1,flips=0.01" (any subset).
    pub fn with(mut self, spec: &str) -> Result<Tolerance> {
        for part in spec.split(',').filter(|p| !p.trim().is_empty()) {
            let (k, v) = part.split_once('=').with_context(|| format!("tolerance `{part}`: key=value"))?;
            let v: f64 = v.trim().parse().with_context(|| format!("tolerance `{part}`"))?;
            match k.trim() {
                "mean" => self.mean = v,
                "p99" => self.p99 = v,
                "max" => self.max = v,
                "flips" => self.flips = v,
                other => bail!("tolerance `{other}`: one of mean, p99, max, flips"),
            }
        }
        Ok(self)
    }
}

pub struct GoldenReport {
    pub gemms: usize,
    pub gemm_mismatches: usize,
    /// A float build: the largest output difference, relative as `float_gemm_tolerance` has it.
    pub float_worst: Option<f64>,
    pub quant_max_diff: i32,
    pub quant_worst_fraction: f64,
    pub quant_step_rel: f64,
    /// Of E4M3 codes more than one step away: the largest difference in value, as a share of the largest in its row.
    pub quant_small_off: f64,
    pub answer_diff: Option<f64>,
    pub passed: bool,
}

/// One question's answers compared: (largest probability difference, decision changed).
pub fn compare_answer(got: &Value, want: &Value) -> Result<(f64, bool)> {
    let kind = want["type"].as_str().unwrap_or("");
    if got["type"] != want["type"] {
        bail!("answer type {} where {} was expected", got["type"], want["type"]);
    }
    match kind {
        "noul" => {
            let (a, b) = (got["noul"].as_f64().context("noul")?, want["noul"].as_f64().context("noul")?);
            Ok(((a - b).abs(), (a >= 0.5) != (b >= 0.5)))
        }
        "choice" if want.get("choices").is_some() => {
            let (pa, pb) = (got["probabilities"].as_object().context("probabilities")?, want["probabilities"].as_object().context("probabilities")?);
            let mut worst: f64 = 0.0;
            for (k, v) in pb {
                let a = pa.get(k).and_then(Value::as_f64).with_context(|| format!("option {k} missing"))?;
                worst = worst.max((a - v.as_f64().unwrap_or(0.0)).abs());
            }
            Ok((worst, got["choices"] != want["choices"]))
        }
        "choice" | "score" => {
            let (pa, pb) = (got["probabilities"].as_object().context("probabilities")?, want["probabilities"].as_object().context("probabilities")?);
            let mut worst: f64 = 0.0;
            for (k, v) in pb {
                let a = pa.get(k).and_then(Value::as_f64).with_context(|| format!("option {k} missing"))?;
                worst = worst.max((a - v.as_f64().unwrap_or(0.0)).abs());
            }
            if kind == "choice" {
                return Ok((worst, got["choice"] != want["choice"]));
            }
            // A score is a level in some families, compared as it is, and in others an expected value, which never
            // repeats to the last digit: there the decision is the most probable level.
            let (a, b) = (got["score"].as_f64().context("score")?, want["score"].as_f64().context("score")?);
            let whole = a.fract() == 0.0 && b.fract() == 0.0;
            let top = |p: &serde_json::Map<String, Value>| {
                let value = |k: &String| p[k].as_f64().unwrap_or(0.0);
                pb.keys().fold(None, |best: Option<&String>, k| if best.is_none_or(|b| value(k) > value(b)) { Some(k) } else { best }).cloned()
            };
            Ok((worst, if whole { a != b } else { top(pa) != top(pb) }))
        }
        // a number estimated on a range: the median's distance in the unit asked; a flip when the median differs
        "number" => {
            let (a, b) = (got["number"].as_f64().context("number")?, want["number"].as_f64().context("number")?);
            Ok((0.0, a != b))
        }
        // A box is judged by its presence, a probability like a noul's; a flip when one drew it and the other did not.
        // Edges and confidences are not probabilities (a median, and a share of drawn boxes that overlap it): an
        // unsure box moves far on a small change. `calib/typed_stats.py` reports them.
        // SenseNova's boxes and spans say nothing of presence: their edges and confidence are all in 0..1, and the
        // largest distance of any is reported. There is no decision to flip.
        "box" if want["found"].is_null() => Ok((furthest(got, want, &[("box", &["top", "bottom", "left", "right"])])?, false)),
        "bbox" => Ok((furthest(got, want, &[("bbox", &["x1", "y1", "x2", "y2"])])?, false)),
        "temporal_grounding" => {
            let ends = |v: &Value| -> Result<Vec<f64>> { v["normalized_segment"].as_array().context("normalized_segment")?.iter().map(|x| x.as_f64().context("an end")).collect() };
            let worst = ends(got)?.iter().zip(ends(want)?).map(|(a, b)| (a - b).abs()).fold(furthest(got, want, &[])?, f64::max);
            Ok((worst, false))
        }
        "box" => {
            let f = |v: &Value| v["found"].as_f64().context("box found");
            Ok(((f(got)? - f(want)?).abs(), got["box"].is_null() != want["box"].is_null()))
        }
        // each block's presence; a flip when the counts differ
        "boxes" => {
            let (pa, pb) = (got["presence"].as_array().context("presence")?, want["presence"].as_array().context("presence")?);
            if pa.len() != pb.len() {
                bail!("{} presence values where {} were expected", pa.len(), pb.len());
            }
            let worst = pa.iter().zip(pb).map(|(a, b)| (a.as_f64().unwrap_or(0.0) - b.as_f64().unwrap_or(0.0)).abs()).fold(0.0, f64::max);
            Ok((worst, got["count"] != want["count"]))
        }
        other => bail!("answer type `{other}` is not compared"),
    }
}

/// The largest distance of the answers' confidences and of these fields.
fn furthest(got: &Value, want: &Value, fields: &[(&str, &[&str])]) -> Result<f64> {
    let far = |a: &Value, b: &Value| Ok::<f64, anyhow::Error>((a.as_f64().context("a localization answer's number")? - b.as_f64().context("a localization answer's number")?).abs());
    let mut worst = far(&got["confidence"], &want["confidence"])?;
    for (field, keys) in fields {
        for k in *keys {
            worst = worst.max(far(&got[*field][*k], &want[*field][*k])?);
        }
    }
    Ok(worst)
}

fn read_jsonl(path: &Path) -> Result<Vec<Value>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut rows = Vec::new();
    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        rows.push(serde_json::from_str(&line).with_context(|| format!("{}:{}", path.display(), i + 1))?);
    }
    Ok(rows)
}

/// A request file's rows as (id, purpose, request body): either
/// `{"id", "purpose", "request": {...}}` or the bare request.
fn requests_of(rows: &[Value]) -> Vec<(String, String, &Value)> {
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let body = if r["request"].is_object() { &r["request"] } else { r };
            let id = r["id"].as_str().map_or_else(|| i.to_string(), str::to_string);
            (id, r["purpose"].as_str().unwrap_or("").to_string(), body)
        })
        .collect()
}

/// `n` requests spread evenly over every purpose (at least 3 of each), longest states included.
pub fn sample(rows: &[(String, String, &Value)], n: usize) -> Vec<usize> {
    if n == 0 || n >= rows.len() {
        return (0..rows.len()).collect();
    }
    let mut by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by.entry(r.1.as_str()).or_default().push(i);
    }
    let mut picked = Vec::new();
    for idx in by.values_mut() {
        // by state size, so the spread covers short and long alike and always takes the longest
        idx.sort_by_key(|i| rows[*i].2["state"].to_string().len());
        let take = ((idx.len() * n).div_ceil(rows.len())).max(3).min(idx.len());
        for k in 0..take {
            picked.push(idx[if take == 1 { idx.len() - 1 } else { k * (idx.len() - 1) / (take - 1) }]);
        }
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

/// A golden GEMM input's codes as bytes (integers are stored I8, E4M3 codes U8) and where each sits on its grid, so that
/// a difference counts steps.
fn golden_codes<'a>(g: &'a SafeTensors, name: &str, float: bool) -> Result<&'a [i8]> {
    let name = format!("{name}.codes");
    if !float {
        return g.i8(&name);
    }
    let (b, _) = g.bytes(&name, "U8")?;
    // SAFETY: u8 and i8 have the same size and alignment, and every bit pattern is valid in both.
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), b.len()) })
}

/// The value of an E4M3 code.
fn e4m3(code: i8) -> f64 {
    let (m, e) = ((code & 7) as f64, (code as u8 >> 3 & 15) as i32);
    let v = if e == 0 { m * 2f64.powi(-9) } else { (8.0 + m) * 2f64.powi(e - 10) };
    if code < 0 { -v } else { v }
}

/// `scale`: the byte is an NVFP4 block scale, not a code.
fn ordinal(code: i8, bits: u32, scale: bool) -> i32 {
    use crate::backend::{CODES_E4M3, CODES_NVFP4};
    match bits {
        CODES_NVFP4 if !scale && code & 8 != 0 => -(code as i32 & 7),
        CODES_E4M3 if code < 0 => -(code as i32 & 0x7f),
        _ => code as i32,
    }
}

pub fn golden(engine: &Engine, path: &Path) -> Result<GoldenReport> {
    let g = SafeTensors::open(path)?;
    let model = engine.model.lock().unwrap_or_else(|p| p.into_inner());
    let dev = model.device().clone();
    let caps = dev.caps()?;
    let stages = caps.flags & crate::backend::CAP_STAGES != 0;
    let names = model.linear_names();
    let mut report = GoldenReport { gemms: 0, gemm_mismatches: 0, float_worst: None, quant_max_diff: 0, quant_worst_fraction: 0.0, quant_step_rel: 0.0, quant_small_off: 0.0, answer_diff: None, passed: true };

    // (a) integer sums from the golden codes; (b) codes from the golden input
    let mut done: HashSet<usize> = HashSet::new();
    for name in &names {
        let (weight, lin, quant) = model.linear(name).expect("listed linear");
        let float = matches!(quant.bits, crate::backend::CODES_E4M3 | crate::backend::CODES_NVFP4);
        if !g.has(&format!("{name}.{}", if float { "y" } else { "acc" })) {
            bail!("golden file has no vectors for {name}");
        }
        let codes = golden_codes(&g, name, float)?;
        let step = g.f32(&format!("{name}.step"))?;
        let rows = step.len();
        let cols = weight.cols;
        let width = crate::backend::codes_width(cols, quant.bits);
        let buf = dev.codes(rows, cols, quant.bits)?;
        buf.write(codes, &step)?;
        // the linears stacked into one weight share their input: one GEMM answers all of them
        report.gemms += 1;
        if float {
            if !stages {
                bail!("a float build's golden check reads GEMM outputs: it needs a backend with stages");
            }
            let out = dev.buffer(rows, weight.rows)?;
            dev.gemm(&buf, weight, &out)?;
            let (got, want) = (out.read(0, rows)?, g.f32(&format!("{name}.y"))?);
            if want.len() != rows * lin.rows {
                bail!("{name}.y: {} outputs for {rows} x {}", want.len(), lin.rows);
            }
            let (tolerance, mut worst) = (float_gemm_tolerance(caps.float_bits), 0.0f64);
            for r in 0..rows {
                let (got, want) = (&got[r * weight.rows + lin.row0..][..lin.rows], &want[r * lin.rows..(r + 1) * lin.rows]);
                let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / lin.rows as f64).sqrt().max(1e-30);
                for (a, b) in got.iter().zip(want) {
                    let d = (*a as f64 - *b as f64).abs() / (rms + b.abs() as f64);
                    worst = if d.is_nan() { f64::INFINITY } else { worst.max(d) };
                }
            }
            report.float_worst = Some(report.float_worst.unwrap_or(0.0).max(worst));
            if worst > tolerance {
                report.gemm_mismatches += 1;
                report.passed = false;
                eprintln!("  FAIL {name}: outputs differ by up to {worst:.2e} of their size (held to {tolerance:.0e})");
            }
        } else {
            let acc = dev.gemm_i32(&buf, weight)?;
            let want = g.i32(&format!("{name}.acc"))?;
            if want.len() != rows * lin.rows {
                bail!("{name}.acc: {} sums for {rows} x {}", want.len(), lin.rows);
            }
            let mut bad = 0usize;
            for r in 0..rows {
                let got = &acc[r * weight.rows + lin.row0..r * weight.rows + lin.row0 + lin.rows];
                bad += got.iter().zip(&want[r * lin.rows..(r + 1) * lin.rows]).filter(|(a, b)| a != b).count();
            }
            if bad > 0 {
                report.gemm_mismatches += 1;
                report.passed = false;
                eprintln!("  FAIL {name}: {bad} of {} integer sums differ", want.len());
            }
        }
        if done.insert(lin.quant) && stages {
            let x = g.f16_as_f32(&format!("{name}.x"))?;
            let xb = dev.buffer(rows, cols)?;
            xb.write(&x)?;
            let out = dev.codes(rows, cols, quant.bits)?;
            dev.quantize(&xb, quant, &out)?;
            let (got, got_step) = out.read()?;
            let mut diff = 0usize;
            let mut worst = 0i32;
            for (i, (a, b)) in got.iter().zip(codes).enumerate() {
                let scale = i % width >= cols;
                let d = (ordinal(*a, quant.bits, scale) - ordinal(*b, quant.bits, scale)).abs();
                if d != 0 {
                    diff += 1;
                    // a small E4M3 value takes several codes across what float16 left out of the row's large inputs, which
                    // the quantizer's rotation spreads over the row: such a code is held to that error, in value
                    let row = &codes[i / width * width..][..width];
                    if d > QUANT_MAX_CODE_DIFF && quant.bits == crate::backend::CODES_E4M3 {
                        let largest = row.iter().map(|c| e4m3(*c).abs()).fold(0.0, f64::max);
                        let off = (e4m3(*a) - e4m3(*b)).abs() / largest;
                        report.quant_small_off = report.quant_small_off.max(off);
                        if off <= QUANT_SMALL_VALUE {
                            continue;
                        }
                    }
                    worst = worst.max(d);
                }
            }
            let frac = diff as f64 / got.len() as f64;
            let step_rel = got_step.iter().zip(&step).map(|(a, b)| ((a - b) / b).abs() as f64).fold(0.0, f64::max);
            report.quant_max_diff = report.quant_max_diff.max(worst);
            report.quant_worst_fraction = report.quant_worst_fraction.max(frac);
            report.quant_step_rel = report.quant_step_rel.max(step_rel);
            if worst > QUANT_MAX_CODE_DIFF || frac > QUANT_MAX_MISMATCH || step_rel > QUANT_STEP_REL {
                report.passed = false;
                eprintln!("  FAIL quantizer of {name}: {:.3}% of codes differ (largest by {worst}), steps by {step_rel:.2e}", frac * 100.0);
            }
        }
    }
    drop(model);
    match report.float_worst {
        None => println!("golden (a) integer sums: {} of {} GEMMs bit-exact", report.gemms - report.gemm_mismatches, report.gemms),
        Some(w) => println!(
            "golden (a) {} of {} GEMMs right: integer sums bit-exact, float outputs within {w:.1e} of their size (held to {:.0e})",
            report.gemms - report.gemm_mismatches,
            report.gemms,
            float_gemm_tolerance(caps.float_bits)
        ),
    }
    println!(
        "golden (b) quantizer from the half-precision input: at most {:.3}% of a GEMM input's codes differ, largest difference {} step, steps within {:.1e} (held to {}%, {} step, {:.0e})",
        report.quant_worst_fraction * 100.0,
        report.quant_max_diff,
        report.quant_step_rel,
        QUANT_MAX_MISMATCH * 100.0,
        QUANT_MAX_CODE_DIFF,
        QUANT_STEP_REL
    );
    if report.quant_small_off > 0.0 {
        println!(
            "golden (b) small E4M3 values further than a step away: within {:.1e} of the row's largest (held to {QUANT_SMALL_VALUE:.1e})",
            report.quant_small_off
        );
    }

    // (c) the request itself, end to end
    let (Some(req), Some(want)) = (g.metadata.get("request"), g.metadata.get("answers")) else {
        println!("golden (c) skipped: the file records no request");
        return Ok(report);
    };
    let body: Value = serde_json::from_str(req)?;
    let want: Value = serde_json::from_str(want)?;
    let prep = engine.text.prepare(&body).map_err(|e| anyhow!("golden request refused: {}", e.body()))?;
    if let Some(usage) = g.metadata.get("usage").and_then(|u| serde_json::from_str::<Value>(u).ok()) {
        if usage["input_tokens"].as_u64() != Some(prep.input_tokens as u64) {
            report.passed = false;
            eprintln!("  FAIL the prompt is {} tokens here, {} in the golden run", prep.input_tokens, usage["input_tokens"]);
        }
    }
    // how far the codes in a real pass sit from the golden pass, per GEMM input
    let by_group: HashMap<String, String> = {
        engine.manifest.linears.iter().map(|(n, l)| (l.input.clone(), n.clone())).collect()
    };
    let mut fractions: Vec<(String, f64)> = Vec::new();
    let traced = engine.model.lock().unwrap_or_else(|p| p.into_inner()).level() == Level::Stages;
    let mut trace = |group: &str, codes: &crate::backend::Codes| -> Result<()> {
        if let Some(lin) = by_group.get(group) {
            let want = golden_codes(&g, lin, engine.manifest.groups.get(group).is_some_and(|g| g.act_kind.is_some()))?;
            let (got, _) = codes.read()?;
            if got.len() == want.len() {
                let diff = got.iter().zip(want).filter(|(a, b)| a != b).count();
                fractions.push((group.to_string(), diff as f64 / got.len() as f64));
            }
        }
        Ok(())
    };
    let out = engine
        .run(&prep, None, if traced { Some(&mut trace) } else { None })
        .map_err(|e| anyhow!("golden request failed: {}", e.body()))?;
    if let (Some(first), Some(worst)) = (fractions.first(), fractions.iter().max_by(|a, b| a.1.total_cmp(&b.1))) {
        println!(
            "golden (c) codes inside the pass vs the golden pass: {:.4}% differ at the first GEMM input ({}), {:.3}% at the worst ({}), {:.3}% on average over {} inputs",
            first.1 * 100.0,
            first.0,
            worst.1 * 100.0,
            worst.0,
            fractions.iter().map(|f| f.1).sum::<f64>() / fractions.len() as f64 * 100.0,
            fractions.len()
        );
    }
    if std::env::var_os("GLINT_CHECK_VERBOSE").is_some() {
        for (name, f) in &fractions {
            println!("    {name:<16} {:.4}% of codes differ from the golden pass", f * 100.0);
        }
    }
    let mut worst: f64 = 0.0;
    for (name, w) in want.as_object().context("golden answers")? {
        let (d, _) = compare_answer(&out["answers"][name], w).with_context(|| format!("golden answer {name}"))?;
        worst = worst.max(d);
    }
    report.answer_diff = Some(worst);
    // One answer is one sample of rounding noise (see `Tolerance`): shown, not
    // judged. Answers are judged over a request sample (`--requests --expect`).
    println!(
        "golden (c) the golden request end to end, for information only: answer differs from the golden run by {worst:.6}; got {}",
        out["answers"]
    );
    Ok(report)
}

/// 64 bits over a file's bytes and length, to tell one model file from another of the same name (no defence against a forger).
pub fn fingerprint(path: &Path) -> Result<String> {
    let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    // SAFETY: read only, as the loader maps it; a file cut short meanwhile would end the process there as here
    let map = unsafe { memmap2::Mmap::map(&file) }.with_context(|| path.display().to_string())?;
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    let mut lanes = [1u64, 2, 3, 4];
    let blocks = map.chunks_exact(32);
    let rest = blocks.remainder().iter().fold(5, |h, b| mix(h, *b as u64));
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            *lane = mix(*lane, u64::from_le_bytes(word.try_into().expect("8 bytes")));
        }
    }
    Ok(format!("{:016x}", lanes.iter().fold(mix(rest, map.len() as u64), |h, l| mix(h, *l))))
}

/// The answers an earlier run left in `path`, by request. An error if another model file gave any of them, or a version of
/// `gds` that did not write which: a build made again under its old name must not be judged by what the old one answered.
pub fn answered(path: &Path, model: &str) -> Result<HashMap<String, Value>> {
    let mut have = HashMap::new();
    if !path.is_file() {
        return Ok(have);
    }
    for r in read_jsonl(path)? {
        match r["model_hash"].as_str() {
            Some(m) if m == model => {}
            Some(m) => bail!("{}: holds answers of another model file (hash {m}, this one is {model}); remove it, or give another --out", path.display()),
            None => bail!("{}: does not say which model file its answers are from; remove it, or give another --out", path.display()),
        }
        if let Some(id) = r["id"].as_str() {
            have.insert(id.to_string(), r.clone());
        }
    }
    Ok(have)
}

/// Run a request file and judge the answers against expected ones by
/// `tolerance`. Returns false when a statistic is over its hold.
pub fn requests(engine: &Engine, path: &Path, expect: Option<&Path>, out: Option<&Path>, take: usize, tolerance: Tolerance) -> Result<bool> {
    let rows = read_jsonl(path)?;
    let reqs = requests_of(&rows);
    let picked = sample(&reqs, take);
    let expected: HashMap<String, Value> = match expect {
        Some(p) => read_jsonl(p)?.into_iter().filter_map(|r| Some((r["id"].as_str()?.to_string(), r["answers"].clone()))).collect(),
        None => HashMap::new(),
    };
    // resume: answers already in the output file are read back, not recomputed, if this very model file gave them
    let model = out.map(|_| fingerprint(&engine.model_file)).transpose()?;
    let have = match out.zip(model.as_deref()) {
        Some((p, m)) => answered(p, m)?,
        None => HashMap::new(),
    };
    let mut sink = match out {
        Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(p).with_context(|| p.display().to_string())?),
        None => None,
    };
    let (mut diffs, mut by_purpose): (Vec<f64>, BTreeMap<String, Vec<f64>>) = (Vec::new(), BTreeMap::new());
    let (mut noul, mut noul_flips, mut choice, mut choice_flips, mut refused) = (0, 0, 0, 0, 0);
    let mut worst = (0.0f64, String::new());
    let (mut seconds, mut tokens) = (0.0f64, 0u64);
    let t0 = Instant::now();
    for (done, &i) in picked.iter().enumerate() {
        let (id, purpose, body) = &reqs[i];
        let row = match have.get(id) {
            Some(r) => r.clone(),
            None => {
                let t = Instant::now();
                let resp = match engine.decide(body, None) {
                    Ok(v) => v,
                    Err(Refusal::Failed(e)) => return Err(e.context(format!("request {id}"))),
                    Err(e) => {
                        refused += 1;
                        eprintln!("  {id}: refused: {}", e.body());
                        continue;
                    }
                };
                let secs = t.elapsed().as_secs_f64();
                let row = json!({"id": id, "answers": resp["answers"], "usage": resp["usage"], "seconds": (secs * 1000.0).round() / 1000.0, "model_hash": model});
                if let Some(f) = sink.as_mut() {
                    writeln!(f, "{row}")?;
                    f.flush()?;
                }
                seconds += secs;
                tokens += resp["usage"]["input_tokens"].as_u64().unwrap_or(0);
                row
            }
        };
        if let Some(want) = expected.get(id) {
            for (name, w) in want.as_object().context("expected answers")? {
                let (d, flip) = compare_answer(&row["answers"][name], w).with_context(|| format!("{id}:{name}"))?;
                diffs.push(d);
                by_purpose.entry(purpose.clone()).or_default().push(d);
                if w["type"] == "noul" {
                    noul += 1;
                    noul_flips += flip as usize;
                } else {
                    choice += 1;
                    choice_flips += flip as usize;
                }
                if d > worst.0 {
                    worst = (d, format!("{id}:{name}"));
                }
            }
        }
        if (done + 1) % 20 == 0 {
            eprintln!("  {}/{} requests, {:.0}s", done + 1, picked.len(), t0.elapsed().as_secs_f64());
        }
    }
    println!("requests: {} run of {} in the file ({} refused); {tokens} tokens in {seconds:.1}s of device time", picked.len() - refused, rows.len(), refused);
    if diffs.is_empty() {
        return Ok(true);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut sorted = diffs.clone();
    sorted.sort_by(f64::total_cmp);
    let stats = (mean(&diffs), sorted[(sorted.len() * 99 / 100).min(sorted.len() - 1)], worst.0);
    let flips = (noul_flips + choice_flips) as f64 / (noul + choice).max(1) as f64;
    println!(
        "answers: this backend ({}, float{}) against the expected answers{}, per question the largest probability difference",
        engine.device.name(),
        engine.device.caps()?.float_bits,
        expect.map(|p| format!(" in {}", p.file_name().unwrap_or_default().to_string_lossy())).unwrap_or_default()
    );
    println!("  compared {} answers of {} requests: mean {:.5}  p99 {:.5}  max {:.5} ({})", diffs.len(), picked.len() - refused, stats.0, stats.1, stats.2, worst.1);
    for (p, v) in &by_purpose {
        println!("    {:<28} {:>5} answers  mean {:.5}  max {:.5}", if p.is_empty() { "(no purpose)" } else { p }, v.len(), mean(v), v.iter().copied().fold(0.0, f64::max));
    }
    println!(
        "  decisions changed: {} of {} ({:.2}%): noul across 0.5: {noul_flips} of {noul}; choice / score pick: {choice_flips} of {choice}",
        noul_flips + choice_flips,
        noul + choice,
        flips * 100.0
    );
    if diffs.len() < MIN_JUDGED_ANSWERS {
        println!("answers: NOT JUDGED ({} answers; at least {MIN_JUDGED_ANSWERS} are needed for the statistics to mean anything)", diffs.len());
        return Ok(true);
    }
    let ok = judge(stats, flips, &tolerance);
    println!(
        "answers: {}  (held to mean {} / p99 {} / max {} / decisions changed {:.1}%)",
        if ok { "PASS" } else { "FAIL" },
        tolerance.mean,
        tolerance.p99,
        tolerance.max,
        tolerance.flips * 100.0
    );
    Ok(ok)
}

/// (mean, p99, max) and the share of decisions changed, against the holds.
pub fn judge(stats: (f64, f64, f64), flips: f64, t: &Tolerance) -> bool {
    stats.0 <= t.mean && stats.1 <= t.p99 && stats.2 <= t.max && flips <= t.flips
}

/// The token-level view of a request: what `gds tokens` prints and compares
/// with the release's own (`calib/tokens_ref.py`).
pub fn token_view(text: &dyn Text, body: &Value) -> Result<Value, Refusal> {
    let prep = text.prepare(body)?;
    Ok(json!({
        "sequences": prep.sequences.iter().map(|s| json!({"ids": s.ids, "state": s.state_len, "group": s.group, "ends": s.ends})).collect::<Vec<_>>(),
        "readouts": prep.readouts,
    }))
}

/// Dump every request's tokens, or compare them with a reference dump.
pub fn tokens(text: &dyn Text, path: &Path, expect: Option<&Path>, out: Option<&Path>) -> Result<bool> {
    let rows = read_jsonl(path)?;
    let reqs = requests_of(&rows);
    let expected: HashMap<String, Value> = match expect {
        Some(p) => read_jsonl(p)?.into_iter().filter_map(|r| Some((r["id"].as_str()?.to_string(), r))).collect(),
        None => HashMap::new(),
    };
    let mut sink: Option<Box<dyn Write>> = match out {
        Some(p) => Some(Box::new(std::io::BufWriter::new(std::fs::File::create(p)?))),
        None if expect.is_none() => Some(Box::new(std::io::stdout().lock())),
        None => None,
    };
    let (mut same, mut different, mut missing, mut total_tokens, mut refused) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (id, _, body) in &reqs {
        // a request the family refuses is compared as a refusal: the reference marks its own with "refused"
        let view = match token_view(text, body) {
            Ok(v) => v,
            Err(Refusal::Failed(e)) => return Err(e.context(format!("request {id}"))),
            Err(e) => {
                refused += 1;
                json!({"refused": e.body()["error"]["message"]})
            }
        };
        total_tokens += view["sequences"].as_array().map_or(0, |a| a.iter().map(|s| s["ids"].as_array().map_or(0, Vec::len)).sum());
        if let Some(f) = sink.as_mut() {
            match view.get("refused") {
                Some(why) => writeln!(f, "{}", json!({"id": id, "refused": why}))?,
                None => writeln!(f, "{}", json!({"id": id, "sequences": view["sequences"], "readouts": view["readouts"]}))?,
            }
        }
        if expect.is_some() {
            match expected.get(id) {
                None => missing += 1,
                Some(want) if want.get("refused").is_some() == view.get("refused").is_some() && want["sequences"] == view["sequences"] && want["readouts"] == view["readouts"] => {
                    same += 1
                }
                Some(want) => {
                    different += 1;
                    if different <= 5 {
                        let what = match (want.get("refused").is_some(), view.get("refused").is_some()) {
                            (true, false) => "refused by the reference, taken here: tokens",
                            (false, true) => "taken by the reference, refused here: tokens",
                            _ if want["readouts"] != view["readouts"] => "answer tokens",
                            _ => "sequence",
                        };
                        eprintln!("  {id}: {what} differ from the reference");
                    }
                }
            }
        }
    }
    if expect.is_some() {
        println!(
            "tokens: {same} of {} requests identical to the reference ({total_tokens} tokens; {refused} refused here); {different} differ, {missing} not in the reference",
            reqs.len()
        );
        return Ok(different == 0 && missing == 0);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_of_another_model_file_are_refused() {
        let dir = std::env::temp_dir().join(format!("glint-answered-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (model, out) = (dir.join("m.safetensors"), dir.join("out.jsonl"));
        let mut bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let hash = |b: &[u8]| {
            std::fs::write(&model, b).unwrap();
            fingerprint(&model).unwrap()
        };
        let first = hash(&bytes);
        assert_eq!(first, hash(&bytes));
        for at in [0, 8, 500, 991, 992, 999] {
            bytes[at] ^= 1;
            assert_ne!(first, hash(&bytes), "byte {at}");
            bytes[at] ^= 1;
        }
        assert_ne!(first, hash(&bytes[..999]));

        assert!(answered(&out, &first).unwrap().is_empty(), "no file yet");
        std::fs::write(&out, "").unwrap();
        assert!(answered(&out, &first).unwrap().is_empty());
        std::fs::write(&out, format!("{}\n", json!({"id": "a", "answers": {}, "model_hash": first}))).unwrap();
        assert_eq!(answered(&out, &first).unwrap().len(), 1);
        assert!(answered(&out, "0123").unwrap_err().to_string().contains("another model file"));
        std::fs::write(&out, format!("{}\n", json!({"id": "a", "answers": {}}))).unwrap();
        assert!(answered(&out, &first).unwrap_err().to_string().contains("does not say"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn answers_are_judged_by_sample_statistics() {
        let (f32t, f16t) = (Tolerance::for_float_bits(32), Tolerance::for_float_bits(16));
        assert!(f16t.mean > f32t.mean && f16t.max > f32t.max, "half-precision glue is given more room");
        // what a correct float32 run measured, and a correct float16 one
        assert!(judge((0.0052, 0.029, 0.069), 0.0042, &f32t));
        assert!(judge((0.0044, 0.030, 0.032), 0.0, &f16t));
        // a wrong backend: far off on average, or many decisions changed
        assert!(!judge((0.08, 0.4, 0.9), 0.1, &f16t));
        assert!(!judge((0.005, 0.03, 0.07), 0.05, &f32t));
        let t = f32t.with("mean=0.02, flips=0.5").unwrap();
        assert_eq!((t.mean, t.p99, t.flips), (0.02, f32t.p99, 0.5));
        assert!(f32t.with("median=1").is_err());
    }

    #[test]
    fn answers_compare_by_type() {
        let a = json!({"type": "noul", "noul": 0.52});
        let b = json!({"type": "noul", "noul": 0.49});
        let (d, flip) = compare_answer(&a, &b).unwrap();
        assert!((d - 0.03).abs() < 1e-12 && flip);
        let a = json!({"type": "choice", "choice": "x", "probabilities": {"x": 0.6, "y": 0.4}});
        let b = json!({"type": "choice", "choice": "x", "probabilities": {"x": 0.7, "y": 0.3}});
        let (d, flip) = compare_answer(&a, &b).unwrap();
        assert!((d - 0.1).abs() < 1e-12 && !flip);
        let score = |s: f64, p: [f64; 3]| json!({"type": "score", "score": s, "probabilities": {"0": p[0], "1": p[1], "2": p[2]}});
        // a level: another level is another decision, whatever the probabilities
        assert!(compare_answer(&score(1.0, [0.3, 0.3, 0.4]), &score(2.0, [0.3, 0.3, 0.4])).unwrap().1);
        assert!(!compare_answer(&score(1.0, [0.3, 0.3, 0.4]), &score(1.0, [0.4, 0.3, 0.3])).unwrap().1);
        // an expected value: another most probable level is
        assert!(!compare_answer(&score(1.11, [0.29, 0.31, 0.4]), &score(1.1, [0.3, 0.3, 0.4])).unwrap().1);
        assert!(compare_answer(&score(0.99, [0.4, 0.21, 0.39]), &score(1.01, [0.39, 0.21, 0.4])).unwrap().1);
        assert!(compare_answer(&a, &json!({"type": "noul", "noul": 0.5})).is_err());
    }

    #[test]
    fn sample_covers_every_purpose_and_the_longest() {
        let bodies: Vec<Value> = (0..100).map(|i| json!({"state": "x".repeat(i + 1), "questions": {}})).collect();
        let rows: Vec<(String, String, &Value)> =
            bodies.iter().enumerate().map(|(i, b)| (i.to_string(), if i < 90 { "common" } else { "rare" }.to_string(), b)).collect();
        let s = sample(&rows, 20);
        assert!(s.len() >= 20 && s.len() <= 24);
        assert!(s.iter().filter(|i| **i >= 90).count() >= 3, "a rare purpose still gets three");
        assert!(s.contains(&89) && s.contains(&99), "the longest of each purpose is taken");
        assert_eq!(sample(&rows, 0).len(), 100);
    }
}

/// A request's media as the reference dump names it: the pictures' patch rows
/// back to back and their grids `[1, h, w]`, the videos' likewise `[t, h, w]`.
fn pixel_view(prep: &Prepared) -> [(Vec<f32>, Vec<i64>); 2] {
    let mut out = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
    for v in prep.visuals.iter().filter(|v| v.kind != Kind::Audio) {
        let (px, grid) = &mut out[v.kind as usize];
        for f in &v.frames {
            px.extend_from_slice(&f.pixels);
        }
        grid.extend([v.frames.len() as i64, v.frames[0].grid_h as i64, v.frames[0].grid_w as i64]);
    }
    out
}

/// `gds media`: each request's tokens, pixel tensors and mel frames against the release's
/// own processor (`calib/media_ref.py`). Tokens, grids and the pixels of
/// lossless pictures must be equal; a request whose media include a lossy
/// picture (JPEG, named so in the request) may differ by `lossy_levels`
/// 8-bit levels, because two correct JPEG decoders do. A clip's mel frames
/// (`<id>.audio<k>.mel`, [frames, bands]) are held to `mel_tolerance` on
/// every value above the noise of the reference's own float32 transform:
/// values more than 9 decades of power (90 dB) under their clip's loudest are
/// counted and shown, not judged.
pub fn media(text: &dyn Text, path: &Path, expect: &Path, expect_pixels: &Path, lossy_levels: f64, mel_tolerance: f64) -> Result<bool> {
    let rows = read_jsonl(path)?;
    let reqs = requests_of(&rows);
    let expected: HashMap<String, Value> = read_jsonl(expect)?.into_iter().filter_map(|r| Some((r["id"].as_str()?.to_string(), r))).collect();
    let tensors = SafeTensors::open(expect_pixels)?;
    let (mut bad, mut refused, mut tokens, mut values, mut slots) = (0usize, 0usize, 0usize, 0usize, 0usize);
    // per kind (lossless, lossy): requests, differing values, the largest difference in levels
    let mut stats = [(0usize, 0usize, 0f64); 2];
    // clips, values judged, the largest difference among them, values in the reference's noise, the largest there
    let mut heard = (0usize, 0usize, 0f64, 0usize, 0f64);
    for (id, _, body) in &reqs {
        let Some(want) = expected.get(id) else {
            eprintln!("  {id}: not in the reference");
            bad += 1;
            continue;
        };
        let prep = match text.prepare(body) {
            Ok(p) => p,
            Err(Refusal::Failed(e)) => return Err(e.context(format!("request {id}"))),
            Err(e) => {
                refused += 1;
                if want.get("refused").is_none() {
                    eprintln!("  {id}: taken by the reference, refused here: {}", e.body()["error"]["message"]);
                    bad += 1;
                }
                continue;
            }
        };
        if let Some(why) = want.get("refused") {
            eprintln!("  {id}: refused by the reference ({why}), taken here");
            bad += 1;
            continue;
        }
        let sequences: Vec<Value> =
            prep.sequences.iter().map(|s| json!({"ids": s.ids, "state": s.state_len, "group": s.group, "ends": s.ends, "slots": s.slots})).collect();
        // every answer position, and what is read at each (a reference written before typed questions has neither)
        let read: Vec<Value> = prep.slot_readouts.iter().map(|slots| json!(slots.iter().map(|g| &**g).collect::<Vec<_>>())).collect();
        let same_tokens = want["sequences"].as_array().is_some_and(|w| {
            w.len() == sequences.len()
                && w.iter().zip(&sequences).all(|(w, g)| {
                    // the reference's `ends` is each question's first position; its `slots`, when there, say all of them
                    let keys: &[&str] = if w["slots"].is_null() { &["ids", "state", "group", "ends"] } else { &["ids", "state", "group", "slots"] };
                    keys.iter().all(|k| w[*k] == g[*k])
                })
        }) && (want["readouts"].is_null() || want["readouts"] == json!(read));
        slots += prep.sequences.iter().flat_map(|s| &s.slots).map(Vec::len).sum::<usize>();
        tokens += prep.sequences.iter().map(|s| s.ids.len()).sum::<usize>();
        if !same_tokens {
            let (w, g) = (want["sequences"][0]["ids"].as_array().map_or(0, Vec::len), prep.sequences[0].ids.len());
            eprintln!("  {id}: tokens differ from the reference (first sequence: {g} here, {w} there)");
            bad += 1;
            continue;
        }
        let lossy = body.to_string().contains(".jpg");
        let mut worst = 0f64;
        let mut differing = 0usize;
        let mut ok = true;
        for ((px, grid), (pname, gname)) in pixel_view(&prep).iter().zip([("pixel_values", "image_grid_thw"), ("pixel_values_videos", "video_grid_thw")]) {
            let (pname, gname) = (format!("{id}.{pname}"), format!("{id}.{gname}"));
            if px.is_empty() != !tensors.has(&pname) {
                eprintln!("  {id}: {pname} is in one of the two only");
                ok = false;
                continue;
            }
            if px.is_empty() {
                continue;
            }
            let (gb, _) = tensors.bytes(&gname, "I64")?;
            let wgrid: Vec<i64> = gb.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            let wpx = tensors.f32(&pname)?;
            if &wgrid != grid || wpx.len() != px.len() {
                eprintln!("  {id}: grid {grid:?} here, {wgrid:?} in the reference");
                ok = false;
                continue;
            }
            values += px.len();
            for (a, b) in px.iter().zip(&wpx) {
                if a != b {
                    differing += 1;
                    worst = worst.max((*a as f64 - *b as f64).abs() * 127.5);
                }
            }
        }
        for (k, mel) in prep.visuals.iter().filter_map(|v| v.mel.as_ref()).enumerate() {
            let name = format!("{id}.audio{k}.mel");
            if !tensors.has(&name) {
                eprintln!("  {id}: {name} is not in the reference");
                ok = false;
                continue;
            }
            let want = tensors.f32(&name)?;
            if want.len() != mel.values.len() {
                eprintln!("  {id}: clip {k}: {} mel values here, {} in the reference", mel.values.len(), want.len());
                ok = false;
                continue;
            }
            heard.0 += 1;
            let mut worst = 0f64;
            // one unit is four decades of power: 9 decades are 2.25
            let quiet = want.iter().copied().fold(f32::MIN, f32::max) - 2.25;
            for (a, b) in mel.values.iter().zip(&want) {
                let d = (*a as f64 - *b as f64).abs();
                if *b >= quiet {
                    heard.1 += 1;
                    worst = worst.max(d);
                } else {
                    heard.3 += 1;
                    heard.4 = heard.4.max(d);
                }
            }
            heard.2 = heard.2.max(worst);
            if worst > mel_tolerance {
                eprintln!("  {id}: clip {k}: mel values differ from the reference by up to {worst:.2e}");
                ok = false;
            }
        }
        let s = &mut stats[lossy as usize];
        s.0 += 1;
        s.1 += differing;
        s.2 = s.2.max(worst);
        if !ok || worst > if lossy { lossy_levels } else { 0.0 } {
            if ok {
                eprintln!("  {id}: {differing} pixel values differ from the reference, by up to {worst:.3} levels");
            }
            bad += 1;
        }
    }
    println!("media: {} requests, {refused} refused here as in the reference, {tokens} tokens, {slots} answer positions, {values} pixel values compared", reqs.len());
    println!("  lossless pictures: {} requests, {} values differ, largest difference {:.3} levels (must be 0)", stats[0].0, stats[0].1, stats[0].2);
    println!("  lossy pictures:    {} requests, {} values differ, largest difference {:.3} levels (allowed {lossy_levels})", stats[1].0, stats[1].1, stats[1].2);
    if heard.0 > 0 {
        println!("  audio: {} clips, {} mel values, largest difference {:.2e} (allowed {mel_tolerance:.0e}); {} more in the reference's own rounding noise, largest difference {:.2e}", heard.0, heard.1, heard.2, heard.3, heard.4);
    }
    println!("media: {}", if bad == 0 { "PASS" } else { "FAIL" });
    Ok(bad == 0)
}

/// A `.safetensors` file of float32 matrices.
fn write_tensors(path: &Path, tensors: &[(String, [usize; 2], Vec<f32>)]) -> Result<()> {
    let (mut head, mut at) = (serde_json::Map::new(), 0usize);
    for (name, shape, values) in tensors {
        let end = at + values.len() * 4;
        head.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, end]}));
        at = end;
    }
    let mut text = serde_json::to_vec(&head)?;
    text.resize(text.len().next_multiple_of(8), b' ');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| path.display().to_string())?);
    f.write_all(&(text.len() as u64).to_le_bytes())?;
    f.write_all(&text)?;
    for v in tensors.iter().flat_map(|(_, _, values)| values) {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(f.flush()?)
}

/// `gds vision`: the picture, video and audio features of each request's media against the
/// release's float model (`calib/vision_ref.py`), before any language layer.
/// Per request: the relative error of the whole feature matrix
/// (|ours - theirs| / |theirs|, Euclidean), the largest absolute difference
/// and the lowest cosine of any one token's feature row. `out` keeps ours under
/// the reference's names, with each clip's mel frames (`calib/audio_encoder_ref.py` reads those).
/// `features` computes one request's: the engine's model does, or a tower by itself.
#[allow(clippy::type_complexity)]
pub fn vision(text: &dyn Text, features: &dyn Fn(&Prepared) -> Result<Option<(usize, usize, Vec<f32>)>>, path: &Path, expect: &Path, out: Option<&Path>, hold_rel: f64) -> Result<bool> {
    let mut kept: Vec<(String, [usize; 2], Vec<f32>)> = Vec::new();
    let rows = read_jsonl(path)?;
    let reqs = requests_of(&rows);
    let tensors = SafeTensors::open(expect)?;
    let (mut done, mut bad, mut tokens) = (0usize, 0usize, 0usize);
    let (mut worst_rel, mut sum_rel, mut worst_abs, mut worst_cos) = (0f64, 0f64, 0f64, 1f64);
    let mut seconds = 0f64;
    for (id, _, body) in &reqs {
        let prep = match text.prepare(body) {
            Ok(p) => p,
            Err(Refusal::Failed(e)) => return Err(e.context(format!("request {id}"))),
            Err(_) => continue,
        };
        if prep.visuals.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let Some((n, cols, got)) = features(&prep)? else {
            bail!("this model family has no vision features to check");
        };
        seconds += t0.elapsed().as_secs_f64();
        // ours are in media order; the reference keeps the kinds apart
        let mut at = 0;
        let mut ours: [Vec<f32>; 3] = Default::default();
        for v in &prep.visuals {
            let len = v.tokens * cols;
            ours[v.kind as usize].extend_from_slice(&got[at..at + len]);
            at += len;
        }
        if at != n * cols {
            bail!("request {id}: {n} feature rows for {} placeholder tokens", at / cols);
        }
        if out.is_some() {
            for (mine, name) in ours.iter().zip(["image_features", "video_features", "audio_features"]) {
                if !mine.is_empty() {
                    kept.push((format!("{id}.{name}"), [mine.len() / cols, cols], mine.clone()));
                }
            }
            for (k, mel) in prep.visuals.iter().filter_map(|v| v.mel.as_ref()).enumerate() {
                kept.push((format!("{id}.audio{k}.mel"), [mel.frames, mel.values.len() / mel.frames.max(1)], mel.values.clone()));
            }
        }
        let (mut num, mut den, mut abs, mut cos) = (0f64, 0f64, 0f64, 1f64);
        let mut ok = true;
        for (mine, name) in ours.iter().zip(["image_features", "video_features", "audio_features"]) {
            let name = format!("{id}.{name}");
            if mine.is_empty() {
                continue;
            }
            if !tensors.has(&name) {
                eprintln!("  {id}: {name} is not in the reference");
                ok = false;
                continue;
            }
            let want = tensors.f32(&name)?;
            if want.len() != mine.len() {
                eprintln!("  {id}: {} feature values here, {} in the reference", mine.len(), want.len());
                ok = false;
                continue;
            }
            for (a, b) in mine.chunks(cols).zip(want.chunks(cols)) {
                let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                for (x, y) in a.iter().zip(b) {
                    let (x, y) = (*x as f64, *y as f64);
                    num += (x - y) * (x - y);
                    den += y * y;
                    abs = abs.max((x - y).abs());
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
                cos = cos.min(dot / (na.sqrt() * nb.sqrt()).max(1e-30));
            }
            tokens += mine.len() / cols;
        }
        let rel = (num / den.max(1e-30)).sqrt();
        done += 1;
        sum_rel += rel;
        worst_rel = worst_rel.max(rel);
        worst_abs = worst_abs.max(abs);
        worst_cos = worst_cos.min(cos);
        if !ok || !(rel <= hold_rel) {
            eprintln!("  {id}: relative error {rel:.3e}, largest difference {abs:.3e}, lowest cosine {cos:.6}");
            bad += 1;
        }
    }
    if let Some(path) = out {
        write_tensors(path, &kept)?;
    }
    println!("vision: {done} requests with media, {tokens} feature rows, {:.1} s in the encoders", seconds);
    println!(
        "  relative error of the features: mean {:.3e}, worst {worst_rel:.3e} (held to {hold_rel:.1e}); largest absolute difference {worst_abs:.3e}; lowest cosine of a row {worst_cos:.7}",
        sum_rel / done.max(1) as f64
    );
    println!("vision: {}", if bad == 0 && done > 0 { "PASS" } else { "FAIL" });
    Ok(bad == 0 && done > 0)
}
