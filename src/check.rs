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
use crate::family::Text;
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
pub const QUANT_STEP_REL: f64 = 2e-3;
/// End to end on the golden request, float32 working precision: the same
/// exact integer sums, different float rounding around them.
pub const GOLDEN_ANSWER_TOL: f64 = 0.01;

pub struct GoldenReport {
    pub gemms: usize,
    pub gemm_mismatches: usize,
    pub quant_max_diff: i32,
    pub quant_worst_fraction: f64,
    pub quant_step_rel: f64,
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
        "choice" | "score" => {
            let (pa, pb) = (got["probabilities"].as_object().context("probabilities")?, want["probabilities"].as_object().context("probabilities")?);
            let mut worst: f64 = 0.0;
            for (k, v) in pb {
                let a = pa.get(k).and_then(Value::as_f64).with_context(|| format!("option {k} missing"))?;
                worst = worst.max((a - v.as_f64().unwrap_or(0.0)).abs());
            }
            let key = if kind == "choice" { "choice" } else { "score" };
            Ok((worst, got[key] != want[key]))
        }
        other => bail!("answer type `{other}` is not compared"),
    }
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

pub fn golden(engine: &Engine, path: &Path) -> Result<GoldenReport> {
    let g = SafeTensors::open(path)?;
    let model = engine.model.lock().unwrap_or_else(|p| p.into_inner());
    let dev = model.device().clone();
    let stages = dev.caps()?.flags & crate::backend::CAP_STAGES != 0;
    let names = model.linear_names();
    let mut report = GoldenReport { gemms: 0, gemm_mismatches: 0, quant_max_diff: 0, quant_worst_fraction: 0.0, quant_step_rel: 0.0, answer_diff: None, passed: true };

    // (a) integer sums from the golden codes; (b) codes from the golden input
    let mut done: HashSet<usize> = HashSet::new();
    for name in &names {
        let (weight, lin, quant) = model.linear(name).expect("listed linear");
        if !g.has(&format!("{name}.acc")) {
            bail!("golden file has no vectors for {name}");
        }
        let codes = g.i8(&format!("{name}.codes"))?;
        let step = g.f32(&format!("{name}.step"))?;
        let rows = step.len();
        let cols = codes.len() / rows;
        let buf = dev.codes(rows, cols, quant.bits)?;
        buf.write(codes, &step)?;
        // the linears stacked into one weight share their input: one GEMM answers all of them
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
        report.gemms += 1;
        if bad > 0 {
            report.gemm_mismatches += 1;
            report.passed = false;
            eprintln!("  FAIL {name}: {bad} of {} integer sums differ", want.len());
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
            for (a, b) in got.iter().zip(codes) {
                let d = (*a as i32 - *b as i32).abs();
                if d != 0 {
                    diff += 1;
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
    println!(
        "golden (a) integer sums: {} of {} GEMMs bit-exact",
        report.gemms - report.gemm_mismatches,
        report.gemms
    );
    println!(
        "golden (b) quantizer from the half-precision input: at most {:.3}% of a GEMM input's codes differ, largest difference {} step, steps within {:.1e} (held to {}%, {} step, {:.0e})",
        report.quant_worst_fraction * 100.0,
        report.quant_max_diff,
        report.quant_step_rel,
        QUANT_MAX_MISMATCH * 100.0,
        QUANT_MAX_CODE_DIFF,
        QUANT_STEP_REL
    );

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
            let want = g.i8(&format!("{lin}.codes"))?;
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
    println!("golden (c) answer: largest probability difference {worst:.6} (held to {GOLDEN_ANSWER_TOL})  got {}", out["answers"]);
    if worst > GOLDEN_ANSWER_TOL {
        report.passed = false;
    }
    Ok(report)
}

/// Run a request file and report drift from expected answers. Returns false
/// when a tolerance was given and exceeded.
pub fn requests(engine: &Engine, path: &Path, expect: Option<&Path>, out: Option<&Path>, take: usize, max_diff: Option<f64>) -> Result<bool> {
    let rows = read_jsonl(path)?;
    let reqs = requests_of(&rows);
    let picked = sample(&reqs, take);
    let expected: HashMap<String, Value> = match expect {
        Some(p) => read_jsonl(p)?.into_iter().filter_map(|r| Some((r["id"].as_str()?.to_string(), r["answers"].clone()))).collect(),
        None => HashMap::new(),
    };
    // resume: answers already in the output file are read back, not recomputed
    let mut have: HashMap<String, Value> = HashMap::new();
    if let Some(p) = out.filter(|p| p.is_file()) {
        for r in read_jsonl(p)? {
            if let Some(id) = r["id"].as_str() {
                have.insert(id.to_string(), r.clone());
            }
        }
    }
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
                let row = json!({"id": id, "answers": resp["answers"], "usage": resp["usage"], "seconds": (secs * 1000.0).round() / 1000.0});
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
    println!(
        "answers compared: {}  mean |dp| {:.5}  p99 {:.5}  max {:.5} ({})",
        diffs.len(),
        mean(&diffs),
        sorted[(sorted.len() * 99 / 100).min(sorted.len() - 1)],
        worst.0,
        worst.1
    );
    for (p, v) in &by_purpose {
        println!("  {:<28} {:>5} answers  mean {:.5}  max {:.5}", if p.is_empty() { "(no purpose)" } else { p }, v.len(), mean(v), v.iter().copied().fold(0.0, f64::max));
    }
    println!("decision changes: noul crossing 0.5: {noul_flips} of {noul}; choice / score pick: {choice_flips} of {choice}");
    Ok(max_diff.is_none_or(|tol| worst.0 <= tol))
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
    let (mut same, mut different, mut missing, mut total_tokens) = (0usize, 0usize, 0usize, 0usize);
    for (id, _, body) in &reqs {
        let view = token_view(text, body).map_err(|e| anyhow!("request {id}: {}", e.body()))?;
        total_tokens += view["sequences"].as_array().map_or(0, |a| a.iter().map(|s| s["ids"].as_array().map_or(0, Vec::len)).sum());
        if let Some(f) = sink.as_mut() {
            writeln!(f, "{}", json!({"id": id, "sequences": view["sequences"], "readouts": view["readouts"]}))?;
        }
        if expect.is_some() {
            match expected.get(id) {
                None => missing += 1,
                Some(want) if want["sequences"] == view["sequences"] && want["readouts"] == view["readouts"] => same += 1,
                Some(want) => {
                    different += 1;
                    if different <= 5 {
                        let what = if want["readouts"] != view["readouts"] { "answer tokens" } else { "sequence" };
                        eprintln!("  {id}: {what} differ from the reference");
                    }
                }
            }
        }
    }
    if expect.is_some() {
        println!("tokens: {same} of {} requests identical to the reference ({total_tokens} tokens); {different} differ, {missing} not in the reference", reqs.len());
        return Ok(different == 0 && missing == 0);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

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
