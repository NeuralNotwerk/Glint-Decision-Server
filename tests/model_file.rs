//! Checks that need a real model: ignored unless asked for.
//!
//!   GLINT_TEST_MODEL=<file.d1q.safetensors> GLINT_TEST_RELEASE=<release folder> \
//!   GLINT_TEST_GOLDEN=<golden file> [GLINT_TEST_FAMILY=d1] [GLINT_TEST_BACKEND=<lib>] [GLINT_TEST_BACKEND_OPT=...] \
//!   cargo test --release --test model_file -- --ignored
//!
//! The same checks as `gds check --golden`, at every level the backend offers.

mod common;

use glint::backend::{Device, CAP_BLOCKS, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::engine::{Engine, Options};
use glint::model::Level;
use std::path::PathBuf;

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

#[test]
#[ignore = "needs a model file, its release folder and its golden file"]
fn golden_file_passes_at_every_level() {
    let lib = std::env::var_os("GLINT_TEST_BACKEND")
        .map(PathBuf::from)
        .unwrap_or_else(|| common::root().join(format!("target/backends/libglint_cpu{}", std::env::consts::DLL_SUFFIX)));
    let dev = Device::open(&lib, &std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_default()).unwrap();
    let caps = dev.caps().unwrap();
    let mut answers = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let family = std::env::var("GLINT_TEST_FAMILY").ok();
        let (files, release) = ([env("GLINT_TEST_MODEL")], env("GLINT_TEST_RELEASE"));
        let engine =
            Engine::load(&dev, &Options { model_files: &files, release: &release, max_tokens: 32768, model_name: None, family: family.as_deref(), level: Some(level), vision: None, audio: None, media: Default::default(), join: Default::default() }).unwrap();
        let report = glint::check::golden(&engine, &env("GLINT_TEST_GOLDEN")).unwrap();
        assert_eq!(report.gemm_mismatches, 0, "{level:?}: integer sums must be bit-exact");
        assert!(report.passed, "{level:?}: golden check failed");
        answers.push((level, report.answer_diff.expect("the golden file records its request")));
    }
    assert!(!answers.is_empty());
    println!("answer difference from the golden run, by level: {answers:?}");
}

/// Where a question after the first leaves what it is as a chain of its own (its state, then the question), for a
/// family that runs a request's questions as branches of one state. Prints, per GEMM input in the order of the pass,
/// how many codes differ on the state's rows and on each question's rows between the request's branched pass and
/// the passes of each question asked alone.
///
///   GLINT_TEST_MODEL=... GLINT_TEST_RELEASE=... GLINT_TEST_REQUEST=<a request of several questions, JSON> \
///   [GLINT_TEST_BACKEND=<lib>] cargo test --release --test model_file -- --ignored --nocapture later_questions
#[test]
#[ignore = "needs a model file, its release folder and a request of several questions"]
fn later_questions_against_their_own_chains() {
    use glint::family::Prepared;
    let lib = std::env::var_os("GLINT_TEST_BACKEND")
        .map(PathBuf::from)
        .unwrap_or_else(|| common::root().join(format!("target/backends/libglint_cpu{}", std::env::consts::DLL_SUFFIX)));
    let dev = Device::open(&lib, &std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_default()).unwrap();
    let (files, release) = ([env("GLINT_TEST_MODEL")], env("GLINT_TEST_RELEASE"));
    let family = std::env::var("GLINT_TEST_FAMILY").ok();
    let o = Options { model_files: &files, release: &release, max_tokens: 32768, model_name: None, family: family.as_deref(), level: Some(Level::Stages), vision: None, audio: None, media: Default::default(), join: Default::default() };
    let engine = Engine::load(&dev, &o).unwrap();
    let body: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(env("GLINT_TEST_REQUEST")).unwrap()).unwrap();
    let body = body.get("request").cloned().unwrap_or(body);
    let model = engine.model.lock().unwrap();
    // every GEMM input of a pass: its name, rows, and codes
    let traced = |prep: &Prepared| {
        let mut seen: Vec<(String, usize, Vec<i8>)> = Vec::new();
        let mut keep = |name: &str, c: &glint::backend::Codes| {
            seen.push((name.to_string(), c.rows, c.read()?.0));
            Ok(())
        };
        let p = model.probabilities(prep, None, Some(&mut keep)).unwrap();
        (seen, p)
    };
    let all = engine.text.prepare(&body).map_err(|_| "the request was refused").unwrap();
    let [seq] = all.sequences.as_slice() else { panic!("a request of one sequence") };
    let n = seq.ends.len();
    assert!(n > 1, "a request of several questions");
    let (whole, p_whole) = traced(&all);
    let questions = body["questions"].as_object().unwrap().clone();
    println!("state of {} rows, {} questions, {} rows in the branched pass", seq.state_len, n, seq.ids.len());
    let mut from = seq.state_len;
    for (k, (name, _)) in all.questions.iter().enumerate() {
        let mut one = body.clone();
        one["questions"] = serde_json::json!({ name.as_str(): questions[name.as_str()].clone() });
        let alone = engine.text.prepare(&one).map_err(|_| "the question alone was refused").unwrap();
        let s = &alone.sequences[0];
        assert_eq!((s.state_len, &s.ids[..s.state_len]), (seq.state_len, &seq.ids[..seq.state_len]), "the same state");
        let own = s.ids.len() - s.state_len;
        assert_eq!(s.ids[s.state_len..], seq.ids[from..from + own], "question {k} holds the same tokens either way");
        let (chain, p_chain) = traced(&alone);
        let gap = p_whole[k].iter().zip(&p_chain[0]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("question {} ({} rows from row {from}): answer differs by {gap:.6}", k + 1, own);
        let mut first = None;
        for (i, ((name, rows, a), (name_b, rows_b, b))) in whole.iter().zip(&chain).enumerate() {
            assert_eq!(name, name_b);
            let (wa, wb) = (a.len() / rows, b.len() / rows_b);
            assert_eq!(wa, wb);
            let state = (0..seq.state_len * wa).filter(|j| a[*j] != b[*j]).count();
            let branch = (0..own * wa).filter(|j| a[from * wa + j] != b[s.state_len * wa + j]).count();
            assert_eq!(state, 0, "{name}: the state's rows are the same either way");
            if branch > 0 && first.is_none() {
                first = Some(i);
                let before = if i > 0 { whole[i - 1].0.as_str() } else { "none" };
                println!("  first input with other codes: {name} (input {i} of {}; the one before it: {before}): {branch} of {} codes, each by {} step at most", whole.len(), own * wa, (0..own * wa).map(|j| (a[from * wa + j] as i32 - b[s.state_len * wa + j] as i32).abs()).max().unwrap());
            }
        }
        if first.is_none() {
            println!("  every code of every input is the same");
        }
        from += own;
    }
}
