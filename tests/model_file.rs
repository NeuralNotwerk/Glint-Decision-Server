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
