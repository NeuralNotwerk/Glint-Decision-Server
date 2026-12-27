//! The bit of every feature and operation flag, read from `kernels/glint_backend.h`: no two flags of
//! one kind share a bit, and the host's constants are the header's. Two branches that each append a
//! flag merge cleanly as text and collide in meaning; this is the test that notices.

use glint::backend::*;
use std::collections::BTreeMap;

fn header_bits(kind: &str) -> BTreeMap<String, u32> {
    let text = include_str!("../kernels/glint_backend.h");
    let prefix = format!("#define GLINT_{kind}_");
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(&prefix) else { continue };
        let mut parts = rest.split_whitespace();
        let name = parts.next().unwrap().to_string();
        let value: String = parts.collect::<Vec<_>>().join(" ");
        let Some(shift) = value.split("<<").nth(1) else { continue };
        let bit: u32 = shift.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap();
        assert!(out.insert(name.clone(), bit).is_none(), "GLINT_{kind}_{name} is defined twice");
    }
    out
}

fn check(kind: &str, host: &[(&str, u64)]) {
    let header = header_bits(kind);
    let mut owner: BTreeMap<u32, &str> = BTreeMap::new();
    for (name, bit) in &header {
        if let Some(other) = owner.insert(*bit, name) {
            panic!("GLINT_{kind}_{name} and GLINT_{kind}_{other} share bit {bit}");
        }
    }
    let names: Vec<&str> = header.keys().map(String::as_str).collect();
    let mut listed: Vec<&str> = host.iter().map(|(n, _)| *n).collect();
    listed.sort();
    assert_eq!(names, listed, "the header's GLINT_{kind}_ flags and this test's list differ: add the new flag to src/backend.rs and here");
    for (name, value) in host {
        assert_eq!(*value, 1u64 << header[*name], "{kind}_{name}: src/backend.rs and the header disagree");
    }
}

#[test]
fn feature_flags_are_distinct_and_the_hosts_match_the_header() {
    check("FEATURE", &[
        ("PRENORM", FEATURE_PRENORM),
        ("BRANCH", FEATURE_BRANCH),
        ("GRAPH_POINTER", FEATURE_GRAPH_POINTER),
        ("GRAPH_FEATURES", FEATURE_GRAPH_FEATURES),
        ("BUFFER_F32", FEATURE_BUFFER_F32),
        ("FULL_ATTENTION", FEATURE_FULL_ATTENTION),
        ("GRAPH_POINTER_LAYERNORM", FEATURE_GRAPH_POINTER_LAYERNORM),
        ("GRAPH_TAPS", FEATURE_GRAPH_TAPS),
    ]);
}

#[test]
fn operation_flags_are_distinct_and_the_hosts_match_the_header() {
    check("OP", &[
        ("ADD", OP_ADD),
        ("LINEAR_BIAS", OP_LINEAR_BIAS),
        ("ATTENTION_ROPE", OP_ATTENTION_ROPE),
        ("GATE", OP_GATE),
        ("GDN", OP_GDN),
        ("POINTER_HEAD", OP_POINTER_HEAD),
        ("MASK_BRANCH", OP_MASK_BRANCH),
        ("GDN_BRANCH", OP_GDN_BRANCH),
        ("SCATTER", OP_SCATTER),
        ("LAYERNORM", OP_LAYERNORM),
        ("GELU", OP_GELU),
        ("MERGE_ROWS", OP_MERGE_ROWS),
        ("CONV2D_GATE", OP_CONV2D_GATE),
        ("ATTENTION_AXIAL", OP_ATTENTION_AXIAL),
    ]);
}
