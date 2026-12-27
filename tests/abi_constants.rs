//! The bit of every feature and operation flag, read from `kernels/glint_backend.h`: no two flags of
//! one kind share a bit, no two block kinds a number, and the host's constants are the header's. Two branches that each append a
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
        ("UNGATED", FEATURE_UNGATED),
        ("GRAPH_SCORER", FEATURE_GRAPH_SCORER),
        ("CAUSAL_F32", FEATURE_CAUSAL_F32),
        ("FLOAT_CODES", FEATURE_FLOAT_CODES),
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
        ("CONV_BRANCH", OP_CONV_BRANCH),
        ("ATTENTION_TABLE", OP_ATTENTION_TABLE),
        ("ACTIVATE", OP_ACTIVATE),
        ("MASK_NEAR", OP_MASK_NEAR),
        ("ROPE_NO_NORM", OP_ROPE_NO_NORM),
        ("CONV2D_DEPTHWISE", OP_CONV2D_DEPTHWISE),
        ("SILU", OP_SILU),
        ("GELU_TANH", OP_GELU_TANH),
        ("ATTENTION_AXES", OP_ATTENTION_AXES),
    ]);
}

/// The small numbers of one kind (`#define GLINT_BLOCK_X 3u`): distinct, and the host's.
fn check_numbers(kind: &str, host: &[(&str, u32)]) {
    let text = include_str!("../kernels/glint_backend.h");
    let prefix = format!("#define GLINT_{kind}_");
    let mut names = BTreeMap::new();
    let mut owner: BTreeMap<u32, &str> = BTreeMap::new();
    for rest in text.lines().filter_map(|l| l.strip_prefix(&prefix)) {
        let mut parts = rest.split_whitespace();
        let (name, value) = (parts.next().unwrap(), parts.next().unwrap());
        let value = value.trim_end_matches('u');
        let value = value.strip_prefix("0x").map_or_else(|| value.parse(), |h| u32::from_str_radix(h, 16)).unwrap();
        if let Some(other) = owner.insert(value, name) {
            panic!("GLINT_{kind}_{name} and GLINT_{kind}_{other} are both {value}");
        }
        names.insert(name, value);
    }
    assert_eq!(names, host.iter().copied().collect(), "the header's GLINT_{kind}_ numbers and this test's list differ: add the new one to src/backend.rs and here");
}

#[test]
fn block_kinds_are_distinct_and_the_hosts_match_the_header() {
    check_numbers("BLOCK", &[
        ("CONV", BLOCK_CONV),
        ("ATTENTION", BLOCK_ATTENTION),
        ("FFN", BLOCK_FFN),
        ("GDN", BLOCK_GDN),
        ("GATED_ATTENTION", BLOCK_GATED_ATTENTION),
        ("CONV_BRANCH", BLOCK_CONV_BRANCH),
        ("PLAIN_ATTENTION", BLOCK_PLAIN_ATTENTION),
        ("ENCODER_ATTENTION", BLOCK_ENCODER_ATTENTION),
        ("ENCODER_FFN", BLOCK_ENCODER_FFN),
    ]);
}

#[test]
fn mask_kinds_are_distinct_and_the_hosts_match_the_header() {
    check_numbers("MASK", &[("SET", MASK_SET), ("WINDOW", MASK_WINDOW), ("BRANCH", MASK_BRANCH), ("NEAR", MASK_NEAR)]);
}

#[test]
fn float_code_numbers_are_distinct_and_the_hosts_match_the_header() {
    check_numbers("ELEMENT", &[("E4M3", ELEMENT_E4M3), ("E5M2", ELEMENT_E5M2), ("E2M1", ELEMENT_E2M1)]);
    check_numbers("SCALE", &[("NONE", SCALE_NONE), ("E8M0", SCALE_E8M0), ("E4M3", SCALE_E4M3)]);
    check_numbers("CODES", &[("E4M3", CODES_E4M3), ("NVFP4", CODES_NVFP4)]);
}
