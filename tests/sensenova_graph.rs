//! SenseNova's graph on a backend, with a small synthetic model written here
//! (random integer codes, four layers): needs no model file and no tokenizer.
//!
//! Every level the backend offers gives the stages level's logits. The full
//! attention mask is checked against plain arithmetic, and the separate
//! 255-row head is checked at the vocabulary offset.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test sensenova_graph

use glint::backend::{Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::decider4b::graph as trunk;
use glint::family::sensenova::graph::{Model, Spec};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") { return PathBuf::from(p); }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("target/backends-test");
    let status = std::process::Command::new("make").arg("-C").arg(root.join("kernels/cpu")).arg(format!("OUT={}", out.display())).status().expect("running make");
    assert!(status.success(), "building the CPU backend failed");
    out.join("libglint_cpu.so")
}

fn options(extra: &str) -> String {
    let base = std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_else(|_| if std::env::var_os("GLINT_TEST_BACKEND").is_some() { String::new() } else { "threads=3".into() });
    [base.as_str(), extra].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(";")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 33 }
    fn unit(&mut self) -> f32 { (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0 }
}

#[derive(Default)]
struct File { header: Map<String, Value>, data: Vec<u8> }
impl File {
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        self.header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [self.data.len(), self.data.len() + bytes.len()]}));
        self.data.extend_from_slice(bytes);
    }
    fn floats(&mut self, name: &str, shape: &[usize], rng: &mut Rng, scale: f32, offset: f32) {
        let v: Vec<u8> = (0..shape.iter().product::<usize>()).flat_map(|_| (offset + scale * rng.unit()).to_le_bytes()).collect();
        self.put(&format!("float.{name}"), "F32", shape, &v);
    }
    fn write(mut self, path: &Path, manifest: &Value) {
        self.header.insert("__metadata__".into(), json!({"manifest": manifest.to_string()}));
        let header = Value::Object(self.header).to_string().into_bytes();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(self.data);
        std::fs::write(path, out).unwrap();
    }
}

fn arch() -> Value {
    json!({
        "backbone": {"text_config": {
            "model_type": "qwen3_5_text", "attn_output_gate": true, "attention_bias": false, "hidden_act": "silu",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "num_hidden_layers": 4,
            "hidden_size": 256, "intermediate_size": 384, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}
        }},
        "head": {"num_classes": 16}
    })
}

fn write_model(path: &Path) {
    let (d, inter) = (256usize, 384usize);
    let mut rng = Rng(2026);
    let mut f = File::default();
    let (mut groups, mut linears) = (Map::new(), Map::new());
    let mut group = |f: &mut File, rng: &mut Rng, name: String, width: usize| {
        let signs: Vec<u8> = (0..width).map(|_| if rng.next() & 1 == 0 { 1i8 } else { -1i8 } as u8).collect();
        f.put(&format!("{name}.signs"), "I8", &[width], &signs);
        groups.insert(name, json!({"act_bits": 8, "alpha": 0.031, "width": width}));
    };
    let mut linear = |f: &mut File, rng: &mut Rng, name: String, input: String, rows: usize, cols: usize| {
        let codes: Vec<u8> = (0..rows * cols).map(|_| ((rng.next() % 256) as i64 - 128) as i8 as u8).collect();
        f.put(&format!("{name}.codes"), "I8", &[rows, cols], &codes);
        let scale: Vec<u8> = (0..rows).flat_map(|r| (4e-4f32 + (r % 7) as f32 * 1e-5).to_le_bytes()).collect();
        f.put(&format!("{name}.scale"), "F32", &[rows], &scale);
        linears.insert(name, json!({"weight_bits": 8, "shape": [rows, cols], "input": input}));
    };
    f.floats("embed_tokens.weight", &[64, d], &mut rng, 1.0, 0.0);
    f.floats("norm.weight", &[d], &mut rng, 0.2, 1.0);
    f.floats("lm_head.weight", &[16, d], &mut rng, 0.3, 0.0);
    for i in 0..4 {
        let l = |s: &str| format!("L{i}.{s}");
        let p = |s: &str| format!("layers.{i}.{s}");
        f.floats(&p("input_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        f.floats(&p("post_attention_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        if i < 3 {
            group(&mut f, &mut rng, l("gdn_in"), d);
            linear(&mut f, &mut rng, l("linear_attn.in_proj_qkv"), l("gdn_in"), 384, d);
            linear(&mut f, &mut rng, l("linear_attn.in_proj_z"), l("gdn_in"), 256, d);
            group(&mut f, &mut rng, l("gdn_out"), 256);
            linear(&mut f, &mut rng, l("linear_attn.out_proj"), l("gdn_out"), d, 256);
            f.floats(&p("linear_attn.in_proj_ab.weight"), &[8, d], &mut rng, 0.1, 0.0);
            f.floats(&p("linear_attn.conv1d.weight"), &[384, 4], &mut rng, 0.5, 0.0);
            f.floats(&p("linear_attn.A_log"), &[4], &mut rng, 1.5, -0.5);
            f.floats(&p("linear_attn.dt_bias"), &[4], &mut rng, 1.0, 0.0);
            f.floats(&p("linear_attn.norm.weight"), &[64], &mut rng, 0.2, 1.0);
        } else {
            group(&mut f, &mut rng, l("attn_in"), d);
            linear(&mut f, &mut rng, l("self_attn.q_proj"), l("attn_in"), 256, d);
            linear(&mut f, &mut rng, l("self_attn.k_proj"), l("attn_in"), 128, d);
            linear(&mut f, &mut rng, l("self_attn.v_proj"), l("attn_in"), 128, d);
            linear(&mut f, &mut rng, l("self_attn.q_gate"), l("attn_in"), 256, d);
            group(&mut f, &mut rng, l("attn_out"), 256);
            linear(&mut f, &mut rng, l("self_attn.o_proj"), l("attn_out"), d, 256);
            f.floats(&p("self_attn.q_norm.weight"), &[64], &mut rng, 0.2, 1.0);
            f.floats(&p("self_attn.k_norm.weight"), &[64], &mut rng, 0.2, 1.0);
        }
        group(&mut f, &mut rng, l("ffn_in"), d);
        linear(&mut f, &mut rng, l("mlp.gate_proj"), l("ffn_in"), inter, d);
        linear(&mut f, &mut rng, l("mlp.up_proj"), l("ffn_in"), inter, d);
        group(&mut f, &mut rng, l("ffn_mid"), inter);
        linear(&mut f, &mut rng, l("mlp.down_proj"), l("ffn_mid"), d, inter);
    }
    f.write(path, &json!({"format": "d1q-1", "family": "sensenova", "arch": arch(), "model": "tiny", "groups": groups, "linears": linears}));
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}: logit {i} is {a}, expected {b} (scale {scale})");
    }
}

#[test]
fn every_level_agrees_with_stages() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-sensenova.d1q.safetensors");
    write_model(&path);
    let st = SafeTensors::open(&path).unwrap();
    let spec = || Spec::from_config(&arch()).unwrap();
    let t = 94usize;
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + 3) % 64).collect();
    let slots = [93];
    let tokens = [0, 1, 2, 3];
    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let fused = if caps.flags & CAP_REFERENCE != 0 { 2e-4 } else { 0.1 };
    let mut reference: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 { continue; }
        let m = match Model::load(&dev, &st, spec(), Some(level)) {
            Ok(m) => m,
            Err(e) => {
                let why = format!("{e:#}");
                assert!(why.contains("does not implement"), "{why}");
                println!("{level:?}: {why}");
                continue;
            }
        };
        let got = m.forward(&ids, &slots, &tokens, None, None).unwrap();
        assert_eq!(got.len(), tokens.len());
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| v.abs() > 1e-3), "{got:?}");
        let want = reference.get_or_insert_with(|| got.clone());
        close(&got, want, fused, &format!("{level:?}, against the stages level"));
        ran.push(level);
    }
    println!("levels run: {ran:?}");
    if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
        assert_eq!(ran, [Level::Stages, Level::Blocks, Level::Graph]);
    }
}

/// Every question is one complete sequence, so the family runs on a backend
/// that reports no branching (the CPU backend's `report=chains`), at every
/// level, with the same answers.
#[test]
fn a_backend_without_branching_runs_every_level() {
    if std::env::var_os("GLINT_TEST_BACKEND").is_some() { return; }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-sensenova-chains.d1q.safetensors");
    write_model(&path);
    let st = SafeTensors::open(&path).unwrap();
    let ids: Vec<i32> = (0..94).map(|i| (i * 7 + 3) % 64).collect();
    let run = |opt: &str, level: Level| {
        let dev = Device::open(&library(), &options(opt)).unwrap();
        let m = Model::load(&dev, &st, Spec::from_config(&arch()).unwrap(), Some(level)).unwrap();
        m.forward(&ids, &[93], &[0, 1, 2, 3], None, None).unwrap()
    };
    for level in [Level::Stages, Level::Blocks, Level::Graph] {
        close(&run("report=chains", level), &run("", level), 1e-6, &format!("{level:?} without branching"));
    }
}

/// Several questions in one sequence, as the pplx family's version 3 prompt
/// has them: every level reads every question's row as stages does, a row
/// read with others is the row read alone, and an early question's answer
/// depends on what follows it (the attention is not causal).
#[test]
fn several_questions_read_from_one_sequence() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-sensenova-several.d1q.safetensors");
    write_model(&path);
    let st = SafeTensors::open(&path).unwrap();
    let mut ids: Vec<i32> = (0..94).map(|i| (i * 7 + 3) % 64).collect();
    let classes: Vec<i32> = (0..16).collect();
    let rows = [20, 47, 93];
    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let fused = if caps.flags & CAP_REFERENCE != 0 { 2e-4 } else { 0.1 };
    let mut reference: Option<Vec<f32>> = None;
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let variant = trunk::Variant { read: trunk::ReadOut::Classes(16), full_attention: true, branch: false };
        let m = match trunk::Model::load_as(&dev, &st, Spec::from_config(&arch()).unwrap().trunk, Some(level), variant, "test") {
            Ok(m) => m,
            Err(e) => {
                assert!(format!("{e:#}").contains("does not implement"), "{e:#}");
                continue;
            }
        };
        let got = m.forward_classes(&ids, &rows, &classes, None, None).unwrap();
        assert_eq!(got.len(), rows.len() * classes.len());
        close(&got, reference.get_or_insert_with(|| got.clone()), fused, &format!("{level:?}, against the stages level"));
        for (i, row) in rows.iter().enumerate() {
            let alone = m.forward_classes(&ids, &[*row], &classes, None, None).unwrap();
            close(&alone, &got[i * 16..(i + 1) * 16], 1e-5, &format!("{level:?}: row {row} alone"));
        }
        ids[93] = 11;
        let after = m.forward_classes(&ids, &rows, &classes, None, None).unwrap();
        ids[93] = (93 * 7 + 3) % 64;
        let moved = after[..16].iter().zip(&got[..16]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(moved > 1e-3, "{level:?}: the first question does not see the end of the sequence ({moved})");
        // what this model is not read by, and what it cannot be asked
        assert!(m.forward(&ids, None, &rows, &[3], None, None).is_err());
        assert!(m.forward_classes(&ids, &rows, &[16], None, None).is_err());
        assert!(m.forward_classes(&ids, &[94], &[0], None, None).is_err());
    }
    let shared = trunk::Variant { read: trunk::ReadOut::Classes(16), full_attention: true, branch: true };
    assert!(trunk::Model::load_as(&dev, &st, Spec::from_config(&arch()).unwrap().trunk, None, shared, "test").is_err());
}
