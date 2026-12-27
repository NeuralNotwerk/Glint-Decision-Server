//! The nemotron family's graph on a backend, with a small synthetic model
//! written here (random integer codes, three layers): needs no model file and
//! no tokenizer.
//!
//! - every level the backend offers gives the stages level's logits (bit for
//!   bit on the CPU reference);
//! - every token sees every token, and the position scales the queries;
//! - a backend without the rotary table or the ungated block is refused by
//!   name, and so is a file whose frequencies are not its configuration's.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test nemotron_graph

mod common;

use glint::backend::{Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::nemotron::graph::{Model, Spec};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("target/backends-test-nemotron");
    let status = std::process::Command::new("make").arg("-C").arg(root.join("kernels/cpu")).arg(format!("OUT={}", out.display())).status().expect("running make");
    assert!(status.success(), "building the CPU backend failed");
    out.join(format!("libglint_cpu{}", std::env::consts::DLL_SUFFIX))
}

fn options(extra: &str) -> String {
    let base = std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_else(|_| if std::env::var_os("GLINT_TEST_BACKEND").is_some() { String::new() } else { "threads=3".into() });
    [base.as_str(), extra].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(";")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }
}

/// A safetensors file under construction.
#[derive(Default)]
struct File {
    header: Map<String, Value>,
    data: Vec<u8>,
}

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

const HEAD: [u32; 5] = [7, 30, 31, 40, 63];

/// The release's shapes in miniature; the query scale starts at position 16, inside the test sequence.
fn arch() -> Value {
    json!({
        "model_type": "ministral3", "is_causal": false, "attention_bias": false, "mlp_bias": false, "tie_word_embeddings": false, "sliding_window": null,
        "hidden_act": "silu", "hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "rms_norm_eps": 1e-5, "vocab_size": 64,
        "rope_parameters": {"rope_type": "yarn", "factor": 16.0, "rope_theta": 5000000.0, "original_max_position_embeddings": 16, "beta_fast": 32.0,
                            "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1},
        "decision": {"head_tokens": HEAD},
    })
}

/// Write a small model in the container layout `calib/nemotron/pack.py` writes.
fn write_model(path: &Path, bend: f32) {
    let (d, inter) = (256usize, 384usize);
    let mut rng = Rng(3105);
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
        let scale: Vec<u8> = (0..rows).flat_map(|r| (6e-4f32 + (r % 7) as f32 * 1e-5).to_le_bytes()).collect();
        f.put(&format!("{name}.scale"), "F32", &[rows], &scale);
        linears.insert(name, json!({"weight_bits": 8, "shape": [rows, cols], "input": input}));
    };
    f.floats("tokens.weight", &[64 + HEAD.len(), d], &mut rng, 1.0, 0.0);
    f.floats("norm.weight", &[d], &mut rng, 0.2, 1.0);
    let inv: Vec<u8> = Spec::from_config(&arch()).unwrap().inv_freq.iter().flat_map(|v| (*v as f32 * bend).to_le_bytes()).collect();
    f.put("float.rope.inv_freq", "F32", &[32], &inv);
    for i in 0..3 {
        let l = |s: &str| format!("L{i}.{s}");
        f.floats(&format!("layers.{i}.input_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        f.floats(&format!("layers.{i}.post_attention_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        group(&mut f, &mut rng, l("attn_in"), d);
        linear(&mut f, &mut rng, l("self_attn.q_proj"), l("attn_in"), 256, d);
        linear(&mut f, &mut rng, l("self_attn.k_proj"), l("attn_in"), 128, d);
        linear(&mut f, &mut rng, l("self_attn.v_proj"), l("attn_in"), 128, d);
        group(&mut f, &mut rng, l("attn_out"), 256);
        linear(&mut f, &mut rng, l("self_attn.o_proj"), l("attn_out"), d, 256);
        group(&mut f, &mut rng, l("ffn_in"), d);
        linear(&mut f, &mut rng, l("mlp.gate_proj"), l("ffn_in"), inter, d);
        linear(&mut f, &mut rng, l("mlp.up_proj"), l("ffn_in"), inter, d);
        group(&mut f, &mut rng, l("ffn_mid"), inter);
        linear(&mut f, &mut rng, l("mlp.down_proj"), l("ffn_mid"), d, inter);
    }
    f.write(path, &json!({"format": "d1q-1", "family": "nemotron", "arch": arch(), "model": "tiny", "groups": groups, "linears": linears}));
}

fn model_file(name: &str, bend: f32) -> SafeTensors {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    write_model(&path, bend);
    SafeTensors::open(&path).unwrap()
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}: logit {i} is {a}, expected {b} (scale {scale})");
    }
}

#[test]
fn every_level_agrees_and_reads_both_ways() {
    model_file("tiny-nemotron.d1q.safetensors", 1.0);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models/tiny-nemotron.d1q.safetensors");
    for (build, st) in common::builds(&Device::open(&library(), &options("")).unwrap(), &path) {
        println!("{build}");
        levels_agree(&st);
    }
}

fn levels_agree(st: &SafeTensors) {
    let spec = || Spec::from_config(&arch()).unwrap();
    let t = 75usize; // the query scale changes four times on the way
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + 3) % 64).collect();
    let read = [40u32, 7, 63];
    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let fused = if caps.flags & CAP_REFERENCE != 0 { 0.0 } else { 0.1 };
    let mut reference: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let m = match Model::load(&dev, st, spec(), Some(level)) {
            Ok(m) => m,
            // a backend may offer a level for other families only; the refusal has to say what is missing
            Err(e) => {
                let why = format!("{e:#}");
                assert!(why.contains("does not implement"), "{why}");
                println!("{level:?}: {why}");
                continue;
            }
        };
        let got = m.forward(&ids, t - 1, &read, None, None).unwrap();
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| v.abs() > 1e-3), "{got:?}");
        close(&got, reference.get_or_insert_with(|| got.clone()), fused, &format!("{level:?} against the first level run"));
        // the FIRST row's logits move when the LAST token changes: attention is not causal
        let first = m.forward(&ids, 0, &read, None, None).unwrap();
        let mut other = ids.clone();
        other[t - 1] = (ids[t - 1] + 1) % 64;
        let moved = m.forward(&other, 0, &read, None, None).unwrap();
        assert!(first.iter().zip(&moved).any(|(a, b)| (a - b).abs() > 1e-4), "{level:?}: {first:?} {moved:?}");
        // a head row the file does not hold is an error, not another row
        assert!(m.forward(&ids, 0, &[8], None, None).unwrap_err().to_string().contains("no head row"));
        ran.push(level);
    }
    println!("levels run: {ran:?}");
    if std::env::var_os("GLINT_TEST_BACKEND").is_some() {
        return;
    }
    assert_eq!(ran, [Level::Stages, Level::Blocks, Level::Graph]);
    // the family sends no branches, so a backend without them serves it all the same
    let chains = Device::open(&library(), &options("report=chains")).unwrap();
    for level in [Level::Stages, Level::Blocks, Level::Graph] {
        let m = Model::load(&chains, st, spec(), Some(level)).unwrap();
        assert_eq!(&m.forward(&ids, t - 1, &read, None, None).unwrap(), reference.as_ref().unwrap());
    }
    // a small attention step gives the same rows
    let mut m = Model::load(&dev, st, spec(), Some(Level::Stages)).unwrap();
    m.attention_rows = 16;
    assert_eq!(&m.forward(&ids, t - 1, &read, None, None).unwrap(), reference.as_ref().unwrap());
    // older backends are refused, by name
    for old in ["report=level1", "report=level2"] {
        let old = Device::open(&library(), &options(old)).unwrap();
        for (level, what) in [(Level::Stages, "glint_attention_prepare_table"), (Level::Blocks, "GLINT_BLOCK_PLAIN_ATTENTION"), (Level::Graph, "GLINT_BLOCK_PLAIN_ATTENTION")] {
            let why = format!("{:#}", Model::load(&old, st, spec(), Some(level)).err().expect("this backend cannot run the family"));
            assert!(why.contains("does not implement") && why.contains(what) && why.contains("nemotron"), "{why}");
        }
    }
    // frequencies that are not the configuration's
    let bent = model_file("tiny-nemotron-bent.d1q.safetensors", 1.001);
    let why = format!("{:#}", Model::load(&dev, &bent, spec(), None).err().expect("another frequency table"));
    assert!(why.contains("inv_freq"), "{why}");
}
