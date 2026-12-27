//! The lfm2 family's graph on a backend, with a small synthetic model written
//! here (random integer codes, four layers): needs no model file and no
//! tokenizer.
//!
//! - every level the backend offers gives the stages level's logits;
//! - one branched pass gives what one causal row per question gives, on the
//!   CPU reference backend to the bit;
//! - a backend that lists no branches is driven row by row; one without the
//!   pre-norm blocks is driven at the stages level; one that lists nothing
//!   beyond feature level 1 is refused by name.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test lfm2_graph

mod common;

use glint::backend::{Device, CAP_BLOCKS, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::lfm2::graph::{Model, Spec};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("target/backends-test");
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

const LAYERS: [&str; 4] = ["conv", "full_attention", "conv", "conv"];

fn arch() -> Value {
    json!({"model_type": "lfm2_vl", "text_config": {
        "model_type": "lfm2", "layer_types": LAYERS, "num_hidden_layers": 4, "hidden_size": 256, "intermediate_size": 384,
        "block_auto_adjust_ff_dim": false, "num_attention_heads": 4, "num_key_value_heads": 2, "conv_L_cache": 3, "norm_eps": 1e-5,
        "vocab_size": 64, "tie_word_embeddings": true, "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    }})
}

/// Write a small model in the container layout `calib/lfm2/pack.py` writes.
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
    f.floats("embedding_norm.weight", &[d], &mut rng, 0.2, 1.0);
    for (i, kind) in LAYERS.iter().enumerate() {
        let l = |s: &str| format!("L{i}.{s}");
        let p = |s: &str| format!("layers.{i}.{s}");
        f.floats(&p("operator_norm.weight"), &[d], &mut rng, 0.2, 1.0);
        f.floats(&p("ffn_norm.weight"), &[d], &mut rng, 0.2, 1.0);
        if *kind == "conv" {
            group(&mut f, &mut rng, l("conv_in"), d);
            linear(&mut f, &mut rng, l("conv.in_proj"), l("conv_in"), 3 * d, d);
            group(&mut f, &mut rng, l("conv_out"), d);
            linear(&mut f, &mut rng, l("conv.out_proj"), l("conv_out"), d, d);
            f.floats(&p("conv.conv.weight"), &[d, 3], &mut rng, 0.6, 0.0);
        } else {
            group(&mut f, &mut rng, l("attn_in"), d);
            linear(&mut f, &mut rng, l("self_attn.q_proj"), l("attn_in"), 256, d);
            linear(&mut f, &mut rng, l("self_attn.k_proj"), l("attn_in"), 128, d);
            linear(&mut f, &mut rng, l("self_attn.v_proj"), l("attn_in"), 128, d);
            group(&mut f, &mut rng, l("attn_out"), 256);
            linear(&mut f, &mut rng, l("self_attn.out_proj"), l("attn_out"), d, 256);
            f.floats(&p("self_attn.q_layernorm.weight"), &[64], &mut rng, 0.2, 1.0);
            f.floats(&p("self_attn.k_layernorm.weight"), &[64], &mut rng, 0.2, 1.0);
        }
        group(&mut f, &mut rng, l("ffn_in"), d);
        linear(&mut f, &mut rng, l("feed_forward.w1"), l("ffn_in"), inter, d);
        linear(&mut f, &mut rng, l("feed_forward.w3"), l("ffn_in"), inter, d);
        group(&mut f, &mut rng, l("ffn_mid"), inter);
        linear(&mut f, &mut rng, l("feed_forward.w2"), l("ffn_mid"), d, inter);
    }
    f.write(path, &json!({"format": "d1q-1", "family": "lfm2", "arch": arch(), "model": "tiny", "groups": groups, "linears": linears}));
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}: logit {i} is {a}, expected {b} (scale {scale})");
    }
}

#[test]
fn every_level_and_both_ways_of_running_a_request_agree() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-lfm2.d1q.safetensors");
    write_model(&path);
    for (build, st) in common::builds(&Device::open(&library(), &options("")).unwrap(), &path) {
        println!("{build}");
        levels_and_ways_agree(&st);
    }
}

fn levels_and_ways_agree(st: &SafeTensors) {
    let spec = || Spec::from_config(&arch()).unwrap();

    // a state of 70 tokens, then questions of 12, 1 and 9 tokens: the taps of the second and of the
    // first rows of the others reach back into the state
    let (state_len, t) = (70usize, 92usize);
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + 3) % 64).collect();
    let group: Vec<i32> = (0..t).map(|i| if i < 70 { -1 } else if i < 82 { 1 } else if i < 83 { 2 } else { 3 }).collect();
    let bounds = [(70usize, 82usize), (82, 83), (83, 92)];
    let slots: Vec<i32> = bounds.iter().map(|(_, e)| *e as i32 - 1).collect();
    let tokens = [5, 9, 11, 40];

    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let cpu = std::env::var_os("GLINT_TEST_BACKEND").is_none();
    let fused = if cpu { 0.0 } else { 0.1 };
    let by_rows = |m: &Model| -> Vec<f32> {
        let mut out = Vec::new();
        for (b0, b1) in bounds {
            let row: Vec<i32> = ids[..state_len].iter().chain(&ids[b0..b1]).copied().collect();
            out.extend(m.forward(&row, None, &[row.len() as i32 - 1], &tokens, None, None, None).unwrap());
        }
        out
    };
    let mut reference: Option<Vec<f32>> = None;
    let mut pictured: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let m = match Model::load(&dev, st, spec(), Some(level), true) {
            Ok(m) => m,
            Err(e) => {
                let why = format!("{e:#}");
                assert!(!cpu && why.contains("does not implement"), "{why}");
                println!("{level:?}: {why}");
                continue;
            }
        };
        let rows = by_rows(&m);
        assert_eq!(rows.len(), 12);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| v.abs() > 1e-3), "{rows:?}");
        // the questions differ, so rows mixed up between them would show
        assert!(rows[..4] != rows[4..8] && rows[4..8] != rows[8..], "{rows:?}");
        let want = reference.get_or_insert_with(|| rows.clone());
        close(&rows, want, fused, &format!("{level:?}, one row per question, against the first level run"));
        if m.branched {
            let one = m.forward(&ids, Some((state_len, &group)), &slots, &tokens, None, None, None).unwrap();
            close(&one, &rows, fused, &format!("{level:?}: one branched pass against one row per question"));
            // rows of a picture in the state: the levels agree on them, in one pass and in rows, and they are read
            let at = [3i32, 4, 5, 40];
            let seen = dev.buffer(4, 256).unwrap();
            seen.write(&(0..4 * 256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 60.0).collect::<Vec<_>>()).unwrap();
            let with = m.forward(&ids, Some((state_len, &group)), &slots, &tokens, Some((&seen, &at)), None, None).unwrap();
            let want = pictured.get_or_insert_with(|| with.clone());
            close(&with, want, fused, &format!("{level:?}, with a picture, against the first level run"));
            assert!(with.iter().zip(&one).any(|(a, b)| (a - b).abs() > 1e-2), "the picture's rows were not read");
            let row: Vec<i32> = ids[..82].to_vec();
            let alone = m.forward(&row, None, &[81], &tokens, Some((&seen, &at)), None, None).unwrap();
            close(&alone, &with[..4], fused, &format!("{level:?}: a picture's request in one row"));
            assert!(m.forward(&row, None, &[81], &tokens, Some((&seen, &at[..3])), None, None).is_err());
        }
        ran.push((level, m.branched));
    }
    println!("levels run (level, branched): {ran:?}");
    if cpu {
        assert_eq!(ran, [(Level::Stages, true), (Level::Blocks, true), (Level::Graph, true)]);
        // a backend that lists no branches is driven one row per question
        let chains = Device::open(&library(), &options("report=chains")).unwrap();
        for level in [Level::Stages, Level::Blocks, Level::Graph] {
            let m = Model::load(&chains, st, spec(), Some(level), true).unwrap();
            assert!(!m.branched);
            close(&by_rows(&m), reference.as_ref().unwrap(), 0.0, "a backend without branches");
        }
        // one from before this family still runs it from the stage operations it has
        let before = Device::open(&library(), &options("report=level2")).unwrap();
        let float = st.metadata["manifest"].contains("weight_kind");
        match Model::load(&before, st, spec(), None, true) {
            Ok(m) => {
                assert!(!float && m.level == Level::Stages && !m.branched, "{:?} {}", m.level, m.branched);
                close(&by_rows(&m), reference.as_ref().unwrap(), 0.0, "a backend without this family's operations");
            }
            // such a backend has no float codes either, and is refused by the format's name
            Err(e) => assert!(float && format!("{e:#}").contains("fp"), "{e:#}"),
        }
        // one that lists nothing beyond feature level 1 is refused, by name
        let old = Device::open(&library(), &options("report=level1")).unwrap();
        for level in [None, Some(Level::Stages), Some(Level::Blocks), Some(Level::Graph)] {
            let why = format!("{:#}", Model::load(&old, st, spec(), level, true).err().expect("a level 1 backend cannot run this model"));
            println!("{why}");
            assert!(why.contains("feature level 1") && why.contains("does not implement") && why.contains("lfm2"), "{why}");
        }
    }
}
