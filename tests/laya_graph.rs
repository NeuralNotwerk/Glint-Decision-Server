//! The laya family's graph on a backend, with a small synthetic model written
//! here (random integer codes, three trunk layers, two head layers, a
//! feed-forward of 328 padded to 384): needs no model file and no tokenizer.
//!
//! - every level the backend offers gives the stages level's logits (bit for
//!   bit on the reference backend);
//! - several questions in one pass give what one pass per question gives;
//! - a backend that lists no branches is driven one question at a time, and
//!   one without the encoder section is refused by name.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test laya_graph

mod common;

use glint::backend::{Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::laya::graph::{Model, Spec};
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

/// A d1q file under construction.
struct File {
    header: Map<String, Value>,
    data: Vec<u8>,
    groups: Map<String, Value>,
    linears: Map<String, Value>,
    rng: Rng,
}

impl File {
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        self.header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [self.data.len(), self.data.len() + bytes.len()]}));
        self.data.extend_from_slice(bytes);
    }
    fn floats(&mut self, name: &str, shape: &[usize], scale: f32, offset: f32) {
        let v: Vec<u8> = (0..shape.iter().product::<usize>()).flat_map(|_| (offset + scale * self.rng.unit()).to_le_bytes()).collect();
        self.put(&format!("float.{name}"), "F32", shape, &v);
    }
    fn group(&mut self, name: &str, width: usize) {
        let signs: Vec<u8> = (0..width).map(|_| if self.rng.next() & 1 == 0 { 1i8 } else { -1i8 } as u8).collect();
        self.put(&format!("{name}.signs"), "I8", &[width], &signs);
        self.groups.insert(name.into(), json!({"act_bits": 8, "alpha": 0.031, "width": width}));
    }
    /// `rows` rows of random codes, then rows of zero codes up to `padded`.
    fn linear(&mut self, name: &str, input: &str, rows: usize, padded: usize, cols: usize) {
        let codes: Vec<u8> = (0..padded * cols).map(|i| if i < rows * cols { ((self.rng.next() % 256) as i64 - 128) as i8 as u8 } else { 0 }).collect();
        self.put(&format!("{name}.codes"), "I8", &[padded, cols], &codes);
        let scale: Vec<u8> = (0..padded).flat_map(|r| (4e-4f32 + (r % 7) as f32 * 1e-5).to_le_bytes()).collect();
        self.put(&format!("{name}.scale"), "F32", &[padded], &scale);
        self.linears.insert(name.into(), json!({"weight_bits": 8, "shape": [padded, cols], "input": input}));
    }
    fn write(mut self, path: &Path) {
        let manifest = json!({"format": "d1q-1", "family": "laya", "arch": arch(), "model": "tiny", "groups": self.groups, "linears": self.linears});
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
        "model_type": "modernbert", "attention_bias": false, "mlp_bias": false, "norm_bias": false, "hidden_activation": "gelu",
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention"], "num_hidden_layers": 3, "local_attention": 16,
        "hidden_size": 256, "intermediate_size": 328, "num_attention_heads": 4, "norm_eps": 1e-5, "vocab_size": 64,
        "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 160000.0}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}},
        "laya": {"max_len": 512, "head_max_len": 192, "head_layers": 2, "temperature": [1.0, 1.0, 1.0]},
    })
}

fn spec() -> Spec {
    Spec::from_config(&arch(), &arch()["laya"]).unwrap()
}

/// Write a small model in the container layout `calib/laya/pack.py` writes.
fn write_model(path: &Path) {
    let (d, inter, padded) = (256usize, 328usize, 384usize);
    let mut f = File { header: Map::new(), data: Vec::new(), groups: Map::new(), linears: Map::new(), rng: Rng(2027) };
    f.floats("embed.weight", &[64, d], 1.0, 0.0);
    f.floats("type_emb.weight", &[3, d], 0.5, 0.0);
    for name in ["embed_norm.weight", "final_norm.weight", "scorer.0.weight"] {
        f.floats(name, &[d], 0.2, 1.0);
    }
    f.floats("scorer.0.bias", &[d], 0.1, 0.0);
    f.floats("scorer.1.weight", &[d, d], 0.1, 0.0);
    f.floats("scorer.1.bias", &[d], 0.2, 0.0);
    f.floats("scorer.3.weight", &[1, d], 0.3, 0.0);
    f.floats("scorer.3.bias", &[1], 0.5, 0.0);
    for i in 0..3 {
        let l = |s: &str| format!("L{i}.{s}");
        if i > 0 {
            f.floats(&format!("layers.{i}.attn_norm.weight"), &[d], 0.2, 1.0);
        }
        f.floats(&format!("layers.{i}.mlp_norm.weight"), &[d], 0.2, 1.0);
        for (g, width) in [("attn_in", d), ("attn_out", d), ("ffn_in", d), ("ffn_mid", padded)] {
            f.group(&l(g), width);
        }
        f.linear(&l("attn.Wqkv"), &l("attn_in"), 3 * d, 3 * d, d);
        f.linear(&l("attn.Wo"), &l("attn_out"), d, d, d);
        f.linear(&l("mlp.act"), &l("ffn_in"), inter, padded, d);
        f.linear(&l("mlp.gate"), &l("ffn_in"), inter, padded, d);
        f.linear(&l("mlp.Wo"), &l("ffn_mid"), d, d, padded);
    }
    for i in 0..2 {
        let l = |s: &str| format!("H{i}.{s}");
        for (name, n) in [("norm1.weight", d), ("norm2.weight", d)] {
            f.floats(&format!("head.{i}.{name}"), &[n], 0.2, 1.0);
        }
        for (name, n) in [("norm1.bias", d), ("norm2.bias", d), ("in_proj.bias", 3 * d), ("out_proj.bias", d), ("linear1.bias", 4 * d), ("linear2.bias", d)] {
            f.floats(&format!("head.{i}.{name}"), &[n], 0.2, 0.0);
        }
        for (g, width) in [("attn_in", d), ("attn_out", d), ("ffn_in", d), ("ffn_mid", 4 * d)] {
            f.group(&l(g), width);
        }
        f.linear(&l("in_proj"), &l("attn_in"), 3 * d, 3 * d, d);
        f.linear(&l("out_proj"), &l("attn_out"), d, d, d);
        f.linear(&l("linear1"), &l("ffn_in"), 4 * d, 4 * d, d);
        f.linear(&l("linear2"), &l("ffn_mid"), d, d, 4 * d);
    }
    f.write(path);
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
    let path = dir.join("tiny-laya.d1q.safetensors");
    write_model(&path);
    for (build, st) in common::builds(&Device::open(&library(), &options("")).unwrap(), &path) {
        println!("{build}");
        levels_and_ways_agree(&st);
    }
}

fn levels_and_ways_agree(st: &SafeTensors) {

    // questions of 40, 9 and 71 tokens (the window is 8 each way), of types noul, choice, score
    let bounds = [(0usize, 40usize, 2i32), (40, 49, 0), (49, 120, 1)];
    let t = 120usize;
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + i / 9) % 64).collect();
    let mut types = vec![0i32; t];
    let mut group = vec![0i32; t];
    for (k, (a, b, kind)) in bounds.iter().enumerate() {
        types[*a..*b].fill(*kind);
        group[*a..*b].fill(k as i32 + 1);
    }
    let read: [&[i32]; 3] = [&[5, 11], &[42, 45, 47], &[52, 60, 77, 119]];
    let all: Vec<i32> = read.concat();

    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let reference_backend = caps.flags & CAP_REFERENCE != 0;
    let by_rows = |m: &Model| -> Vec<f32> {
        let mut out = Vec::new();
        for ((a, b, _), rows) in bounds.iter().zip(read) {
            let local: Vec<i32> = rows.iter().map(|r| r - *a as i32).collect();
            out.extend(m.forward(&ids[*a..*b], &types[*a..*b], None, &local, None, None).unwrap());
        }
        out
    };
    let mut reference: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let m = match Model::load(&dev, st, spec(), Some(level), true) {
            Ok(m) => m,
            // a backend may offer a level for other families only; the refusal has to say what is missing
            Err(e) => {
                let why = format!("{e:#}");
                assert!(why.contains("does not implement"), "{why}");
                println!("{level:?}: {why}");
                continue;
            }
        };
        let rows = by_rows(&m);
        assert_eq!(rows.len(), 9);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| (v - rows[0]).abs() > 1e-3), "{rows:?}");
        let want = reference.get_or_insert_with(|| rows.clone());
        if reference_backend {
            assert_eq!(&rows, want, "{level:?}: bit for bit the stages level's");
        }
        close(&rows, want, 0.1, &format!("{level:?}, one pass per question, against the first level run"));
        if m.packed {
            let one = m.forward(&ids, &types, Some(&group), &all, None, None).unwrap();
            if reference_backend {
                assert_eq!(one, rows, "{level:?}: one pass, bit for bit the passes of one question each");
            }
            close(&one, &rows, 0.1, &format!("{level:?}: one pass against one per question"));
        }
        ran.push((level, m.packed));
    }
    println!("levels run (level, packed): {ran:?}");
    if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
        assert_eq!(ran, [(Level::Stages, true), (Level::Blocks, true), (Level::Graph, true)]);
        // a question changes nothing in another's answer, and its type and its far tokens change its own
        let m = Model::load(&dev, st, spec(), None, true).unwrap();
        let mut other = ids.clone();
        other[118] = (other[118] + 1) % 64;
        let moved = m.forward(&other, &types, Some(&group), &all, None, None).unwrap();
        let want = reference.as_ref().unwrap();
        assert_eq!(moved[..5], want[..5]);
        assert!(moved[5..].iter().zip(&want[5..]).all(|(a, b)| a != b), "every option of a question sees its last token");
        let mut kinds = types.clone();
        kinds[..40].fill(0);
        assert_ne!(m.forward(&ids, &kinds, Some(&group), &all, None, None).unwrap()[..2], want[..2]);
        // a backend that lists no branches is driven one question at a time
        let chains = Device::open(&library(), &options("report=chains")).unwrap();
        for level in [Level::Stages, Level::Blocks, Level::Graph] {
            let m = Model::load(&chains, st, spec(), Some(level), true).unwrap();
            assert!(!m.packed);
            assert_eq!(&by_rows(&m), want);
        }
        // one without the encoder section is refused, by name
        for report in ["level1", "level3"] {
            let old = Device::open(&library(), &options(&format!("report={report}"))).unwrap();
            // a level 1 backend misses the float operations around the blocks before the blocks
            let blocks = if report == "level1" { "glint_" } else { "GLINT_BLOCK_ENCODER_" };
            for (level, what) in [(None, "the laya family"), (Some(Level::Stages), "glint_activate"), (Some(Level::Blocks), blocks), (Some(Level::Graph), "GLINT_BLOCK_ENCODER_")] {
                let why = format!("{:#}", Model::load(&old, st, spec(), level, true).err().expect("this backend cannot run this model"));
                assert!(why.contains("does not implement") && why.contains(what) && why.contains("laya"), "{report}: {why}");
            }
        }
    }
}

#[test]
fn another_checkpoint_is_refused_and_not_misread() {
    let refused = |k: &str, v: Value| {
        let mut a = arch();
        a[k] = v;
        Spec::from_config(&a, &arch()["laya"]).unwrap_err().to_string()
    };
    assert!(refused("model_type", json!("bert")).contains("ModernBERT"));
    assert!(refused("norm_bias", json!(true)).contains("norm_bias"));
    assert!(refused("hidden_activation", json!("silu")).contains("silu"));
    assert!(refused("num_attention_heads", json!(8)).contains("heads of 64"));
    assert!(refused("num_hidden_layers", json!(4)).contains("3 layer types"));
    assert_eq!((spec().intermediate, spec().layers.clone()), (384, vec![(160000.0, u32::MAX), (10000.0, 8), (10000.0, 8)]));
}
