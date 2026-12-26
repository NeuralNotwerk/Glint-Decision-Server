//! The decider4b family's graph on a backend, with a small synthetic model
//! written here (random integer codes, four layers): needs no model file and
//! no tokenizer. The strands family runs the same graph at other sizes with
//! a layer norm in front of the pointer head: the second model here.
//!
//! - every level the backend offers gives the stages level's logits;
//! - one branched pass gives what one causal row per question gives;
//! - a backend that lists no branches is driven row by row, and one that
//!   lists nothing beyond feature level 1 is refused by name.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test decider4b_graph

use glint::backend::{Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::decider4b::graph::{Model, Spec};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    // the tests run in parallel: one of them builds
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT.get_or_init(build).clone()
}

fn build() -> PathBuf {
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

/// The two shapes tested: decider4b's (twice as many value heads as key
/// heads, attention last), and strands' (as many of each, a layer norm in
/// front of the head; here also with attention first and an odd layer count).
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Decider4b,
    Strands,
}
use Shape::*;

impl Shape {
    fn family(self) -> &'static str {
        match self {
            Decider4b => "decider4b",
            Strands => "strands",
        }
    }
    fn full_attention(self) -> &'static [bool] {
        match self {
            Decider4b => &[false, false, false, true],
            Strands => &[true, false, false, false, true],
        }
    }
    /// (key heads, value head width): 4 value heads and key heads of 32 in both.
    fn gdn(self) -> (usize, usize) {
        match self {
            Decider4b => (2, 64),
            Strands => (4, 32),
        }
    }
}

fn arch(shape: Shape) -> Value {
    let kinds: Vec<&str> = shape.full_attention().iter().map(|a| if *a { "full_attention" } else { "linear_attention" }).collect();
    let (hk, dv) = shape.gdn();
    json!({
        "model_type": "qwen3_5_text", "attn_output_gate": true, "attention_bias": false, "hidden_act": "silu",
        "layer_types": kinds, "num_hidden_layers": kinds.len(),
        "hidden_size": 256, "intermediate_size": 384, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "linear_num_key_heads": hk, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": dv, "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6, "vocab_size": 64,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        "decider": {"temperature": 1.0},
    })
}

/// Write a small model in the container layout `calib/decider4b/pack.py` writes.
fn write_model(path: &Path, shape: Shape) {
    let ((hk, dv), values) = (shape.gdn(), 4 * shape.gdn().1);
    let conv = 2 * hk * 32 + values;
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
    for (name, shape) in [("pointer.q.weight", vec![16, d]), ("pointer.q.bias", vec![16]), ("pointer.k.weight", vec![16, d]), ("pointer.k.bias", vec![16])] {
        f.floats(name, &shape, &mut rng, 0.3, 0.0);
    }
    if shape == Strands {
        f.floats("pointer.norm.weight", &[d], &mut rng, 0.3, 1.0);
        f.floats("pointer.norm.bias", &[d], &mut rng, 0.3, 0.0);
    }
    for (i, attention) in shape.full_attention().iter().enumerate() {
        let l = |s: &str| format!("L{i}.{s}");
        let p = |s: &str| format!("layers.{i}.{s}");
        f.floats(&p("input_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        f.floats(&p("post_attention_layernorm.weight"), &[d], &mut rng, 0.2, 1.0);
        if !attention {
            group(&mut f, &mut rng, l("gdn_in"), d);
            linear(&mut f, &mut rng, l("linear_attn.in_proj_qkv"), l("gdn_in"), conv, d);
            linear(&mut f, &mut rng, l("linear_attn.in_proj_z"), l("gdn_in"), values, d);
            group(&mut f, &mut rng, l("gdn_out"), values);
            linear(&mut f, &mut rng, l("linear_attn.out_proj"), l("gdn_out"), d, values);
            f.floats(&p("linear_attn.in_proj_ab.weight"), &[8, d], &mut rng, 0.1, 0.0);
            f.floats(&p("linear_attn.conv1d.weight"), &[conv, 4], &mut rng, 0.5, 0.0);
            f.floats(&p("linear_attn.A_log"), &[4], &mut rng, 1.5, -0.5);
            f.floats(&p("linear_attn.dt_bias"), &[4], &mut rng, 1.0, 0.0);
            f.floats(&p("linear_attn.norm.weight"), &[dv], &mut rng, 0.2, 1.0);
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
    f.write(path, &json!({"format": "d1q-1", "family": shape.family(), "arch": arch(shape), "model": "tiny", "groups": groups, "linears": linears}));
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
    agree(Decider4b);
}

#[test]
fn a_head_with_a_layer_norm_agrees_too() {
    agree(Strands);
}

fn agree(shape: Shape) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("tiny-{}.d1q.safetensors", shape.family()));
    write_model(&path, shape);
    let st = SafeTensors::open(&path).unwrap();
    let spec = || Spec::from_config(&arch(shape)).unwrap();

    // a state of 70 tokens (longer than the reference model's chunk of 64), then questions of 12, 3 and 9 tokens
    let (state_len, t) = (70usize, 94usize);
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + 3) % 64).collect();
    let group: Vec<i32> = (0..t).map(|i| if i < 70 { -1 } else if i < 82 { 1 } else if i < 85 { 2 } else { 3 }).collect();
    // per question: its decide row (the last), then its option rows
    let read = [81, 75, 79, 84, 83, 93, 87, 89, 91];
    let counts = [3u32, 2, 4];
    let bounds = [(70usize, 82usize), (82, 85), (85, 94)];

    let dev = Device::open(&library(), &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let fused = if caps.flags & CAP_REFERENCE != 0 { 2e-4 } else { 0.1 };
    let by_rows = |m: &Model| -> Vec<f32> {
        let (mut out, mut at) = (Vec::new(), 0);
        for (k, (b0, b1)) in bounds.iter().enumerate() {
            let row: Vec<i32> = ids[..state_len].iter().chain(&ids[*b0..*b1]).copied().collect();
            let n = counts[k] as usize;
            let local: Vec<i32> = read[at..at + n].iter().map(|r| r - *b0 as i32 + state_len as i32).collect();
            out.extend(m.forward(&row, None, &local, &[n as u32], None, None).unwrap());
            at += n;
        }
        out
    };
    let mut reference: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
        if caps.flags & flag == 0 {
            continue;
        }
        let m = match Model::load(&dev, &st, spec(), Some(level), true) {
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
        assert_eq!(rows.len(), 6);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| v.abs() > 1e-3), "{rows:?}");
        let want = reference.get_or_insert_with(|| rows.clone());
        if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
            assert_eq!(&rows, want, "{level:?}: the CPU backend's levels agree bit for bit");
        }
        close(&rows, want, fused, &format!("{level:?}, one row per question, against the first level run"));
        if m.branched {
            let one = m.forward(&ids, Some((state_len, &group)), &read, &counts, None, None).unwrap();
            // the same model either way; a quantization boundary crossed is the size of the difference
            close(&one, &rows, 0.1, &format!("{level:?}: one branched pass against one row per question"));
        }
        ran.push((level, m.branched));
    }
    println!("levels run (level, branched): {ran:?}");
    if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
        assert_eq!(ran, [(Level::Stages, true), (Level::Blocks, true), (Level::Graph, true)]);
        // a backend that lists no branches is driven one row per question
        let chains = Device::open(&library(), &options("report=chains")).unwrap();
        for level in [Level::Stages, Level::Blocks, Level::Graph] {
            let m = Model::load(&chains, &st, spec(), Some(level), true).unwrap();
            assert!(!m.branched);
            close(&by_rows(&m), reference.as_ref().unwrap(), 2e-4, "a backend without branches");
        }
        // one that lists nothing beyond feature level 1 is refused, by name
        let old = Device::open(&library(), &options("report=level1")).unwrap();
        for (level, what) in [(None, "glint_"), (Some(Level::Stages), "glint_add"), (Some(Level::Blocks), "glint_pointer_head"), (Some(Level::Graph), "GLINT_BLOCK_GDN")] {
            let why = format!("{:#}", Model::load(&old, &st, spec(), level, true).err().expect("a level 1 backend cannot run this model"));
            assert!(why.contains("feature level 1") && why.contains("does not implement") && (shape == Strands || why.contains(what)) && why.contains(shape.family()), "{why}");
        }
        // a level 2 backend runs decider4b whole, and is refused the head norm by name
        let two = Device::open(&library(), &options("report=level2")).unwrap();
        for (level, what) in [(Level::Stages, "glint_layernorm"), (Level::Blocks, "glint_layernorm"), (Level::Graph, "GLINT_FEATURE_GRAPH_POINTER_LAYERNORM")] {
            match (shape, Model::load(&two, &st, spec(), Some(level), true)) {
                (Decider4b, m) => close(&by_rows(&m.unwrap()), reference.as_ref().unwrap(), 2e-4, "a level 2 backend"),
                (Strands, m) => {
                    let why = format!("{:#}", m.err().expect("the head norm is a level 3 operation"));
                    assert!(why.contains(what) && why.contains("strands"), "{why}");
                }
            }
        }
    }
}
