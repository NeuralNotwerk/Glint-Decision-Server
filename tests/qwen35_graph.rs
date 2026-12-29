//! The Qwen3.5 trunk on a backend (`family::qwen35`), used the way each
//! family built on it uses it, on small synthetic models written here from a
//! config (random integer codes): no model file, no tokenizer. For each:
//!
//! - every level the backend offers gives the stages level's logits (bit for
//!   bit on the CPU reference backend);
//! - where the family branches, one branched pass gives what one causal row
//!   per branch gives;
//! - the same with a picture's rows in the state, whose tokens have a row and a
//!   column of their own;
//! - a backend that lists no branches runs it all the same, and one that
//!   lists nothing beyond feature level 1 is refused, by name.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test qwen35_graph
//! With GLINT_TEST_EXACT=1, chains that share a pass must give bit for bit what each gives alone on that backend too.

mod common;

use glint::backend::{Caps, Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::qwen35::graph::{Ask, Chain, LayerKind, Model, Placed, ReadOut, Run, Spec, Use};
use glint::family::{d3, decider, decider4b, h2o, intern, pplx, sensenova, strands, Sequence};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::OnceLock;

const LEVELS: [(Level, u32); 3] = [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)];

fn another_backend() -> bool {
    std::env::var_os("GLINT_TEST_BACKEND").is_some()
}

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    // the tests run in parallel: one of them builds
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            let root = common::root();
            let out = root.join("target/backends-test-qwen35");
            let status = std::process::Command::new("make").arg("-C").arg(root.join("kernels/cpu")).arg(format!("OUT={}", out.display())).status().expect("running make");
            assert!(status.success(), "building the CPU backend failed");
            out.join(format!("libglint_cpu{}", std::env::consts::DLL_SUFFIX))
        })
        .clone()
}

fn device(extra: &str) -> Device {
    let base = std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_else(|_| if another_backend() { String::new() } else { "threads=3".into() });
    let options: Vec<&str> = [base.as_str(), extra].into_iter().filter(|s| !s.is_empty()).collect();
    Device::open(&library(), &options.join(";")).unwrap()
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

/// A d1q container under construction.
struct Container {
    header: Map<String, Value>,
    data: Vec<u8>,
    groups: Map<String, Value>,
    linears: Map<String, Value>,
    rng: Rng,
}

impl Container {
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        self.header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [self.data.len(), self.data.len() + bytes.len()]}));
        self.data.extend_from_slice(bytes);
    }
    fn floats(&mut self, name: &str, shape: &[usize], scale: f32, offset: f32) {
        let v: Vec<u8> = (0..shape.iter().product::<usize>()).flat_map(|_| (offset + scale * self.rng.unit()).to_le_bytes()).collect();
        self.put(&format!("float.{name}"), "F32", shape, &v);
    }
    /// A GEMM input and the linears (name, rows) that read it.
    fn input(&mut self, name: &str, width: usize, linears: &[(String, usize)]) {
        let signs: Vec<u8> = (0..width).map(|_| if self.rng.next() & 1 == 0 { 1i8 } else { -1i8 } as u8).collect();
        self.put(&format!("{name}.signs"), "I8", &[width], &signs);
        self.groups.insert(name.into(), json!({"act_bits": 8, "alpha": 0.031, "width": width}));
        for (l, rows) in linears {
            let codes: Vec<u8> = (0..rows * width).map(|_| ((self.rng.next() % 256) as i64 - 128) as i8 as u8).collect();
            self.put(&format!("{l}.codes"), "I8", &[*rows, width], &codes);
            let scale: Vec<u8> = (0..*rows).flat_map(|r| (4e-4f32 + (r % 7) as f32 * 1e-5).to_le_bytes()).collect();
            self.put(&format!("{l}.scale"), "F32", &[*rows], &scale);
            self.linears.insert(l.clone(), json!({"weight_bits": 8, "shape": [rows, width], "input": name}));
        }
    }
}

/// Write the model a trunk config describes, with the read-out's tensors, in the layout the `pack.py` scripts write.
fn write_model(name: &str, arch: &Value, read: ReadOut) -> SafeTensors {
    let s = Spec::from_config(arch).unwrap();
    let d = s.hidden;
    let mut c = Container { header: Map::new(), data: Vec::new(), groups: Map::new(), linears: Map::new(), rng: Rng(2027) };
    c.floats("embed_tokens.weight", &[s.vocab, d], 1.0, 0.0);
    c.floats("norm.weight", &[d], 0.2, 1.0);
    match read {
        ReadOut::Pointer { norm } => {
            for (name, shape) in [("q.weight", vec![16, d]), ("q.bias", vec![16]), ("k.weight", vec![16, d]), ("k.bias", vec![16])] {
                c.floats(&format!("pointer.{name}"), &shape, 0.3, 0.0);
            }
            if norm {
                c.floats("pointer.norm.weight", &[d], 0.2, 1.0);
                c.floats("pointer.norm.bias", &[d], 0.2, 0.0);
            }
        }
        ReadOut::Classes(n) => c.floats("lm_head.weight", &[n, d], 0.3, 0.0),
        ReadOut::Vocabulary => {}
    }
    for (i, kind) in s.layer_types.iter().enumerate() {
        let l = |n: &str| format!("L{i}.{n}");
        let p = |n: &str| format!("layers.{i}.{n}");
        c.floats(&p("input_layernorm.weight"), &[d], 0.2, 1.0);
        c.floats(&p("post_attention_layernorm.weight"), &[d], 0.2, 1.0);
        match kind {
            LayerKind::DeltaNet => {
                let hv = s.gdn.value_heads as usize;
                c.input(&l("gdn_in"), d, &[(l("linear_attn.in_proj_qkv"), s.gdn_qkv()), (l("linear_attn.in_proj_z"), s.gdn_out())]);
                c.input(&l("gdn_out"), s.gdn_out(), &[(l("linear_attn.out_proj"), d)]);
                c.floats(&p("linear_attn.in_proj_ab.weight"), &[2 * hv, d], 0.1, 0.0);
                c.floats(&p("linear_attn.conv1d.weight"), &[s.gdn_qkv(), s.conv_kernel], 0.5, 0.0);
                c.floats(&p("linear_attn.A_log"), &[hv], 1.5, -0.5);
                c.floats(&p("linear_attn.dt_bias"), &[hv], 1.0, 0.0);
                c.floats(&p("linear_attn.norm.weight"), &[s.gdn.value_dim as usize], 0.2, 1.0);
            }
            LayerKind::Attention => {
                let (wide, kv) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
                c.input(&l("attn_in"), d, &[(l("self_attn.q_proj"), wide), (l("self_attn.k_proj"), kv), (l("self_attn.v_proj"), kv), (l("self_attn.q_gate"), wide)]);
                c.input(&l("attn_out"), wide, &[(l("self_attn.o_proj"), d)]);
                c.floats(&p("self_attn.q_norm.weight"), &[s.head_dim], 0.2, 1.0);
                c.floats(&p("self_attn.k_norm.weight"), &[s.head_dim], 0.2, 1.0);
            }
        }
        c.input(&l("ffn_in"), d, &[(l("mlp.gate_proj"), s.intermediate), (l("mlp.up_proj"), s.intermediate)]);
        c.input(&l("ffn_mid"), s.intermediate, &[(l("mlp.down_proj"), d)]);
    }
    let manifest = json!({"format": "d1q-1", "arch": arch, "model": "tiny", "groups": c.groups, "linears": c.linears});
    c.header.insert("__metadata__".into(), json!({"manifest": manifest.to_string()}));
    let header = Value::Object(c.header).to_string().into_bytes();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(c.data);
    let path = model_path(name);
    std::fs::write(&path, out).unwrap();
    SafeTensors::open(&path).unwrap()
}

fn model_path(name: &str) -> PathBuf {
    let dir = common::root().join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("tiny-{name}.d1q.safetensors"))
}

/// The trunks of the releases, in miniature.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// The 4B models: one key head of the delta net for every two value heads.
    Four,
    /// The 2B models: as many key heads as value heads; here an odd layer count too, attention first.
    Two,
    /// The 0.8B models: as `Two`, and attention and delta net twice as wide as the residual stream.
    Small,
    /// d3-edge: as `Small`, with its layers in no regular order (here with its run of attention layers at the end).
    Edge,
}

fn arch(shape: Shape) -> Value {
    let (kinds, hidden, key_heads, value_heads, key_dim, value_dim) = match shape {
        Shape::Four => ("llla", 256, 2, 4, 32, 64),
        Shape::Two => ("allla", 256, 4, 4, 32, 32),
        Shape::Small => ("llla", 128, 4, 4, 64, 64),
        Shape::Edge => ("llallaaa", 128, 4, 4, 64, 64),
    };
    let types: Vec<&str> = kinds.chars().map(|k| if k == 'a' { "full_attention" } else { "linear_attention" }).collect();
    json!({
        "model_type": "qwen3_5_text", "attn_output_gate": true, "attention_bias": false, "hidden_act": "silu", "tie_word_embeddings": true,
        "layer_types": types, "num_hidden_layers": types.len(),
        "hidden_size": hidden, "intermediate_size": 384, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "linear_num_key_heads": key_heads, "linear_num_value_heads": value_heads, "linear_key_head_dim": key_dim, "linear_value_head_dim": value_dim,
        "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "vocab_size": 64,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    })
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}: value {i} is {a}, expected {b} (scale {scale})");
    }
}

/// Bit for bit on the reference backend, else within what a crossed quantization boundary moves.
fn same(caps: &Caps, got: &[f32], want: &[f32], what: &str) {
    if caps.flags & CAP_REFERENCE != 0 {
        assert_eq!(got, want, "{what}");
    } else {
        close(got, want, 0.1, what);
    }
}

/// `run` on the model at every level of the backend, each against the first; then on a backend without branches, and the
/// refusal of a backend of feature level 1, which has to say every one of `missing` for the level.
fn every_level(name: &str, shape: Shape, uses: Use, missing: [&str; 3], run: &dyn Fn(&Model, &Caps) -> Vec<f32>) {
    let file = format!("{name}-{shape:?}");
    write_model(&file, &arch(shape), uses.read);
    for (build, st) in common::builds(&device(""), &model_path(&file)) {
        every_level_of(&format!("{name} ({build})"), &st, shape, uses.clone(), missing, run);
    }
}

fn every_level_of(name: &str, st: &SafeTensors, shape: Shape, uses: Use, missing: [&str; 3], run: &dyn Fn(&Model, &Caps) -> Vec<f32>) {
    let arch = arch(shape);
    let load = |dev: &Device, level: Option<Level>| Model::load(dev, st, Spec::from_config(&arch).unwrap(), level, uses.clone());
    let dev = device("");
    let caps = dev.caps().unwrap();
    let mut first: Option<Vec<f32>> = None;
    let mut ran = Vec::new();
    for (level, flag) in LEVELS {
        if caps.flags & flag == 0 {
            continue;
        }
        let m = match load(&dev, Some(level)) {
            Ok(m) => m,
            // a backend may offer a level for other families only; the refusal has to say what is missing
            Err(e) => {
                let why = format!("{e:#}");
                assert!(why.contains("does not implement") && why.contains(uses.who), "{why}");
                println!("{name} {shape:?} {level:?}: {why}");
                continue;
            }
        };
        let got = run(&m, &caps);
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| v.abs() > 1e-3), "{name} {shape:?} {level:?}: {got:?}");
        same(&caps, &got, first.get_or_insert_with(|| got.clone()), &format!("{name} {shape:?} {level:?} against the first level run"));
        ran.push((level, m.branched));
    }
    println!("{name} {shape:?}: levels run (level, branched): {ran:?}");
    if another_backend() {
        return;
    }
    assert_eq!(ran, [(Level::Stages, uses.branch), (Level::Blocks, uses.branch), (Level::Graph, uses.branch)]);
    let chains = device("report=chains");
    for (level, _) in LEVELS {
        let m = load(&chains, Some(level)).unwrap();
        assert!(!m.branched);
        same(&caps, &run(&m, &caps), first.as_ref().unwrap(), &format!("{name} {shape:?} {level:?} on a backend without branches"));
    }
    let old = device("report=level1");
    for (level, what) in [(None, "glint_"), (Some(Level::Stages), missing[0]), (Some(Level::Blocks), missing[1]), (Some(Level::Graph), missing[2])] {
        let why = format!("{:#}", load(&old, level).err().expect("a level 1 backend cannot run this trunk"));
        assert!(why.contains("feature level 1") && why.contains("does not implement") && why.contains(what) && why.contains(uses.who), "{why}");
    }
}

/// A state of 70 tokens (longer than the reference model's chunk of 64), then branches of 12, 3 and 9 tokens.
fn branched() -> Sequence {
    let group = |i: usize| if i < 70 { -1 } else if i < 82 { 1 } else if i < 85 { 2 } else { 3 };
    Sequence { first: 0, ids: (0..94).map(|i| (i * 7 + 3) % 64).collect(), state_len: 70, group: (0..94).map(group).collect(), ends: vec![81, 84, 93], slots: vec![vec![81], vec![84], vec![93]] }
}

/// The request as the model is loaded to run it, and on a branching model also one chain a branch.
fn both_ways(m: &Model, caps: &Caps, read: &[Vec<usize>], head: Option<&[i32]>) -> Vec<f32> {
    both_ways_with(m, caps, read, head, None)
}

fn both_ways_with(m: &Model, caps: &Caps, read: &[Vec<usize>], head: Option<&[i32]>, media: Option<&Placed>) -> Vec<f32> {
    let seq = branched();
    let got = m.branches(&seq, read, head, media, None, None).unwrap().concat();
    if m.branched {
        let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
        let mut from = seq.state_len;
        let mut rows = Vec::new();
        for (b, end) in read.iter().zip(&seq.ends) {
            let row: Vec<i32> = ids[..seq.state_len].iter().chain(&ids[from..=*end]).copied().collect();
            let local: Vec<i32> = b.iter().map(|r| (r - from + seq.state_len) as i32).collect();
            rows.extend(m.forward_with(&row, &local, head.map_or(Ask::Options(&[b.len() as u32]), Ask::Head), media, None, None).unwrap());
            from = end + 1;
        }
        // the same model either way
        same(caps, &got, &rows, "one branched pass against one row per question");
    }
    got
}

/// The causal chain of the tests that branch nothing.
fn chain(t: i32) -> Vec<i32> {
    (0..t).map(|i| (i * 7 + 3) % 64).collect()
}

#[test]
fn decider4b_branched_with_a_pointer_head() {
    // per question: its decide row (the last), then its option rows
    let read = [vec![81, 75, 79], vec![84, 83], vec![93, 87, 89, 91]];
    for shape in [Shape::Four, Shape::Small] {
        every_level("decider4b", shape, decider4b::uses(true), ["glint_add", "glint_pointer_head", "GLINT_BLOCK_GDN"], &|m, caps| {
            assert!(m.forward(&chain(8), None, &[0], Ask::Head(&[1]), None, None).is_err(), "it is read by its pointer head");
            let got = both_ways(m, caps, &read, None);
            assert_eq!(got.len(), 6);
            got
        });
    }
}

#[test]
fn sensenova_full_attention_with_a_head_of_its_own() {
    let config = json!({"backbone": {"text_config": arch(Shape::Four)}, "head": {"num_classes": 16}});
    assert_eq!(sensenova::spec(&config).unwrap().hidden, 256);
    every_level("sensenova", Shape::Four, sensenova::uses(&config), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, _| {
        let ids = chain(94);
        let read = |ids: &[i32], row: i32| m.forward(ids, None, &[row], Ask::Head(&[0, 1, 2, 15]), None, None).unwrap();
        let got = read(&ids, 93);
        // full attention: an earlier row sees what comes after it
        let (long, short) = (read(&ids, 40), read(&ids[..41], 40));
        assert!(long.iter().zip(&short).any(|(a, b)| (a - b).abs() > 1e-3), "the rows after a row reach it");
        assert!(m.forward(&ids, None, &[93], Ask::Head(&[16]), None, None).is_err(), "a row past the head");
        assert!(m.forward(&ids, Some((70, &branched().group)), &[93], Ask::Head(&[0]), None, None).is_err(), "no branched sequence");
        got
    });
}

/// The version 3 prompt has every question in one sequence: several rows are read, and none sees less than the whole.
#[test]
fn pplx_several_questions_read_from_one_sequence() {
    every_level("pplx", Shape::Four, pplx::uses(), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, caps| {
        let (mut ids, rows, classes) = (chain(94), [20, 47, 93], [0, 1, 2, 254]);
        let read = |ids: &[i32], rows: &[i32]| m.forward(ids, None, rows, Ask::Head(&classes), None, None).unwrap();
        let got = read(&ids, &rows);
        assert_eq!(got.len(), rows.len() * classes.len());
        for (row, own) in rows.iter().zip(got.chunks(classes.len())) {
            same(caps, &read(&ids, &[*row]), own, &format!("row {row} read alone"));
        }
        ids[93] = 11;
        assert!(read(&ids, &rows)[..4].iter().zip(&got).any(|(a, b)| (a - b).abs() > 1e-3), "the first question sees the end of the sequence");
        assert!(m.forward(&ids, None, &rows, Ask::Head(&[255]), None, None).is_err(), "a row past the head");
        got
    });
}

#[test]
fn d3_full_or_causal_attention_with_a_code_matrix() {
    for shape in [Shape::Four, Shape::Two, Shape::Small, Shape::Edge] {
        let config = json!({"model_type": "qwen3_5", "text_config": arch(shape)});
        assert_eq!(d3::spec(&config).unwrap().layer_types.len(), arch(shape)["layer_types"].as_array().unwrap().len());
        for full in [true, false] {
            // a causal release needs no full attention of the backend
            every_level(if full { "d3" } else { "d3-causal" }, shape, d3::uses(full), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, _| {
                let ids = chain(94);
                let read = |ids: &[i32], row: i32| m.forward(ids, None, &[row], Ask::Head(&[0, 1, 2, 254]), None, None).unwrap();
                let (long, short) = (read(&ids, 40), read(&ids[..41], 40));
                assert_eq!(full, long.iter().zip(&short).any(|(a, b)| (a - b).abs() > 1e-3), "the rows after a row reach it under full attention only");
                assert!(m.forward(&ids, None, &[93], Ask::Head(&[255]), None, None).is_err(), "a row past the matrix");
                read(&ids, 93)
            });
        }
    }
}

#[test]
fn decider_branched_read_from_the_vocabulary() {
    // three rows, each read at its last token
    for shape in [Shape::Two, Shape::Small] {
        every_level("decider", shape, decider::uses(true), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, caps| {
            assert!(m.forward(&chain(8), None, &[0], Ask::Options(&[1]), None, None).is_err(), "it has no pointer head");
            let got = both_ways(m, caps, &[vec![81], vec![84], vec![93]], Some(&[1, 5, 9, 63]));
            assert_eq!(got.len(), 12);
            got
        });
    }
}

#[test]
fn intern_one_chain_read_at_several_places() {
    for shape in [Shape::Four, Shape::Two] {
        every_level("intern", shape, intern::uses(), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, _| {
            let ids = chain(94);
            let got = m.forward(&ids, None, &[70, 81, 93], Ask::Head(&[1, 5, 9, 63]), None, None).unwrap();
            assert_eq!(got.len(), 12);
            // causal: an earlier row does not see what comes after it
            let short = m.forward(&ids[..71], None, &[70], Ask::Head(&[1, 5, 9, 63]), None, None).unwrap();
            close(&got[..4], &short, 0.1, "a row and the same row at the end of its own prefix");
            assert!(m.forward(&ids, None, &[93], Ask::Head(&[64]), None, None).is_err(), "a row past the vocabulary");
            got
        });
    }
}

/// Chains of other lengths, each of other tokens: what several requests bring.
/// A backend that says how much request memory a pass should fit has shared passes cut to it.
#[test]
fn shared_passes_fit_the_request_memory_a_backend_names() {
    if another_backend() {
        return; // the option that names a limit is the CPU backend's
    }
    let arch = arch(Shape::Four);
    let st = write_model("intern-pass-rows", &arch, intern::uses().read);
    let load = |options: &str| Model::load(&device(options), &st, Spec::from_config(&arch).unwrap(), None, intern::uses()).unwrap();
    let (free, held) = (load(""), load("request_mb=1"));
    assert_eq!(free.pass_rows(), usize::MAX);
    let fit = (1 << 20) / (glint::family::qwen35::graph::PASS_BYTES * held.spec.hidden);
    assert_eq!(held.pass_rows(), fit);
    // chains that one pass would hold, were it not for the limit: more rows together than fit, each within it
    let lengths = [fit / 2, fit / 3, fit / 2, fit / 4, 40];
    assert!(lengths.iter().sum::<usize>() > fit);
    let chains = several(&lengths, |t| vec![t as i32 - 1, 3]);
    let head = [1, 5, 9, 63];
    let alone: Vec<Vec<f32>> = chains.iter().map(|c| held.forward(&c.ids, None, &c.read, Ask::Head(&head), None, None).unwrap()).collect();
    let passes = |m: &Model| m.chains(&chains, Some(&head), usize::MAX, None).unwrap();
    assert_eq!(passes(&held), alone);
    assert_eq!(passes(&free), alone);
    // without the limit one pass; with it several, none of more rows than fit
    assert_eq!(free.passes(&chains, usize::MAX), [5]);
    let cut = held.passes(&chains, usize::MAX);
    assert!(cut.len() > 1 && cut.iter().sum::<usize>() == 5, "{cut:?}");
    let mut at = 0;
    for n in &cut {
        assert!(chains[at..at + n].iter().fold(0, |t: usize, c| t.next_multiple_of(16) + c.ids.len()) <= fit, "{cut:?}");
        at += n;
    }
    // the same passes as asking for that many rows; and a chain longer than the limit runs, alone
    assert_eq!(held.chains(&chains, Some(&head), fit, None).unwrap(), alone);
    let long = several(&[fit + 50, 30], |t| vec![t as i32 - 1]);
    let alone: Vec<Vec<f32>> = long.iter().map(|c| held.forward(&c.ids, None, &c.read, Ask::Head(&head), None, None).unwrap()).collect();
    assert_eq!(held.passes(&long, usize::MAX), [1, 1]);
    assert_eq!(held.chains(&long, Some(&head), usize::MAX, None).unwrap(), alone);
}

fn several(lengths: &[usize], read: impl Fn(usize) -> Vec<i32>) -> Vec<Chain> {
    lengths.iter().enumerate().map(|(k, t)| Chain { ids: (0..*t).map(|i| ((i * (5 + 2 * k) + 3 * k + 1) % 64) as i32).collect(), read: read(*t) }).collect()
}

/// Chains that share a pass give what each gives alone: no row of one sees a row of another, and nothing is padded.
fn together(m: &Model, caps: &Caps, chains: &[Chain], head: Option<&[i32]>) -> Vec<f32> {
    let alone: Vec<Vec<f32>> = chains.iter().map(|c| m.forward(&c.ids, None, &c.read, head.map_or(Ask::Options(&[c.read.len() as u32]), Ask::Head), None, None).unwrap()).collect();
    // one row a pass is every chain alone
    assert_eq!(m.chains(chains, head, 1, None).unwrap(), alone, "one chain a pass");
    for rows in [usize::MAX, 200, 96] {
        let got = m.chains(chains, head, rows, None).unwrap();
        assert_eq!(got.len(), chains.len());
        for (k, (g, a)) in got.iter().zip(&alone).enumerate() {
            let what = format!("chain {k} of {} in passes of {rows} rows against the chain alone (together: {})", chains.len(), m.runs_together());
            // GLINT_TEST_EXACT=1: on a backend whose sums for a row do not depend on the rows around it, bit for bit
            if std::env::var_os("GLINT_TEST_EXACT").is_some() {
                assert_eq!(g, a, "{what}");
            }
            same(caps, g, a, &what);
        }
    }
    assert!(m.chains(&[Chain { ids: vec![1, 2], read: vec![] }], head, 64, None).is_err(), "a chain with nothing to read");
    alone.concat()
}

#[test]
fn chains_of_several_requests_share_a_pass() {
    // longer than the reference model's chunk of 64, one of a single token, two of one length
    let lengths = [94, 5, 70, 1, 33, 130, 33, 64, 65];
    // read by the vocabulary, on a model that branches nothing (intern) and on one that does (decider)
    let head = [1, 5, 9, 63];
    for (name, uses) in [("intern-together", intern::uses()), ("decider-together", decider::uses(true))] {
        for shape in [Shape::Four, Shape::Small] {
            every_level(name, shape, uses.clone(), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, caps| {
                together(m, caps, &several(&lengths, |t| if t > 40 { vec![t as i32 - 1, 7, 39] } else { vec![t as i32 - 1] }), Some(&head))
            });
        }
    }
    // read by a pointer head: a chain is one question, its decide row (the last) and then its options' rows
    let read = |t: usize| if t > 40 { vec![t as i32 - 1, 3, 17, 38] } else if t > 4 { vec![t as i32 - 1, 2] } else { vec![0, 0] };
    every_level("decider4b-together", Shape::Four, decider4b::uses(true), ["glint_add", "glint_pointer_head", "GLINT_BLOCK_GDN"], &|m, caps| together(m, caps, &several(&lengths, read), None));
    every_level("strands-together", Shape::Two, strands::uses(true), ["glint_layernorm", "glint_layernorm", "GLINT_BLOCK_GDN"], &|m, caps| together(m, caps, &several(&lengths, read), None));
    // a model whose attention sees every row runs one chain at a time, whatever is asked
    every_level("h2o-alone", Shape::Two, h2o::uses(Vec::new()), ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"], &|m, caps| {
        assert!(!m.runs_together());
        together(m, caps, &several(&[20, 9, 31], |t| vec![t as i32 - 1]), Some(&head))
    });
}

#[test]
fn strands_pointer_head_behind_a_layer_norm() {
    let read = [vec![81, 75, 79], vec![84, 83], vec![93, 87, 89, 91]];
    every_level("strands", Shape::Two, strands::uses(true), ["glint_layernorm", "glint_layernorm", "GLINT_BLOCK_GDN"], &|m, caps| both_ways(m, caps, &read, None));
    // each family refuses the other's file: it would load and answer wrongly
    let dev = device("");
    let arch = arch(Shape::Two);
    for (own, other) in [(strands::uses(true), decider4b::uses(true)), (decider4b::uses(true), strands::uses(true))] {
        let st = write_model(&format!("head-norm-{:?}", own.read).replace([' ', '{', '}', ':'], ""), &arch, own.read);
        let why = format!("{:#}", Model::load(&dev, &st, Spec::from_config(&arch).unwrap(), None, other).err().expect("the other kind of head"));
        assert!(why.contains("layer norm in front of its pointer head"), "{why}");
    }
    if !another_backend() {
        // a backend with everything else is refused at the whole-forward level only for the flag it lacks
        let st = write_model("strands-refused", &arch, strands::uses(true).read);
        let why = format!("{:#}", Model::load(&device("report=level2"), &st, Spec::from_config(&arch).unwrap(), Some(Level::Graph), strands::uses(true)).err().expect("no such graph"));
        assert!(why.contains("GLINT_FEATURE_GRAPH_POINTER_LAYERNORM"), "{why}");
    }
}

#[test]
fn h2o_full_attention_with_the_hidden_state_between_layers() {
    let ids = chain(94);
    let missing = ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"];
    // the logits and the hidden states, each on a scale of its own
    for part in [0, 1] {
        every_level("h2o", Shape::Four, h2o::uses(vec![1, 3, 4]), missing, &|m, _| {
            let (logits, hidden) = m.forward_tapped(&ids, &[5, 9, 2], None, None, None).unwrap();
            assert_eq!((logits.len(), hidden.len()), (3, 3 * 256));
            assert_eq!(logits, m.forward(&ids, None, &[93], Ask::Head(&[5, 9, 2]), None, None).unwrap(), "the same pass without the hidden states");
            assert!(m.forward_tapped(&[], &[5], None, None, None).is_err(), "no row to read");
            if part == 0 { logits } else { hidden }
        });
    }
    let (dev, arch) = (device(""), arch(Shape::Four));
    let st = write_model("h2o-refused", &arch, ReadOut::Vocabulary);
    let load = |dev: &Device, level: Option<Level>, taps: &[usize]| Model::load(dev, &st, Spec::from_config(&arch).unwrap(), level, h2o::uses(taps.to_vec()));
    for bad in [&[0usize, 1][..], &[2, 2], &[5]] {
        assert!(load(&dev, None, bad).is_err(), "{bad:?}");
    }
    if !another_backend() {
        let why = format!("{:#}", load(&device("report=level2"), Some(Level::Graph), &[1]).err().expect("no such graph"));
        assert!(why.contains("GLINT_FEATURE_GRAPH_TAPS"), "{why}");
    }
}

/// Two pictures in the state, of 2 x 15 and 3 x 1 tokens. `run` answers with what it is given placed.
fn pictures_are_read(m: &Model, run: &dyn Fn(Option<&Placed>) -> Vec<f32>) -> Vec<f32> {
    let features = |shift: usize| {
        let b = m.dev.buffer(33, m.spec.hidden).unwrap();
        b.write(&(0..33 * m.spec.hidden).map(|i| (((i + shift) * 37 % 101) as f32 - 50.0) / 60.0).collect::<Vec<_>>()).unwrap();
        b
    };
    let (one, other) = (features(0), features(5));
    let at = |height, width| vec![Run { at: 4, height, width }, Run { at: 40, height: 3, width: 1 }];
    let got = run(Some(&Placed { features: &one, runs: at(2, 15) }));
    // in the tiny models the smallest of these moves is 1.1e-3 in float32: the bar stays well under it for a backend in float16
    let moved = |v: Vec<f32>, what: &str| assert!(v.iter().zip(&got).any(|(a, b)| (a - b).abs() > 5e-4), "{what}");
    moved(run(None), "a picture is read");
    moved(run(Some(&Placed { features: &other, runs: at(2, 15) })), "another picture reads otherwise");
    moved(run(Some(&Placed { features: &one, runs: at(15, 2) })), "a token's row and column are read");
    got
}

#[test]
fn pictures_in_the_state_at_every_level() {
    let read = [vec![81, 75, 79], vec![84, 83], vec![93, 87, 89, 91]];
    let missing = ["glint_add", "GLINT_BLOCK_GDN", "GLINT_BLOCK_GDN"];
    every_level("strands-pictures", Shape::Two, strands::uses(true), ["glint_layernorm", "glint_layernorm", "GLINT_BLOCK_GDN"], &|m, caps| pictures_are_read(m, &|p| both_ways_with(m, caps, &read, None, p)));
    let last = [vec![81], vec![84], vec![93]];
    every_level("decider-pictures", Shape::Two, decider::uses(true), missing, &|m, caps| pictures_are_read(m, &|p| both_ways_with(m, caps, &last, Some(&[1, 5, 9, 63]), p)));
    let one = |m: &Model, p: Option<&Placed>| m.forward_with(&chain(94), &[93], Ask::Head(&[0, 1, 2, 15]), p, None, None).unwrap();
    every_level("intern-pictures", Shape::Four, intern::uses(), missing, &|m, _| pictures_are_read(m, &|p| one(m, p)));
    every_level("d3-pictures", Shape::Four, d3::uses(true), missing, &|m, _| {
        let few = m.dev.buffer(5, m.spec.hidden).unwrap();
        let short = Placed { features: &few, runs: vec![Run { at: 4, height: 2, width: 3 }] };
        assert!(m.forward_with(&chain(94), &[93], Ask::Head(&[0]), Some(&short), None, None).is_err(), "fewer features than tokens");
        pictures_are_read(m, &|p| one(m, p))
    });
}
