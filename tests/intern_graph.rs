//! The intern family's graph on a backend: the shared Qwen3.5 trunk
//! (`decider4b::graph`) read by vocabulary logits, on small synthetic models
//! written here from an `arch` (random integer codes): no model file, no
//! tokenizer. Two shapes: the 4B's in miniature, and the 2B / 0.8B siblings'
//! (as many value heads as key heads, twice the depth), with the layer kinds
//! in another order.
//!
//! - every level the backend offers gives the stages level's logits;
//! - a causal model's answers do not depend on the tokens after them;
//! - a backend without branched sequences runs it (it never sends one), and
//!   one that lists nothing beyond feature level 1 is refused by name.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test intern_graph

use glint::backend::{Device, CAP_BLOCKS, CAP_REFERENCE, CAP_STAGES, CAP_WHOLE_FORWARD};
use glint::d1q::SafeTensors;
use glint::family::decider4b::graph::{LayerKind, Model, ReadOut, Spec};
use glint::model::Level;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

const WHO: &str = "the intern family";

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("target/backends-test-intern");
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

/// Write the model an `arch` describes, in the layout `calib/intern/pack.py` writes: no pointer tensors.
fn write_model(path: &Path, arch: &Value) {
    let s = Spec::from_config(arch).unwrap();
    let d = s.hidden;
    let mut c = Container { header: Map::new(), data: Vec::new(), groups: Map::new(), linears: Map::new(), rng: Rng(2027) };
    c.floats("embed_tokens.weight", &[s.vocab, d], 1.0, 0.0);
    c.floats("norm.weight", &[d], 0.2, 1.0);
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
    let manifest = json!({"format": "d1q-1", "family": "intern", "arch": arch, "model": "tiny", "groups": c.groups, "linears": c.linears});
    c.header.insert("__metadata__".into(), json!({"manifest": manifest.to_string()}));
    let header = Value::Object(c.header).to_string().into_bytes();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(c.data);
    std::fs::write(path, out).unwrap();
}

/// (name, arch): `kinds` one letter a layer, `l` gated delta net, `a` attention.
fn shapes() -> [(&'static str, Value); 2] {
    let arch = |kinds: &str, hidden: usize, inter: usize, heads: usize, value_heads: usize| {
        let types: Vec<&str> = kinds.chars().map(|k| if k == 'a' { "full_attention" } else { "linear_attention" }).collect();
        json!({
            "model_type": "qwen3_5_text", "attn_output_gate": true, "attention_bias": false, "hidden_act": "silu", "tie_word_embeddings": true,
            "layer_types": types, "num_hidden_layers": types.len(),
            "hidden_size": hidden, "intermediate_size": inter, "num_attention_heads": heads, "num_key_value_heads": heads / 2, "head_dim": 64,
            "linear_num_key_heads": 2, "linear_num_value_heads": value_heads, "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
            "intern": {"temperature": 1.99241824},
        })
    };
    [("4b", arch("llla", 256, 384, 4, 4)), ("siblings", arch("alllalla", 128, 256, 2, 2))]
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}: logit {i} is {a}, expected {b} (scale {scale})");
    }
}

#[test]
fn every_level_gives_the_stages_logits() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-models");
    std::fs::create_dir_all(&dir).unwrap();
    let lib = library();
    let dev = Device::open(&lib, &options("")).unwrap();
    let caps = dev.caps().unwrap();
    let reference = caps.flags & CAP_REFERENCE != 0;
    // longer than the reference model's chunk of 64; three answer rows, not at the end
    let t = 90usize;
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7 + 3) % 64).collect();
    let (rows, tokens) = ([40i32, 71, 86], [9i32, 2, 33, 60, 11]);
    for (name, arch) in shapes() {
        let path = dir.join(format!("tiny-intern-{name}.d1q.safetensors"));
        write_model(&path, &arch);
        let st = SafeTensors::open(&path).unwrap();
        let load = |dev: &Device, level: Option<Level>| Model::load_read(dev, &st, Spec::from_config(&arch).unwrap(), level, false, ReadOut::Vocabulary, WHO);
        let mut first: Option<Vec<f32>> = None;
        let mut ran = Vec::new();
        for (level, flag) in [(Level::Stages, CAP_STAGES), (Level::Blocks, CAP_BLOCKS), (Level::Graph, CAP_WHOLE_FORWARD)] {
            if caps.flags & flag == 0 {
                continue;
            }
            let m = match load(&dev, Some(level)) {
                Ok(m) => m,
                Err(e) => {
                    let why = format!("{e:#}");
                    assert!(why.contains("does not implement"), "{why}");
                    println!("{name} {level:?}: {why}");
                    continue;
                }
            };
            assert!(!m.branched);
            let got = m.forward_vocabulary(&ids, None, &rows, &tokens, None, None).unwrap();
            assert_eq!(got.len(), rows.len() * tokens.len());
            assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| v.abs() > 1e-3), "{got:?}");
            match &first {
                None => first = Some(got.clone()),
                // the reference backend's levels run the same operations in the same order: bit for bit
                Some(want) if reference => assert_eq!(&got, want, "{name} {level:?} against the first level run"),
                Some(want) => close(&got, want, 0.1, &format!("{name} {level:?} against the first level run")),
            }
            // causal: the first two answers are the same with the rest of the input gone
            let short = m.forward_vocabulary(&ids[..72], None, &rows[..2], &tokens, None, None).unwrap();
            close(&short, &got[..2 * tokens.len()], if reference { 1e-5 } else { 0.1 }, &format!("{name} {level:?}: a shorter input"));
            // asking for other vocabulary rows does not change those asked before
            let two = m.forward_vocabulary(&ids, None, &rows[1..2], &[33, 9], None, None).unwrap();
            close(&two, &[got[tokens.len() + 2], got[tokens.len()]], if reference { 1e-5 } else { 0.1 }, &format!("{name} {level:?}: two rows"));
            assert!(m.forward_vocabulary(&ids, None, &rows, &[64], None, None).is_err(), "a row past the vocabulary");
            assert!(m.forward(&ids, None, &rows, &[3], None, None).is_err(), "it has no pointer head");
            ran.push(level);
        }
        println!("{name}: levels run: {ran:?}");
        if std::env::var_os("GLINT_TEST_BACKEND").is_some() {
            continue;
        }
        assert_eq!(ran, [Level::Stages, Level::Blocks, Level::Graph]);
        let chains = Device::open(&lib, &options("report=chains")).unwrap();
        for level in [Level::Stages, Level::Blocks, Level::Graph] {
            let got = load(&chains, Some(level)).unwrap().forward_vocabulary(&ids, None, &rows, &tokens, None, None).unwrap();
            assert_eq!(Some(&got), first.as_ref(), "{name} {level:?} on a backend without branches");
        }
        let old = Device::open(&lib, &options("report=level1")).unwrap();
        for (level, what) in [(None, "glint_"), (Some(Level::Stages), "glint_add"), (Some(Level::Blocks), "GLINT_BLOCK_GDN"), (Some(Level::Graph), "GLINT_BLOCK_GDN")] {
            let why = format!("{:#}", load(&old, level).err().expect("a level 1 backend cannot run this model"));
            assert!(why.contains("feature level 1") && why.contains("does not implement") && why.contains(what) && why.contains(WHO), "{why}");
        }
        // a file without pointer tensors is not a decider4b file
        let why = format!("{:#}", Model::load(&dev, &st, Spec::from_config(&arch).unwrap(), None, false).err().expect("no pointer head"));
        assert!(why.contains("pointer.q.weight"), "{why}");
    }
}
