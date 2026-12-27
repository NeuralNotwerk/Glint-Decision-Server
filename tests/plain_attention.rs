//! Conformance of the operations a trunk without Q/K norms uses
//! (`kernels/glint_backend.h`: `glint_attention_prepare_table`,
//! `GLINT_BLOCK_PLAIN_ATTENTION`), against plain Rust arithmetic and, for the
//! block and the whole forward, against the stages they stand for.
//!
//! By default the CPU reference backend is built and used. For another:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --release --test plain_attention
//! A backend that lists neither passes by saying so.

use glint::backend::*;
use std::path::PathBuf;

fn library() -> PathBuf {
    if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
        return PathBuf::from(p);
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("target/backends-test-plain");
    let status = std::process::Command::new("make").arg("-C").arg(root.join("kernels/cpu")).arg(format!("OUT={}", out.display())).status().expect("running make");
    assert!(status.success(), "building the CPU backend failed");
    out.join(format!("libglint_cpu{}", std::env::consts::DLL_SUFFIX))
}

fn device() -> Device {
    static BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = BUILD.lock().unwrap_or_else(|p| p.into_inner());
    let opt = std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_else(|_| if std::env::var_os("GLINT_TEST_BACKEND").is_some() { String::new() } else { "threads=3".into() });
    Device::open(&library(), &opt).expect("opening the backend")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| ((self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0) * scale).collect()
    }
    fn weight(&mut self, dev: &Device, rows: usize, cols: usize) -> Weight {
        let codes: Vec<u8> = (0..rows * cols).map(|_| self.next() as u8).collect();
        let scale: Vec<f32> = (0..rows).map(|r| 6e-4 + (r % 5) as f32 * 2e-5).collect();
        dev.weight(8, &codes, rows, cols, &scale).unwrap()
    }
    fn quant(&mut self, dev: &Device, cols: usize) -> Quant {
        let signs: Vec<i8> = (0..cols).map(|_| if self.next() & 1 == 0 { 1 } else { -1 }).collect();
        dev.quant(&signs, 0.031, 8).unwrap()
    }
}

/// (tolerance of a stage, of a fused path against the stages)
fn tol(dev: &Device) -> (f32, f32) {
    let c = dev.caps().unwrap();
    (if c.float_bits >= 32 { 2e-4 } else { 3e-2 }, if c.flags & CAP_REFERENCE != 0 { 0.0 } else { 0.1 })
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * scale, "{what}[{i}]: got {g}, want {w} (scale {scale})");
    }
}

const SHAPE: AttnShape = AttnShape { heads: 4, kv_heads: 2, head_dim: 64, reserved: 0 };

/// Frequencies no formula of the older operations gives: a decay with a bend in it.
fn table(span: u32) -> RopeTable {
    let inv_freq = (0..32).map(|i| 0.7f32.powi(i) / if i > 12 { 16.0 } else { 1.0 + i as f32 / 5.0 }).collect();
    RopeTable { inv_freq, scale_span: span, scale_beta: 0.1 }
}

fn ref_prepare(qkv: &[f32], rope: &RopeTable, positions: &[i32]) -> Vec<f32> {
    let (heads, kv, dim) = (SHAPE.heads as usize, SHAPE.kv_heads as usize, SHAPE.head_dim as usize);
    let (cols, half) = ((heads + 2 * kv) * dim, dim / 2);
    let mut out = qkv.to_vec();
    for (row, p) in out.chunks_mut(cols).zip(positions) {
        let scale = if rope.scale_span == 0 { 1.0 } else { 1.0 + rope.scale_beta * (1.0 + (*p / rope.scale_span as i32) as f64).ln() };
        for h in 0..heads + kv {
            let v = &mut row[h * dim..(h + 1) * dim];
            let f = if h < heads { scale } else { 1.0 };
            for i in 0..half {
                // the angle is formed in float32, as the reference model forms it
                let (sin, cos) = ((*p as f32 * rope.inv_freq[i]) as f64).sin_cos();
                let (a, b) = (v[i] as f64, v[i + half] as f64);
                v[i] = ((a * cos - b * sin) * f) as f32;
                v[i + half] = ((b * cos + a * sin) * f) as f32;
            }
        }
    }
    out
}

#[test]
fn rotation_by_table_and_the_query_scale() {
    let dev = device();
    if dev.features().unwrap().ops & OP_ATTENTION_TABLE == 0 {
        println!("skipped: this backend does not list glint_attention_prepare_table");
        return;
    }
    let mut rng = Rng(48);
    let t = 41;
    let cols = 8 * 64;
    let x = rng.floats(t * cols, 1.5);
    let own: Vec<i32> = (0..t as i32).collect();
    // far positions too: past several spans, and up to the family's last one
    let far: Vec<i32> = (0..t as i32).map(|i| if i == 40 { 131_071 } else { i * 3001 }).collect();
    for (rope, positions) in [(table(0), None), (table(7), None), (table(0), Some(&far)), (table(16384), Some(&far))] {
        let b = dev.buffer(t, cols).unwrap();
        b.write(&x).unwrap();
        dev.attention_prepare_table(&b, &SHAPE, &rope, positions.map(|p| p.as_slice())).unwrap();
        let want = ref_prepare(&x, &rope, positions.unwrap_or(&own));
        let got = b.read(0, t).unwrap();
        assert_close(&got, &want, tol(&dev).0, &format!("span {}, far {}", rope.scale_span, positions.is_some()));
        // V is not touched
        for r in 0..t {
            let v = r * cols + 6 * 64..(r + 1) * cols;
            assert_close(&got[v.clone()], &x[v], if tol(&dev).0 > 1e-3 { 1e-3 } else { 0.0 }, "V");
        }
    }
    // position 0 of an unscaled table is the identity
    let b = dev.buffer(1, cols).unwrap();
    b.write(&x[..cols]).unwrap();
    dev.attention_prepare_table(&b, &SHAPE, &table(0), None).unwrap();
    assert_close(&b.read(0, 1).unwrap(), &x[..cols], 1e-3, "position 0");

    // refused, not misread
    let b = dev.buffer(2, cols).unwrap();
    let mut short = table(0);
    short.inv_freq.pop();
    assert!(dev.attention_prepare_table(&b, &SHAPE, &short, None).is_err(), "a table of the wrong length");
    assert!(dev.attention_prepare_table(&b, &SHAPE, &table(0), Some(&[0, -1])).is_err(), "a negative position");
    assert!(dev.attention_prepare_table(&dev.buffer(2, cols - 64).unwrap(), &SHAPE, &table(0), None).is_err(), "a buffer of another shape");
}

#[test]
fn plain_attention_block_and_graph_equal_their_stages() {
    let dev = device();
    let (f, caps) = (dev.features().unwrap(), dev.caps().unwrap());
    if f.ops & OP_ATTENTION_TABLE == 0 || f.block_kinds & (1 << BLOCK_PLAIN_ATTENTION) == 0 || f.flags & FEATURE_PRENORM == 0 {
        println!("skipped: this backend does not list the plain attention block");
        return;
    }
    let (d, inter, t, eps) = (256usize, 384usize, 37usize, 1e-5f32);
    let mut rng = Rng(4848);
    let table_rows = dev.tensor_f32(&rng.floats(40 * d, 1.0), 40, d).unwrap();
    let norms: Vec<Tensor> = (0..3).map(|_| dev.tensor_f32(&rng.floats(d, 0.2).iter().map(|v| 1.0 + v).collect::<Vec<_>>(), 1, d).unwrap()).collect();
    let (q_in, q_out, q_fin, q_mid) = (rng.quant(&dev, d), rng.quant(&dev, 256), rng.quant(&dev, d), rng.quant(&dev, inter));
    let (w_qkv, w_o) = (rng.weight(&dev, 512, d), rng.weight(&dev, d, 256));
    let (w_ab, w_2) = (rng.weight(&dev, 2 * inter, d), rng.weight(&dev, d, inter));
    let rope = table(9); // the query scale changes inside the sequence
    let blocks = {
        let given = rope.clone(); // the block keeps its own copy of the table
        let b = [
            dev.block(&BlockDesc::PlainAttention { norm_in: &norms[0], q_in: &q_in, w_qkv: &w_qkv, q_out: &q_out, w_o: &w_o, eps, shape: SHAPE, rope: &given }).unwrap(),
            dev.block(&BlockDesc::Ffn { norm_in: &norms[1], q_in: &q_fin, w_ab: &w_ab, q_mid: &q_mid, w_out: &w_2, norm_out: None, eps }).unwrap(),
        ];
        drop(given);
        b
    };
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 11 + 5) % 32).collect();
    let group = vec![3i32; t];

    let h = dev.buffer(t, d).unwrap();
    dev.embed(&table_rows, &ids, &h).unwrap();
    let start = h.read(0, t).unwrap();
    let (n, y) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
    let quantize = |x: &Buffer, q: &Quant| {
        let c = dev.codes(t, q.cols, q.bits).unwrap();
        dev.quantize(x, q, &c).unwrap();
        c
    };
    dev.rmsnorm(&h, &norms[0], eps, None, &n).unwrap();
    let (qkv, a) = (dev.buffer(t, 512).unwrap(), dev.buffer(t, 256).unwrap());
    dev.gemm(&quantize(&n, &q_in), &w_qkv, &qkv).unwrap();
    dev.attention_prepare_table(&qkv, &SHAPE, &rope, None).unwrap();
    dev.attention(&qkv, None, &SHAPE, &Mask::Set { state_len: t, group: &group }, 0, t, &a).unwrap();
    dev.gemm(&quantize(&a, &q_out), &w_o, &y).unwrap();
    dev.add(&h, &y, &h).unwrap();
    let after_attention = h.read(0, t).unwrap();
    dev.rmsnorm(&h, &norms[1], eps, None, &n).unwrap();
    let (ab, mid) = (dev.buffer(t, 2 * inter).unwrap(), dev.buffer(t, inter).unwrap());
    dev.gemm(&quantize(&n, &q_fin), &w_ab, &ab).unwrap();
    dev.swiglu(&ab, &mid).unwrap();
    dev.gemm(&quantize(&mid, &q_mid), &w_2, &y).unwrap();
    dev.add(&h, &y, &h).unwrap();
    let after_ffn = h.read(0, t).unwrap();

    let fused = tol(&dev).1;
    let hb = dev.buffer(t, d).unwrap();
    hb.write(&start).unwrap();
    dev.block_run(&blocks[0], t, &group, &hb).unwrap();
    let got = hb.read(0, t).unwrap();
    assert_close(&got, &after_attention, fused, "after the plain attention block");
    dev.block_run(&blocks[1], t, &group, &hb).unwrap();
    assert_close(&hb.read(0, t).unwrap(), &after_ffn, fused, "after the feed-forward block");

    // attention looks both ways: changing the LAST row changes the FIRST one
    let mut other = start.clone();
    other[(t - 1) * d..].iter_mut().for_each(|v| *v = -*v);
    hb.write(&other).unwrap();
    dev.block_run(&blocks[0], t, &group, &hb).unwrap();
    let moved = hb.read(0, 1).unwrap().iter().zip(&got[..d]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(moved > 1e-3, "the first row does not see the last ({moved})");

    // the head reads rows of the same table past the embedding's
    if caps.flags & CAP_WHOLE_FORWARD != 0 {
        let graph = dev.graph(&blocks, &table_rows, &norms[2], eps).unwrap();
        let (slots, tokens) = ([t as i32 - 1, 0], [33, 39, 32]);
        let got = dev.graph_run(&graph, &ids, t, &group, &slots, &tokens).unwrap();
        let picked = dev.buffer(2, d).unwrap();
        dev.gather(&h, &slots, &picked).unwrap();
        dev.rmsnorm(&picked, &norms[2], eps, None, &picked).unwrap();
        let want = dev.head(&picked, &table_rows, &tokens).unwrap();
        assert_close(&got, &want, fused, "logits from the whole forward");
        assert!(dev.graph_run(&graph, &ids, 5, &group, &slots, &tokens).is_err(), "a graph over a branched sequence");
    }

    // any other context is refused, not read as another mask
    let mut mixed = group.clone();
    mixed[t - 1] = 4;
    for (state_len, g) in [(t - 1, &group), (0, &group), (t, &mixed)] {
        let why = dev.block_run(&blocks[0], state_len, g, &hb).err().expect("a context that is not one chain").to_string();
        assert!(why.contains("one chain"), "{why}");
    }
    let mut short = rope.clone();
    short.inv_freq.truncate(8);
    assert!(dev.block(&BlockDesc::PlainAttention { norm_in: &norms[0], q_in: &q_in, w_qkv: &w_qkv, q_out: &q_out, w_o: &w_o, eps, shape: SHAPE, rope: &short }).is_err());
}

#[test]
fn a_backend_without_them_is_refused_by_name() {
    let none = Features { level: 3, ops: 0, block_kinds: 0, flags: 0 };
    let e = |ops, kinds| none.missing(&Features { level: 2, ops, block_kinds: kinds, flags: 0 }).unwrap();
    assert!(e(OP_ATTENTION_TABLE, 0).contains("glint_attention_prepare_table"));
    assert!(e(0, 1 << BLOCK_PLAIN_ATTENTION).contains("GLINT_BLOCK_PLAIN_ATTENTION"));
    if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
        for old in ["report=level1", "report=level2"] {
            let dev = device_with(old);
            let f = dev.features().unwrap();
            assert!(f.ops & OP_ATTENTION_TABLE == 0 && f.block_kinds & (1 << BLOCK_PLAIN_ATTENTION) == 0, "{old}");
        }
    }
}

fn device_with(opt: &str) -> Device {
    drop(device()); // builds the library, one test at a time
    Device::open(&library(), opt).unwrap()
}
