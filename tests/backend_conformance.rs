//! Conformance of a backend library with `kernels/glint_backend.h`, on small
//! synthetic tensors and against plain Rust arithmetic. Needs no model file.
//!
//! By default it builds and tests the CPU reference backend. To hold another
//! backend to the same tests:
//!   GLINT_TEST_BACKEND=/path/to/libglint_x.so [GLINT_TEST_BACKEND_OPT="k=v"] cargo test --test backend_conformance
//! Integer sums must be exact on every backend; float results are held to a
//! tolerance that depends on the backend's working precision.

#![allow(clippy::type_complexity)]

use glint::backend::*;
use std::path::PathBuf;
use std::sync::OnceLock;

fn library() -> PathBuf {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        if let Some(p) = std::env::var_os("GLINT_TEST_BACKEND") {
            return PathBuf::from(p);
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let out = root.join("target/backends-test");
        let status = std::process::Command::new("make")
            .arg("-C")
            .arg(root.join("kernels/cpu"))
            .arg(format!("OUT={}", out.display()))
            .status()
            .expect("running make for the CPU backend");
        assert!(status.success(), "building the CPU backend failed");
        out.join("libglint_cpu.so")
    })
    .clone()
}

fn device() -> Device {
    let opt = std::env::var("GLINT_TEST_BACKEND_OPT").unwrap_or_else(|_| {
        if std::env::var_os("GLINT_TEST_BACKEND").is_some() { String::new() } else { "threads=3".into() }
    });
    Device::open(&library(), &opt).expect("opening the backend")
}

/// A small deterministic generator (no dependency, same numbers everywhere).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
    fn codes(&mut self, n: usize, bits: u32) -> Vec<i8> {
        let span = 1u64 << bits;
        (0..n).map(|_| ((self.next() % span) as i64 - (span as i64 / 2)) as i8).collect()
    }
    fn signs(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| if self.next() & 1 == 0 { 1 } else { -1 }).collect()
    }
}

fn tol(dev: &Device) -> f32 {
    if dev.caps().unwrap().float_bits >= 32 { 2e-4 } else { 3e-2 }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * scale, "{what}[{i}]: got {g}, want {w} (scale {scale})");
    }
}

fn pack4(codes: &[i8], rows: usize, cols: usize) -> Vec<u8> {
    let stride = cols.div_ceil(2);
    let mut out = vec![0u8; rows * stride];
    for r in 0..rows {
        for c in 0..cols {
            out[r * stride + c / 2] |= ((codes[r * cols + c] as u8) & 0xf) << ((c & 1) * 4);
        }
    }
    out
}

fn as_bytes(v: &[i8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

// ---------------------------------------------------------------- reference

fn ref_rmsnorm(x: &[f32], w: &[f32], eps: f32, d: usize) -> Vec<f32> {
    x.chunks(d)
        .flat_map(|row| {
            let var = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64;
            let r = 1.0 / ((var as f32) + eps).sqrt();
            row.iter().zip(w).map(move |(v, w)| w * (v * r)).collect::<Vec<_>>()
        })
        .collect()
}

/// (rotated values / step, step) per row: where the codes come from.
fn ref_rotate(x: &[f32], signs: &[i8], alpha: f32, d: usize) -> Vec<(Vec<f64>, f32)> {
    x.chunks(d)
        .map(|row| {
            let mut out = vec![0f64; d];
            for b in (0..d).step_by(128) {
                for i in 0..128usize {
                    let mut s = 0f64;
                    for j in 0..128usize {
                        let h = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                        s += h * (row[b + j] * signs[b + j] as f32) as f64;
                    }
                    out[b + i] = s / (128f64).sqrt();
                }
            }
            let rms = (out.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt().max(1e-12);
            let step = alpha as f64 * rms;
            (out.iter().map(|v| v / step).collect(), step as f32)
        })
        .collect()
}

fn ref_gemm(a: &[i8], w: &[i8], t: usize, o: usize, d: usize) -> Vec<i32> {
    let mut out = vec![0i32; t * o];
    for r in 0..t {
        for c in 0..o {
            out[r * o + c] = (0..d).map(|k| a[r * d + k] as i32 * w[c * d + k] as i32).sum();
        }
    }
    out
}

struct Shape {
    heads: usize,
    kv: usize,
    dim: usize,
}

fn ref_prepare(qkv: &mut [f32], s: &Shape, qn: &[f32], kn: &[f32], eps: f32, theta: f64, angles: usize) {
    let cols = (s.heads + 2 * s.kv) * s.dim;
    let half = s.dim / 2;
    for (t, row) in qkv.chunks_mut(cols).enumerate() {
        for h in 0..s.heads + s.kv {
            let v = &mut row[h * s.dim..(h + 1) * s.dim];
            let normed = ref_rmsnorm(v, if h < s.heads { qn } else { kn }, eps, s.dim);
            for i in 0..half {
                let inv = if i < angles { 1.0 / (theta as f32).powf((2 * i) as f32 / s.dim as f32) } else { 0.0 };
                let (sin, cos) = (t as f32 * inv).sin_cos();
                v[i] = normed[i] * cos - normed[i + half] * sin;
                v[i + half] = normed[i + half] * cos + normed[i] * sin;
            }
        }
    }
}

fn ref_attention(qkv: &[f32], gate: Option<&[f32]>, s: &Shape, allowed: &dyn Fn(usize, usize) -> bool) -> Vec<f32> {
    let cols = (s.heads + 2 * s.kv) * s.dim;
    let t = qkv.len() / cols;
    let rep = s.heads / s.kv;
    let mut out = vec![0f32; t * s.heads * s.dim];
    for i in 0..t {
        for h in 0..s.heads {
            let q = &qkv[i * cols + h * s.dim..][..s.dim];
            let koff = (s.heads + h / rep) * s.dim;
            let voff = (s.heads + s.kv + h / rep) * s.dim;
            let scores: Vec<f64> = (0..t)
                .map(|j| {
                    if !allowed(i, j) {
                        return f64::NEG_INFINITY;
                    }
                    let k = &qkv[j * cols + koff..][..s.dim];
                    q.iter().zip(k).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() / (s.dim as f64).sqrt()
                })
                .collect();
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|v| (v - m).exp()).collect();
            let total: f64 = e.iter().sum();
            let g = gate.map_or(1.0, |g| 1.0 / (1.0 + (-(g[i * s.heads + h] as f64)).exp()));
            for d in 0..s.dim {
                let v: f64 = (0..t).map(|j| e[j] / total * qkv[j * cols + voff + d] as f64).sum();
                out[i * s.heads * s.dim + h * s.dim + d] = (v * g) as f32;
            }
        }
    }
    out
}

// -------------------------------------------------------------------- tests

#[test]
fn capabilities_are_coherent() {
    let dev = device();
    let c = dev.caps().unwrap();
    assert!(!c.precisions.is_empty(), "a backend multiplies at least one precision pair");
    assert!(c.float_bits == 16 || c.float_bits == 32);
    assert!(c.flags & (CAP_STAGES | CAP_BLOCKS | CAP_WHOLE_FORWARD) != 0, "at least one level");
    assert!((1..=3).contains(&c.preferred_level));
    let flag = [CAP_STAGES, CAP_BLOCKS, CAP_WHOLE_FORWARD][c.preferred_level as usize - 1];
    assert!(c.flags & flag != 0, "the preferred level is one the backend implements");
    for p in &c.precisions {
        assert!(matches!(p.weight_bits, 4 | 8) && matches!(p.activation_bits, 4 | 8));
    }
}

#[test]
fn integer_sums_are_exact_at_every_native_precision() {
    let dev = device();
    let caps = dev.caps().unwrap();
    let (t, o, d) = (9, 37, 256);
    let mut rng = Rng(7);
    for p in &caps.precisions {
        let (wb, ab) = (p.weight_bits as u32, p.activation_bits as u32);
        let mut wc = rng.codes(o * d, wb);
        let mut ac = rng.codes(t * d, ab);
        // the extremes, so that a saturating multiply-add would be caught
        let (wlo, alo) = (-(1i32 << (wb - 1)) as i8, -(1i32 << (ab - 1)) as i8);
        wc[..d].fill(wlo);
        ac[..d].fill(alo);
        let scale: Vec<f32> = (0..o).map(|i| 0.001 + i as f32 * 1e-4).collect();
        let step: Vec<f32> = (0..t).map(|i| 0.02 + i as f32 * 1e-3).collect();
        let w = if wb == 4 { dev.weight(4, &pack4(&wc, o, d), o, d, &scale) } else { dev.weight(8, as_bytes(&wc), o, d, &scale) }.unwrap();
        let a = dev.codes(t, d, ab).unwrap();
        a.write(&ac, &step).unwrap();
        let (back, back_step) = a.read().unwrap();
        assert_eq!(back, ac, "codes round-trip at {ab} bits");
        assert_eq!(back_step, step);
        let want = ref_gemm(&ac, &wc, t, o, d);
        assert_eq!(want[0], d as i32 * wlo as i32 * alo as i32);
        assert_eq!(dev.gemm_i32(&a, &w).unwrap(), want, "w{wb}a{ab} integer sums");
        if caps.flags & CAP_STAGES != 0 {
            let out = dev.buffer(t, o).unwrap();
            dev.gemm(&a, &w, &out).unwrap();
            let scaled: Vec<f32> = (0..t * o).map(|i| (want[i] as f64 * step[i / o] as f64 * scale[i % o] as f64) as f32).collect();
            assert_close(&out.read(0, t).unwrap(), &scaled, tol(&dev), "scaled GEMM");
        }
    }
}

/// The CPU backend's SIMD kernels: each one this processor has must give the
/// scalar kernel's sums. (Kernels it lacks cannot be run here.)
#[test]
fn every_cpu_kernel_this_processor_has_is_exact() {
    if std::env::var_os("GLINT_TEST_BACKEND").is_some() {
        return;
    }
    let (t, o, d) = (13, 29, 2048 + 37); // a tail after every vector width
    let mut rng = Rng(99);
    let mut wc = rng.codes(o * d, 8);
    let mut ac = rng.codes(t * d, 8);
    wc[..d].fill(-128);
    ac[..d].fill(-128);
    ac[d..2 * d].fill(127);
    let want = ref_gemm(&ac, &wc, t, o, d);
    let mut ran = Vec::new();
    for kernel in ["scalar", "avx2", "avx512bw", "avx-vnni", "avx512-vnni", "neon", "neon-dotprod"] {
        let Ok(dev) = Device::open(&library(), &format!("threads=2;kernel={kernel}")) else { continue };
        let w = dev.weight(8, as_bytes(&wc), o, d, &vec![1.0; o]).unwrap();
        let a = dev.codes(t, d, 8).unwrap();
        a.write(&ac, &vec![1.0; t]).unwrap();
        assert_eq!(dev.gemm_i32(&a, &w).unwrap(), want, "kernel {kernel}");
        assert!(dev.caps().unwrap().device_name.contains(kernel));
        ran.push(kernel);
    }
    assert!(ran.contains(&"scalar"));
    println!("kernels checked on this processor: {ran:?}");
}

#[test]
fn quantizer_rotates_rounds_and_clamps() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 {
        return;
    }
    let (t, d) = (6, 384);
    let mut rng = Rng(11);
    let mut x = rng.floats(t * d, 1.5);
    x[..d].fill(0.0); // an all-zero row: the step is floored, the codes are zero
    let signs = rng.signs(d);
    // a block that the rotation gathers into one coordinate: that code clamps
    for j in 0..128 {
        x[d + j] = 300.0 * signs[j] as f32;
    }
    let widths: std::collections::BTreeSet<u32> = caps.precisions.iter().map(|p| p.activation_bits as u32).collect();
    for bits in widths {
        let alpha = if bits == 8 { 0.031 } else { 0.335 };
        let q = dev.quant(&signs, alpha, bits).unwrap();
        let xb = dev.buffer(t, d).unwrap();
        xb.write(&x).unwrap();
        let out = dev.codes(t, d, bits).unwrap();
        dev.quantize(&xb, &q, &out).unwrap();
        let (codes, step) = out.read().unwrap();
        let (lo, hi) = (-(1i32 << (bits - 1)) as f64, ((1i32 << (bits - 1)) - 1) as f64);
        let near_tie = if caps.float_bits >= 32 { 2e-3 } else { 5e-2 };
        let mut saturated = 0;
        for (r, (ratio, want_step)) in ref_rotate(&x, &signs, alpha, d).iter().enumerate() {
            if r == 0 {
                assert!(codes[..d].iter().all(|c| *c == 0), "a zero row quantizes to zeros");
                continue;
            }
            assert!(((step[r] - want_step) / want_step).abs() < tol(&dev), "step of row {r}: {} vs {want_step}", step[r]);
            for k in 0..d {
                let v = ratio[k];
                let want = v.round_ties_even().clamp(lo, hi);
                let got = codes[r * d + k] as f64;
                saturated += (got == lo || got == hi) as usize;
                // exact unless the value sits on a rounding boundary to within float error
                let on_boundary = ((v - v.floor()) - 0.5).abs() < near_tie && (got - want).abs() <= 1.0;
                assert!(got == want || on_boundary, "bits {bits} row {r} col {k}: code {got}, value {v}");
            }
        }
        assert!(saturated > 0, "the gathered block should clamp at {bits} bits");
    }
}

#[test]
fn float_stages_match_plain_arithmetic() {
    let dev = device();
    if dev.caps().unwrap().flags & CAP_STAGES == 0 {
        return;
    }
    let (t, d, eps) = (11, 64, 1e-5f32);
    let mut rng = Rng(3);
    let tl = tol(&dev);

    // rmsnorm, with and without a residual, and in place
    let x = rng.floats(t * d, 3.0);
    let w = rng.floats(d, 1.0);
    let res = rng.floats(t * d, 1.0);
    let (xb, rb, ob) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
    xb.write(&x).unwrap();
    rb.write(&res).unwrap();
    let wt = dev.tensor_f32(&w, 1, d).unwrap();
    let want = ref_rmsnorm(&x, &w, eps, d);
    dev.rmsnorm(&xb, &wt, eps, None, &ob).unwrap();
    assert_close(&ob.read(0, t).unwrap(), &want, tl, "rmsnorm");
    dev.rmsnorm(&xb, &wt, eps, Some(&rb), &rb).unwrap();
    let with_res: Vec<f32> = want.iter().zip(&res).map(|(a, b)| a + b).collect();
    assert_close(&rb.read(0, t).unwrap(), &with_res, tl, "rmsnorm + residual, written over the residual");
    dev.rmsnorm(&xb, &wt, eps, None, &xb).unwrap();
    assert_close(&xb.read(0, t).unwrap(), &want, tl, "rmsnorm in place");
    assert_close(&ob.read(3, 2).unwrap(), &want[3 * d..5 * d], tl, "reading a row range");

    // swiglu
    let ab = rng.floats(t * 2 * d, 4.0);
    let abb = dev.buffer(t, 2 * d).unwrap();
    abb.write(&ab).unwrap();
    dev.swiglu(&abb, &ob).unwrap();
    let want: Vec<f32> = (0..t * d)
        .map(|i| {
            let (r, c) = (i / d, i % d);
            let (a, b) = (ab[r * 2 * d + c], ab[r * 2 * d + d + c]);
            a / (1.0 + (-a).exp()) * b
        })
        .collect();
    assert_close(&ob.read(0, t).unwrap(), &want, tl, "swiglu");

    // gated causal depthwise convolution
    let k = 7;
    let bcx = rng.floats(t * 3 * d, 1.0);
    let kernel = rng.floats(d * k, 1.0);
    let bb = dev.buffer(t, 3 * d).unwrap();
    bb.write(&bcx).unwrap();
    let kt = dev.tensor_f32(&kernel, d, k).unwrap();
    dev.conv_gate(&bb, &kt, &ob).unwrap();
    let want: Vec<f32> = (0..t * d)
        .map(|i| {
            let (r, c) = (i / d, i % d);
            let mut s = 0f32;
            for j in 0..k {
                if r + j >= k - 1 {
                    let src = r + j - (k - 1);
                    s += kernel[c * k + j] * bcx[src * 3 * d + c] * bcx[src * 3 * d + 2 * d + c];
                }
            }
            s * bcx[r * 3 * d + d + c]
        })
        .collect();
    assert_close(&ob.read(0, t).unwrap(), &want, tl, "conv_gate");

    // float linear, embed, gather, head
    let wl = rng.floats(5 * d, 1.0);
    let lt = dev.tensor_f32(&wl, 5, d).unwrap();
    xb.write(&x).unwrap();
    let lo = dev.buffer(t, 5).unwrap();
    dev.linear(&xb, &lt, &lo).unwrap();
    let want: Vec<f32> = (0..t * 5).map(|i| (0..d).map(|c| x[(i / 5) * d + c] * wl[(i % 5) * d + c]).sum()).collect();
    assert_close(&lo.read(0, t).unwrap(), &want, tl, "linear");

    let table = rng.floats(20 * d, 1.0);
    let tt = dev.tensor_f32(&table, 20, d).unwrap();
    let ids = [3, 19, 0, 3];
    let eb = dev.buffer(4, d).unwrap();
    dev.embed(&tt, &ids, &eb).unwrap();
    let want: Vec<f32> = ids.iter().flat_map(|i| table[*i as usize * d..(*i as usize + 1) * d].to_vec()).collect();
    assert_close(&eb.read(0, 4).unwrap(), &want, tl, "embed");
    let gb = dev.buffer(2, d).unwrap();
    dev.gather(&eb, &[2, 1], &gb).unwrap();
    assert_close(&gb.read(0, 2).unwrap(), &[&want[2 * d..3 * d], &want[d..2 * d]].concat(), tl, "gather");
    let logits = dev.head(&gb, &tt, &[7, 0]).unwrap();
    let dot = |row: &[f32], tok: usize| -> f32 { row.iter().zip(&table[tok * d..(tok + 1) * d]).map(|(a, b)| a * b).sum() };
    assert_close(&logits, &[dot(&want[2 * d..3 * d], 7), dot(&want[2 * d..3 * d], 0), dot(&want[d..2 * d], 7), dot(&want[d..2 * d], 0)], tl, "head");
    assert!(dev.embed(&tt, &[20], &dev.buffer(1, d).unwrap()).is_err(), "a token outside the table is refused");
}

#[test]
fn attention_obeys_its_masks_in_any_query_ranges() {
    let dev = device();
    if dev.caps().unwrap().flags & CAP_STAGES == 0 {
        return;
    }
    let s = Shape { heads: 4, kv: 2, dim: 32 };
    let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 32, reserved: 0 };
    let (t, cols, eps) = (41, (4 + 4) * 32, 1e-5f32);
    let mut rng = Rng(5);
    let raw = rng.floats(t * cols, 2.0);
    let gate = rng.floats(t * s.heads, 2.0);
    let (qn, kn) = (rng.floats(s.dim, 1.0), rng.floats(s.dim, 1.0));
    let (qt, kt) = (dev.tensor_f32(&qn, 1, s.dim).unwrap(), dev.tensor_f32(&kn, 1, s.dim).unwrap());
    let gb = dev.buffer(t, s.heads).unwrap();
    gb.write(&gate).unwrap();
    let tl = tol(&dev) * 5.0;
    // state of 20 tokens, then questions 1 (8 tokens), 2 (9), 3 (4)
    let state_len = 20;
    let group: Vec<i32> = (0..t).map(|i| if i < 20 { -1 } else if i < 28 { 1 } else if i < 37 { 2 } else { 3 }).collect();

    for (theta, angles) in [(1_000_000.0, 8usize), (10_000.0, 16)] {
        let mut prepared = raw.clone();
        ref_prepare(&mut prepared, &s, &qn, &kn, eps, theta, angles);
        let qb = dev.buffer(t, cols).unwrap();
        qb.write(&raw).unwrap();
        dev.attention_prepare(&qb, &shape, &qt, &kt, eps, theta, angles as u32, 0).unwrap();
        assert_close(&qb.read(0, t).unwrap(), &prepared, tl, "attention_prepare (norm + rotation; V untouched)");

        let set = |i: usize, j: usize| i < state_len || j < state_len || group[i] == group[j];
        let window = |i: usize, j: usize| j <= i && j + 6 > i;
        let masks: [(Mask, &dyn Fn(usize, usize) -> bool); 2] = [(Mask::Set { state_len, group: &group }, &set), (Mask::Window(6), &window)];
        for (mask, allowed) in masks {
            let want = ref_attention(&prepared, Some(&gate), &s, allowed);
            let whole = dev.buffer(t, s.heads * s.dim).unwrap();
            dev.attention(&qb, Some(&gb), &shape, &mask, 0, t, &whole).unwrap();
            assert_close(&whole.read(0, t).unwrap(), &want, tl, "attention in one call");
            // the same in uneven ranges, out of order: rows outside a range are left alone
            let parts = dev.buffer(t, s.heads * s.dim).unwrap();
            for (q0, nq) in [(30, 11), (0, 1), (1, 16), (17, 13)] {
                dev.attention(&qb, Some(&gb), &shape, &mask, q0, nq, &parts).unwrap();
            }
            assert_close(&parts.read(0, t).unwrap(), &want, tl, "attention in query ranges");
            let ungated = dev.buffer(t, s.heads * s.dim).unwrap();
            dev.attention(&qb, None, &shape, &mask, 0, t, &ungated).unwrap();
            assert_close(&ungated.read(0, t).unwrap(), &ref_attention(&prepared, None, &s, allowed), tl, "attention without a gate");
        }
    }

    // what the set mask means: a question never sees another question, the state sees them all
    let set = |i: usize, j: usize| i < state_len || j < state_len || group[i] == group[j];
    assert!(set(0, 40) && set(25, 3) && set(25, 21) && set(21, 25), "state both ways; a question both ways within itself");
    assert!(!set(25, 30) && !set(40, 27), "questions do not see each other");
}

#[test]
fn blocks_and_graph_equal_the_stages_they_stand_for() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 || caps.flags & (CAP_BLOCKS | CAP_WHOLE_FORWARD) == 0 {
        return;
    }
    let p = caps.precisions[0];
    let (wb, ab) = (p.weight_bits as u32, p.activation_bits as u32);
    let alpha = if ab == 8 { 0.031 } else { 0.335 };
    let (d, inter, t, eps) = (256usize, 384usize, 23usize, 1e-5f32);
    let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 64, reserved: 0 };
    let qkv_cols = (4 + 2 * 2) * 64;
    let mut rng = Rng(42);
    let mut weight = |o: usize, i: usize| {
        let codes = rng.codes(o * i, wb);
        let scale: Vec<f32> = (0..o).map(|r| 4e-4 + (r % 7) as f32 * 1e-5).collect();
        if wb == 4 { dev.weight(4, &pack4(&codes, o, i), o, i, &scale) } else { dev.weight(8, as_bytes(&codes), o, i, &scale) }.unwrap()
    };
    let (w_in, w_out, w_qkv, w_o, w_ab, w_2) = (weight(3 * d, d), weight(d, d), weight(qkv_cols, d), weight(d, 256), weight(2 * inter, d), weight(d, inter));
    let mut rng = Rng(43);
    let mut quant = |n: usize| dev.quant(&rng.signs(n), alpha, ab).unwrap();
    let (q_cin, q_cout, q_ain, q_aout, q_fin, q_mid) = (quant(d), quant(d), quant(d), quant(256), quant(d), quant(inter));
    let mut rng = Rng(44);
    let mut norm = |n: usize| dev.tensor_f32(&rng.floats(n, 1.0).iter().map(|v| 1.0 + 0.2 * v).collect::<Vec<_>>(), 1, n).unwrap();
    let norms: Vec<Tensor> = (0..9).map(|_| norm(d)).collect();
    let (qn, kn) = (norm(64), norm(64));
    let mut rng = Rng(45);
    let kernel = dev.tensor_f32(&rng.floats(d * 7, 0.5), d, 7).unwrap();
    let gate = dev.tensor_f32(&rng.floats(4 * d, 0.1), 4, d).unwrap();
    let table = dev.tensor_f32(&rng.floats(50 * d, 1.0), 50, d).unwrap();
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7) % 50).collect();
    let state_len = 12;
    let group: Vec<i32> = (0..t).map(|i| if i < 12 { -1 } else if i < 18 { 1 } else { 2 }).collect();
    let (slots, tokens) = ([17, 22], [1, 4, 9]);

    // the stages, in the order the header documents
    let h = dev.buffer(t, d).unwrap();
    dev.embed(&table, &ids, &h).unwrap();
    let (n, y, y2) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
    let quantize = |x: &Buffer, q: &Quant| {
        let c = dev.codes(t, q.cols, q.bits).unwrap();
        dev.quantize(x, q, &c).unwrap();
        c
    };
    // conv block
    dev.rmsnorm(&h, &norms[0], eps, None, &n).unwrap();
    let bcx = dev.buffer(t, 3 * d).unwrap();
    dev.gemm(&quantize(&n, &q_cin), &w_in, &bcx).unwrap();
    dev.conv_gate(&bcx, &kernel, &y).unwrap();
    dev.gemm(&quantize(&y, &q_cout), &w_out, &y2).unwrap();
    dev.rmsnorm(&y2, &norms[1], eps, Some(&h), &h).unwrap();
    // attention blocks: set mask, then a window of 5
    for (ni, window) in [(2, None), (4, Some(5u32))] {
        dev.rmsnorm(&h, &norms[ni], eps, None, &n).unwrap();
        let qkv = dev.buffer(t, qkv_cols).unwrap();
        dev.gemm(&quantize(&n, &q_ain), &w_qkv, &qkv).unwrap();
        let g = dev.buffer(t, 4).unwrap();
        dev.linear(&n, &gate, &g).unwrap();
        dev.attention_prepare(&qkv, &shape, &qn, &kn, eps, 10_000.0, 32, 0).unwrap();
        let a = dev.buffer(t, 256).unwrap();
        let mask = match window {
            Some(w) => Mask::Window(w),
            None => Mask::Set { state_len, group: &group },
        };
        dev.attention(&qkv, Some(&g), &shape, &mask, 0, t, &a).unwrap();
        dev.gemm(&quantize(&a, &q_aout), &w_o, &y2).unwrap();
        dev.rmsnorm(&y2, &norms[ni + 1], eps, Some(&h), &h).unwrap();
    }
    // feed-forward block
    dev.rmsnorm(&h, &norms[6], eps, None, &n).unwrap();
    let abuf = dev.buffer(t, 2 * inter).unwrap();
    dev.gemm(&quantize(&n, &q_fin), &w_ab, &abuf).unwrap();
    let mid = dev.buffer(t, inter).unwrap();
    dev.swiglu(&abuf, &mid).unwrap();
    dev.gemm(&quantize(&mid, &q_mid), &w_2, &y2).unwrap();
    dev.rmsnorm(&y2, &norms[7], eps, Some(&h), &h).unwrap();
    let want_h = h.read(0, t).unwrap();
    let picked = dev.buffer(2, d).unwrap();
    dev.gather(&h, &slots, &picked).unwrap();
    dev.rmsnorm(&picked, &norms[8], eps, None, &picked).unwrap();
    let want_logits = dev.head(&picked, &table, &tokens).unwrap();
    assert!(want_h.iter().all(|v| v.is_finite()) && want_logits.iter().any(|v| *v != 0.0));

    let attn = |ni: usize, window: Option<u32>| BlockDesc::Attention {
        norm_in: &norms[ni],
        q_in: &q_ain,
        w_qkv: &w_qkv,
        gate: &gate,
        q_norm: &qn,
        k_norm: &kn,
        q_out: &q_aout,
        w_o: &w_o,
        norm_out: &norms[ni + 1],
        eps,
        shape,
        rope_theta: 10_000.0,
        rope_angles: 32,
        window,
    };
    let blocks = vec![
        dev.block(&BlockDesc::Conv { norm_in: &norms[0], q_in: &q_cin, w_in: &w_in, kernel: &kernel, q_out: &q_cout, w_out: &w_out, norm_out: &norms[1], eps }).unwrap(),
        dev.block(&attn(2, None)).unwrap(),
        dev.block(&attn(4, Some(5))).unwrap(),
        dev.block(&BlockDesc::Ffn { norm_in: &norms[6], q_in: &q_fin, w_ab: &w_ab, q_mid: &q_mid, w_out: &w_2, norm_out: &norms[7], eps }).unwrap(),
    ];
    // Fused kernels may round differently from the stages, and a rounding
    // boundary crossed is a whole quantization step: hold fused levels to the
    // size of that noise, not to float error. The reference backend composes
    // its stages, so it must agree to float error.
    let fused_tol = if caps.flags & CAP_REFERENCE != 0 { tol(&dev) } else { 0.1 };
    if caps.flags & CAP_BLOCKS != 0 {
        let hb = dev.buffer(t, d).unwrap();
        dev.embed(&table, &ids, &hb).unwrap();
        for b in &blocks {
            dev.block_run(b, state_len, &group, &hb).unwrap();
        }
        assert_close(&hb.read(0, t).unwrap(), &want_h, fused_tol, "hidden state after the blocks");
    }
    if caps.flags & CAP_WHOLE_FORWARD != 0 && caps.flags & CAP_BLOCKS != 0 {
        let graph = dev.graph(&blocks, &table, &norms[8], eps).unwrap();
        let got = dev.graph_run(&graph, &ids, state_len, &group, &slots, &tokens).unwrap();
        assert_close(&got, &want_logits, fused_tol, "logits from the whole-forward call");
        drop(graph);
    }
    drop(blocks);
}

#[test]
fn errors_are_reported_not_fatal() {
    let dev = device();
    let (a, b) = (dev.buffer(3, 8).unwrap(), dev.buffer(4, 8).unwrap());
    let w = dev.tensor_f32(&[1.0; 8], 1, 8).unwrap();
    if dev.caps().unwrap().flags & CAP_STAGES != 0 {
        let e = dev.rmsnorm(&a, &w, 1e-5, None, &b).unwrap_err().to_string();
        assert!(e.contains("rmsnorm"), "{e}");
    }
    assert!(dev.quant(&[1, -1, 0], 0.03, 8).is_err(), "a quantizer width that is not a multiple of 128, or a sign of 0");
    assert!(Device::open(&library(), "no_such_option=1").is_err() || std::env::var_os("GLINT_TEST_BACKEND").is_some());
    dev.sync().unwrap();
}
