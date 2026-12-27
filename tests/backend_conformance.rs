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
        out.join(format!("libglint_cpu{}", std::env::consts::DLL_SUFFIX))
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

/// What a GEMM multiplies: a pair of integer widths, or a float weight format and an activation code type.
#[derive(Clone, Copy, Debug)]
enum Pair {
    Int(u32, u32),
    Float(FloatFormat, u32),
}

/// The backend's first integer pair and up to three float ones: without block scales, with them, and NVFP4 on both sides.
fn pairs(dev: &Device) -> Vec<Pair> {
    let caps = dev.caps().unwrap();
    let p = caps.precisions[0];
    let mut out = vec![Pair::Int(p.weight_bits as u32, p.activation_bits as u32)];
    out.extend(caps.floats.iter().filter(|f| matches!(f.name().as_str(), "fp8" | "mxfp4" | "nvfp4 x nvfp4")).map(|f| Pair::Float(f.format, f.activation)));
    out
}

impl Pair {
    fn weight(&self, dev: &Device, rng: &mut Rng, o: usize, i: usize, scale: &[f32]) -> Weight {
        match self {
            Pair::Int(4, _) => dev.weight(4, &pack4(&rng.codes(o * i, 4), o, i), o, i, scale).unwrap(),
            Pair::Int(..) => dev.weight(8, as_bytes(&rng.codes(o * i, 8)), o, i, scale).unwrap(),
            Pair::Float(f, _) => {
                let (codes, blocks) = float_codes(rng, f, o, i, true);
                // about the magnitude of random 8-bit integers
                let up = if f.element == ELEMENT_E2M1 { 8.0 } else { 1.0 };
                dev.weight_float(f, &codes, &blocks, o, i, &scale.iter().map(|s| s * up).collect::<Vec<_>>()).unwrap()
            }
        }
    }
    fn quant(&self, dev: &Device, rng: &mut Rng, n: usize) -> Quant {
        match self {
            Pair::Int(_, ab) => dev.quant(&rng.signs(n), if *ab == 8 { 0.031 } else { 0.335 }, *ab).unwrap(),
            Pair::Float(_, act) => dev.quant_float(n, *act).unwrap(),
        }
    }
}

/// Random codes and block scales of a format, in its packing: no NaN or infinity, block exponents within 7 octaves and,
/// for 8-bit elements under a block scale, elements that stay inside E4M3's range (all a backend that holds E4M3 takes).
/// `together`: a row's block scales fold into its E4M3 codes exactly; otherwise any code under any scale, as a real mxfp8 file has.
fn float_codes(rng: &mut Rng, f: &FloatFormat, o: usize, d: usize, together: bool) -> (Vec<u8>, Vec<u8>) {
    let codes = (0..o * f.stride(d))
        .map(|_| {
            let c = (rng.next() % 256) as u8;
            match f.element {
                ELEMENT_E4M3 if f.block != 0 && together => (c & 0x87) | ((4 + (rng.next() % 7) as u8) << 3),
                ELEMENT_E4M3 if c & 0x7f == 0x7f => c - 1,
                ELEMENT_E5M2 if c & 0x7f >= 0x7c => c & 0x83,
                _ => c,
            }
        })
        .collect();
    let blocks = (0..o * f.blocks(d))
        .map(|_| match f.scale_type {
            SCALE_E8M0 => 124 + (rng.next() % 7) as u8,
            _ => (5 + (rng.next() % 5) as u8) << 3 | (rng.next() % 8) as u8,
        })
        .collect();
    (codes, blocks)
}

fn small_float(c: u8, exp_bits: u32, man_bits: u32, bias: i32) -> f64 {
    let man = (c & ((1 << man_bits) - 1)) as f64 / (1 << man_bits) as f64;
    let exp = ((c >> man_bits) & ((1 << exp_bits) - 1)) as i32;
    let sign = if (c >> (man_bits + exp_bits)) & 1 == 1 { -1.0 } else { 1.0 };
    sign * if exp == 0 { man * 2f64.powi(1 - bias) } else { (1.0 + man) * 2f64.powi(exp - bias) }
}
fn e4m3(c: u8) -> f64 {
    small_float(c, 4, 3, 7)
}

/// The values a float weight stands for, without its row scales.
fn float_values(f: &FloatFormat, codes: &[u8], blocks: &[u8], o: usize, d: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for r in 0..o {
        for k in 0..d {
            let v = match f.element {
                ELEMENT_E4M3 => e4m3(codes[r * d + k]),
                ELEMENT_E5M2 => small_float(codes[r * d + k], 5, 2, 15),
                _ => small_float((codes[r * f.stride(d) + k / 2] >> ((k % 2) * 4)) & 0xf, 2, 1, 1),
            };
            let s = match f.scale_type {
                SCALE_NONE => 1.0,
                SCALE_E8M0 => 2f64.powi(blocks[r * f.blocks(d) + k / f.block as usize] as i32 - 127),
                _ => e4m3(blocks[r * f.blocks(d) + k / f.block as usize]),
            };
            out.push(v * s);
        }
    }
    out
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

/// Hardware limits are the only gaps a card may have; the CPU has none. Every number format a build can be in runs on
/// the CPU backend, however slowly.
#[test]
fn the_cpu_backend_runs_every_number_format() {
    if std::env::var_os("GLINT_TEST_BACKEND").is_some() {
        return;
    }
    let caps = device().caps().unwrap();
    for (w, a) in [(8, 8), (4, 8), (4, 4), (8, 4)] {
        assert!(caps.runs(w, a), "{w}-bit weights x {a}-bit activations");
    }
    let names: Vec<String> = caps.floats.iter().map(|s| s.name().to_string()).collect();
    for f in ["fp8", "mxfp8", "mxfp4", "nvfp4", "nvfp4 x nvfp4"] {
        assert!(names.iter().any(|n| n == f), "{f} is not among {names:?}");
    }
}

/// A backend may keep packed 4-bit weights in an order that suits the activations they meet: the same weight under
/// 8-bit, then 4-bit, then 8-bit activations gives the exact sums each time.
#[test]
fn a_4_bit_weight_serves_both_activation_widths() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if !caps.runs(4, 8) || !caps.runs(4, 4) {
        return;
    }
    for (t, o, d) in [(9, 37, 256), (130, 300, 384), (33, 512, 128)] {
        let mut rng = Rng(d as u64);
        let wc = rng.codes(o * d, 4);
        let w = dev.weight(4, &pack4(&wc, o, d), o, d, &vec![1.0; o]).unwrap();
        for bits in [8, 4, 8, 8, 4] {
            let ac = rng.codes(t * d, bits);
            let a = dev.codes(t, d, bits).unwrap();
            a.write(&ac, &vec![1.0; t]).unwrap();
            assert!(dev.gemm_i32(&a, &w).unwrap() == ref_gemm(&ac, &wc, t, o, d), "[{t}, {o}, {d}] under {bits}-bit activations");
        }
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

#[test]
fn float_formats_are_reported_with_their_feature_flag() {
    let dev = device();
    let (caps, f) = (dev.caps().unwrap(), dev.features().unwrap());
    assert_eq!(!caps.floats.is_empty(), f.flags & FEATURE_FLOAT_CODES != 0, "the flag, and at least one format");
    for s in &caps.floats {
        assert!(matches!(s.activation, CODES_E4M3 | CODES_NVFP4));
        assert!((1..=3).contains(&s.format.element) && s.format.scale_type <= SCALE_E4M3 && s.format.reserved == 0);
        assert_eq!(s.format.scale_type == SCALE_NONE, s.format.block == 0);
        assert!(matches!(s.weight_bits, 4 | 8 | 16 | 32) && s.relative_rate >= 0.0);
        println!("{} native {} held in {} bits, rate {}", s.name(), s.native, s.weight_bits, s.relative_rate);
    }
    if std::env::var_os("GLINT_TEST_BACKEND").is_none() {
        // the CPU backend runs every number format there is, however slowly
        let pairs: Vec<_> = caps.precisions.iter().map(|p| (p.weight_bits, p.activation_bits)).collect();
        assert!([(8, 8), (4, 8), (8, 4), (4, 4)].iter().all(|p| pairs.contains(p)), "{pairs:?}");
        assert_eq!(caps.floats.iter().map(|s| s.name()).collect::<Vec<_>>(), ["fp8", "e5m2", "fp4", "mxfp8", "mxfp4", "nvfp4", "nvfp4 x nvfp4"]);
    }
}

/// Random activation codes as `Codes::write` takes them, the first row at the largest value, and what they stand for.
fn activation_codes(rng: &mut Rng, kind: u32, t: usize, d: usize) -> (Vec<i8>, Vec<f64>) {
    let (w, mut codes, mut values) = (codes_width(d, kind), Vec::new(), Vec::new());
    for r in 0..t {
        let row: Vec<u8> = (0..w)
            .map(|i| {
                let c = (rng.next() % 256) as u8;
                match kind {
                    CODES_NVFP4 if i < d => if r == 0 { 7 } else { c & 0xf },
                    CODES_NVFP4 => if r == 0 { 0x7e } else { 1 + c % 0x7e },
                    _ if r == 0 => 0x7e,
                    _ => if c & 0x7f == 0x7f { c - 1 } else { c },
                }
            })
            .collect();
        values.extend((0..d).map(|k| if kind == CODES_NVFP4 { small_float(row[k], 2, 1, 1) * e4m3(row[d + k / 16]) } else { e4m3(row[k]) }));
        codes.extend(row.iter().map(|c| *c as i8));
    }
    (codes, values)
}

/// The part of a sum's terms a device's E4M3 matrix instruction may lose. An RTX 40 adds 16 products aligned to the
/// largest of them and drops what lies below about 2^-14 of it, in CUDA and in Vulkan alike; the other cards here keep
/// float32's precision. Asked of the device itself: two large products that cancel, beside a small one.
fn float_adder_loss(dev: &Device, f: &FloatFormat) -> f64 {
    let small = |down: i32| {
        let (ea, ew) = ((17 - down).div_euclid(2), 17 - down - (17 - down).div_euclid(2));
        let (mut a, mut w) = (vec![0i8; 128], vec![0i8; 128]);
        (a[0], w[0], a[1], w[1]) = (0x7e, 0x7e, 0x7e, 0xfeu8 as i8); // 448 * 448 = 1.5 * 2^17, and minus that
        (a[2], w[2]) = (((ea + 7) << 3) as i8, ((ew + 7) << 3) as i8); // 2^(17 - down)
        let weight = dev.weight_float(f, as_bytes(&w), &[], 1, 128, &[1.0]).unwrap();
        let (c, o) = (dev.codes(1, 128, CODES_E4M3).unwrap(), dev.buffer(1, 1).unwrap());
        c.write(&a, &[2f32.powi(down - 17)]).unwrap();
        dev.gemm(&c, &weight, &o).unwrap();
        o.read(0, 1).unwrap()[0]
    };
    assert_eq!(small(10), 1.0, "a term 2^-10 of the largest is kept");
    // 16 terms, each cut by up to 2^-14 of the largest
    if small(18) == 1.0 { 2e-6 } else { 2f64.powi(-10) }
}

/// Every float format against the same sum in float64. The error allowed is what float32 partial sums (or the device's
/// own adder, `float_adder_loss`) can make of the terms, plus the rounding of the output buffer: a wrong block scale, a
/// shifted row or a misread code shows.
#[test]
fn float_sums_match_exact_arithmetic_in_every_format() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 {
        return;
    }
    // formats held as E4M3 share fp8's instruction; the wider routes and NVFP4's do not
    let loss = caps.floats.iter().find(|s| s.format.name() == "fp8" && s.activation == CODES_E4M3).map_or(2e-6, |s| float_adder_loss(&dev, &s.format));
    // widths that end inside a block, inside a byte of 4-bit codes, and inside a vector register
    for (t, o, d) in [(9, 37, 256), (70, 131, 384), (3, 5, 331)] {
        let mut rng = Rng(17 + d as u64);
        for s in &caps.floats {
            let f = &s.format;
            let (codes, blocks) = float_codes(&mut rng, f, o, d, d == 256);
            let scale: Vec<f32> = (0..o).map(|i| (0.001 + i as f32 * 1e-4) * if i % 2 == 0 { 1.0 } else { -0.5 }).collect();
            let step: Vec<f32> = (0..t).map(|i| 1e-4 + i as f32 * 1e-6).collect();
            let (ac, av) = activation_codes(&mut rng, s.activation, t, d);
            // every quantized width is a multiple of 128 (glint_backend.h): a backend may refuse another, not get it wrong
            let w = match dev.weight_float(f, &codes, &blocks, o, d, &scale) {
                Err(_) if d % 128 != 0 => continue,
                w => w.unwrap(),
            };
            let a = dev.codes(t, d, s.activation).unwrap();
            a.write(&ac, &step).unwrap();
            let (back, back_step) = a.read().unwrap();
            assert_eq!((back, back_step), (ac.clone(), step.clone()), "codes round-trip");
            let out = dev.buffer(t, o).unwrap();
            dev.gemm(&a, &w, &out).unwrap();
            let got = out.read(0, t).unwrap();
            let v = float_values(f, &codes, &blocks, o, d);
            let round = if caps.float_bits >= 32 { 1e-6 } else { 1.1e-3 };
            let mut worst = 0f64;
            for r in 0..t {
                for c in 0..o {
                    let k = step[r] as f64 * scale[c] as f64;
                    let terms = (0..d).map(|i| av[r * d + i] * v[c * d + i]);
                    let (sum, size) = terms.fold((0f64, 0f64), |(s, z), x| (s + x, z + x.abs()));
                    let off = (got[r * o + c] as f64 - sum * k).abs();
                    let allowed = if s.native == 1 && s.activation == CODES_E4M3 { loss } else { 2e-6 } * size * k.abs() + round * (sum * k).abs() + 1e-7;
                    worst = worst.max(off / allowed);
                    assert!(off <= allowed, "{} [{t}, {o}, {d}] row {r} col {c}: got {}, want {}, allowed {allowed}", s.name(), got[r * o + c], sum * k);
                }
            }
            println!("{:<13} [{t}, {o}, {d}]: worst error {worst:.3} of the allowed ({loss:.1e} of the terms)", s.name());
        }
    }
}

#[test]
fn float_quantizer_takes_the_nearest_value() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 || caps.floats.is_empty() {
        return;
    }
    let (t, d) = (7, 384);
    let mut rng = Rng(21);
    // magnitudes over 24 octaves, so normal, subnormal and zero codes all occur
    let mut x: Vec<f32> = (0..t * d).map(|_| rng.unit() * 2f32.powi(-((rng.next() % 14) as i32))).collect();
    x[..d].fill(0.0);
    x[d + 5] = -37.5; // one value far above its row
    x[2 * d] = -0.0;
    let q = dev.quant_float(d, CODES_E4M3).unwrap();
    let xb = dev.buffer(t, d).unwrap();
    xb.write(&x).unwrap();
    let out = dev.codes(t, d, CODES_E4M3).unwrap();
    dev.quantize(&xb, &q, &out).unwrap();
    let (codes, step) = out.read().unwrap();
    let grid: Vec<f64> = (0..127u8).map(e4m3).collect();
    let near_tie = if caps.float_bits >= 32 { 1e-5 } else { 2e-2 };
    let mut subnormal = 0;
    for r in 0..t {
        let row = &x[r * d..(r + 1) * d];
        let want_step = row.iter().fold(1e-12f64, |m, v| m.max(v.abs() as f64)) / 448.0;
        if r > 0 {
            assert!(((step[r] as f64 - want_step) / want_step).abs() < near_tie, "step of row {r}: {} vs {want_step}", step[r]);
        }
        for k in 0..d {
            let c = codes[r * d + k] as u8;
            let v = row[k] as f64 / want_step;
            assert!(c & 0x7f != 0x7f && c != 0x80, "row {r} col {k}: code {c:#x}");
            assert!(c & 0x7f == 0 || (c & 0x80 != 0) == (v < 0.0), "sign of row {r} col {k}");
            let got = (e4m3(c & 0x7f) - v.abs()).abs();
            let best = grid.iter().map(|g| (g - v.abs()).abs()).fold(f64::MAX, f64::min);
            assert!(got <= best + near_tie * v.abs() + 1e-9, "row {r} col {k}: {v} became {}", e4m3(c));
            subnormal += (c & 0x7f != 0 && c & 0x7f < 8) as usize;
        }
    }
    assert!(codes[..d].iter().all(|c| *c == 0), "a zero row quantizes to zeros");
    assert_eq!(codes[d + 5] as u8, 0xfe, "the largest magnitude becomes the largest code");
    assert!(subnormal > 20, "{subnormal} subnormal codes");
}

/// NVFP4 activations: the step, every block's scale and every code are the nearest ones the header defines.
#[test]
fn float_nvfp4_quantizer_takes_the_nearest_scales_and_values() {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 || !caps.floats.iter().any(|f| f.activation == CODES_NVFP4) {
        return;
    }
    let (t, d, w) = (7, 384, 384 + 24);
    let mut rng = Rng(23);
    // each block its own magnitude, over 13 octaves
    let mut x: Vec<f32> = (0..t * d / 16).flat_map(|_| { let m = 2f32.powi(-((rng.next() % 14) as i32)); (0..16).map(|_| rng.unit() * m).collect::<Vec<_>>() }).collect();
    x[..d].fill(0.0);
    x[d..d + 16].fill(0.0); // a block of zeros in a row that has others
    x[2 * d + 5] = -37.5;
    let (xb, out) = (dev.buffer(t, d).unwrap(), dev.codes(t, d, CODES_NVFP4).unwrap());
    xb.write(&x).unwrap();
    dev.quantize(&xb, &dev.quant_float(d, CODES_NVFP4).unwrap(), &out).unwrap();
    let (codes, step) = out.read().unwrap();
    let grid: Vec<f64> = (0..8u8).map(|c| small_float(c, 2, 1, 1)).collect();
    let near = if caps.float_bits >= 32 { 1e-5 } else { 2e-2 };
    for r in 0..t {
        let (row, c) = (&x[r * d..(r + 1) * d], &codes[r * w..(r + 1) * w]);
        let want = row.iter().fold(1e-12f64, |m, v| m.max(v.abs() as f64)) / 2688.0;
        assert!(r == 0 || ((step[r] as f64 - want) / want).abs() < near, "step of row {r}");
        for b in 0..d / 16 {
            let block = &row[b * 16..(b + 1) * 16];
            let (s, ideal) = (e4m3(c[d + b] as u8), block.iter().fold(0f64, |m, v| m.max(v.abs() as f64)) / want / 6.0);
            let best = (1..127u8).map(|c| (e4m3(c) - ideal).abs()).fold(f64::MAX, f64::min);
            assert!((s - ideal).abs() <= best + near * ideal + 1e-9, "row {r} block {b}: scale {s} for {ideal}");
            for (k, v) in block.iter().enumerate() {
                let (code, v) = (c[b * 16 + k] as u8, *v as f64 / want / s);
                assert!(code < 16 && code != 8 && (code & 7 == 0 || (code & 8 != 0) == (v < 0.0)), "row {r} block {b}: code {code:#x} for {v}");
                let best = grid.iter().map(|g| (g - v.abs()).abs()).fold(f64::MAX, f64::min);
                assert!((small_float(code & 7, 2, 1, 1) - v.abs()).abs() <= best + near * v.abs() + 1e-9, "row {r} block {b}: {v} became code {code}");
            }
        }
    }
    assert!(codes[..d].iter().all(|c| *c == 0), "a zero row quantizes to zeros");
}

#[test]
fn float_codes_are_refused_where_they_do_not_belong() {
    let dev = device();
    if dev.caps().unwrap().floats.is_empty() {
        return;
    }
    let fp8 = FloatFormat { element: ELEMENT_E4M3, ..Default::default() };
    let mx = FloatFormat { element: ELEMENT_E2M1, scale_type: SCALE_E8M0, block: 32, reserved: 0 };
    let refused = |f: &FloatFormat, codes: &[u8], blocks: &[u8]| dev.weight_float(f, codes, blocks, 1, 128, &[1.0]).err().map(|e| e.to_string());
    assert!(refused(&fp8, &[0x7f; 128], &[]).unwrap().contains("NaN"));
    assert!(refused(&mx, &[0x11; 64], &[0xff; 4]).unwrap().contains("block scale"));
    assert!(refused(&FloatFormat { block: 32, ..fp8 }, &[1; 128], &[127; 4]).is_some(), "a block without a scale type");
    assert!(refused(&FloatFormat { element: 9, ..fp8 }, &[1; 128], &[]).is_some());
    // block scales 80 octaves apart fit neither E4M3 nor float16: refused rather than rounded, unless the product applies the scales itself
    assert!(refused(&mx, &[0x11; 64], &[127, 47, 127, 127]).is_none_or(|e| e.contains("exactly")));
    let fw = dev.weight_float(&mx, &[0x11; 64], &[127, 126, 125, 127], 1, 128, &[1.0]).unwrap();
    let iw = dev.weight(8, &[1; 128], 1, 128, &[1.0]).unwrap();
    let (fa, ia) = (dev.codes(1, 128, CODES_E4M3).unwrap(), dev.codes(1, 128, 8).unwrap());
    let out = dev.buffer(1, 1).unwrap();
    assert!(fa.write(&[0x7f; 128], &[1.0]).is_err(), "a NaN code");
    fa.write(&[1; 128], &[1.0]).unwrap();
    ia.write(&[1; 128], &[1.0]).unwrap();
    assert!(dev.gemm(&fa, &iw, &out).is_err() && dev.gemm(&ia, &fw, &out).is_err(), "float codes with an integer weight, and the reverse");
    assert!(dev.gemm_i32(&fa, &fw).is_err(), "float codes have no integer sums");
    let xb = dev.buffer(1, 128).unwrap();
    xb.write(&[1.0; 128]).unwrap();
    assert!(dev.quantize(&xb, &dev.quant_float(128, CODES_E4M3).unwrap(), &ia).is_err() && dev.quantize(&xb, &dev.quant(&[1; 128], 0.03, 8).unwrap(), &fa).is_err());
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

    // SenseNova's full-attention form: an empty state and one group make every
    // query see every key, including keys after the query. Check the actual
    // backend result against plain arithmetic, not only the mask predicate.
    let full_group = vec![1; t];
    let full = Mask::Set { state_len: 0, group: &full_group };
    let mut full_prepared = raw.clone();
    ref_prepare(&mut full_prepared, &s, &qn, &kn, eps, 10_000.0, 16);
    let full_qb = dev.buffer(t, cols).unwrap();
    full_qb.write(&raw).unwrap();
    dev.attention_prepare(&full_qb, &shape, &qt, &kt, eps, 10_000.0, 16, 0).unwrap();
    let full_want = ref_attention(&full_prepared, Some(&gate), &s, &|_, _| true);
    let full_got = dev.buffer(t, s.heads * s.dim).unwrap();
    dev.attention(&full_qb, Some(&gb), &shape, &full, 0, t, &full_got).unwrap();
    assert_close(&full_got.read(0, t).unwrap(), &full_want, tl, "empty-state one-group set mask is full attention");
    let causal = Mask::Window(u32::MAX);
    let causal_got = dev.buffer(t, s.heads * s.dim).unwrap();
    dev.attention(&full_qb, Some(&gb), &shape, &causal, 0, t, &causal_got).unwrap();
    let causal_want = ref_attention(&full_prepared, Some(&gate), &s, &|i, j| j <= i);
    assert_close(&causal_got.read(0, t).unwrap(), &causal_want, tl, "window mask remains causal");
    assert!(full_want.iter().zip(&causal_want).any(|(a, b)| (a - b).abs() > tl), "the two masks must produce different outputs");
}

#[test]
fn blocks_and_graph_equal_the_stages_they_stand_for() {
    for pair in pairs(&device()) {
        println!("{pair:?}");
        blocks_and_graph_equal_the_stages_they_stand_for_with(pair);
    }
}

fn blocks_and_graph_equal_the_stages_they_stand_for_with(pair: Pair) {
    let dev = device();
    let caps = dev.caps().unwrap();
    if caps.flags & CAP_STAGES == 0 || caps.flags & (CAP_BLOCKS | CAP_WHOLE_FORWARD) == 0 {
        return;
    }
    let (d, inter, t, eps) = (256usize, 384usize, 23usize, 1e-5f32);
    let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 64, reserved: 0 };
    let qkv_cols = (4 + 2 * 2) * 64;
    let mut rng = Rng(42);
    let mut weight = |o: usize, i: usize| {
        let scale: Vec<f32> = (0..o).map(|r| 4e-4 + (r % 7) as f32 * 1e-5).collect();
        pair.weight(&dev, &mut rng, o, i, &scale)
    };
    let (w_in, w_out, w_qkv, w_o, w_ab, w_2) = (weight(3 * d, d), weight(d, d), weight(qkv_cols, d), weight(d, 256), weight(2 * inter, d), weight(d, inter));
    let mut rng = Rng(43);
    let mut quant = |n: usize| pair.quant(&dev, &mut rng, n);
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
        dev.block(&BlockDesc::Conv { norm_in: &norms[0], q_in: &q_cin, w_in: &w_in, kernel: &kernel, q_out: &q_cout, w_out: &w_out, norm_out: Some(&norms[1]), eps, branch: false }).unwrap(),
        dev.block(&attn(2, None)).unwrap(),
        dev.block(&attn(4, Some(5))).unwrap(),
        dev.block(&BlockDesc::Ffn { norm_in: &norms[6], q_in: &q_fin, w_ab: &w_ab, q_mid: &q_mid, w_out: &w_2, norm_out: Some(&norms[7]), eps }).unwrap(),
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
        // feature level 3: the same forward with embedding rows replaced by given features
        let f = dev.features().unwrap();
        if f.flags & FEATURE_GRAPH_FEATURES != 0 && f.ops & OP_SCATTER != 0 {
            let mut rng = Rng(46);
            let (rows, feats) = ([3i32, 9, 4], rng.floats(3 * d, 1.0));
            let fb = dev.buffer(3, d).unwrap();
            fb.write(&feats).unwrap();
            let hb = dev.buffer(t, d).unwrap();
            dev.embed(&table, &ids, &hb).unwrap();
            dev.scatter(&fb, &rows, &hb).unwrap();
            for b in &blocks {
                dev.block_run(b, state_len, &group, &hb).unwrap();
            }
            dev.gather(&hb, &slots, &picked).unwrap();
            dev.rmsnorm(&picked, &norms[8], eps, None, &picked).unwrap();
            let want = dev.head(&picked, &table, &tokens).unwrap();
            let got = dev.graph_run_features(&graph, &ids, state_len, &group, &slots, &tokens, &fb, &rows).unwrap();
            assert_close(&got, &want, fused_tol, "logits from the whole-forward call with features");
            assert!(got.iter().zip(&want_logits).any(|(a, b)| (a - b).abs() > 1e-3), "the features change the answer");
        }
        drop(graph);
    }
    drop(blocks);
}

// ------------------------------------------------- feature level 2 (reference)

/// The row before each row along its own chain, and each row's position, for
/// a state of `state_len` rows followed by branches (`glint_backend.h`,
/// "Branched sequences").
fn ref_chain(state_len: usize, group: &[i32]) -> (Vec<Option<usize>>, Vec<i32>) {
    let t = group.len();
    let mut pred = vec![None; t];
    let mut pos = vec![0i32; t];
    for i in 0..t {
        let first = i >= state_len && (i == state_len || group[i] != group[i - 1]);
        pred[i] = if first { state_len.checked_sub(1) } else { i.checked_sub(1) };
        pos[i] = pred[i].map_or(0, |p| pos[p] + 1);
    }
    (pred, pos)
}

#[allow(clippy::too_many_arguments)]
fn ref_prepare_rope(qkv: &mut [f32], s: &Shape, qn: &[f32], kn: &[f32], eps: f32, theta: f64, rope_dim: usize, pos: &[i32]) {
    let cols = (s.heads + 2 * s.kv) * s.dim;
    let half = rope_dim / 2;
    for (t, row) in qkv.chunks_mut(cols).enumerate() {
        for h in 0..s.heads + s.kv {
            let v = &mut row[h * s.dim..(h + 1) * s.dim];
            let normed = ref_rmsnorm(v, if h < s.heads { qn } else { kn }, eps, s.dim);
            v.copy_from_slice(&normed);
            for i in 0..half {
                let inv = 1.0 / (theta as f32).powf((2 * i) as f32 / rope_dim as f32);
                let (sin, cos) = (pos[t] as f32 * inv).sin_cos();
                v[i] = normed[i] * cos - normed[i + half] * sin;
                v[i + half] = normed[i + half] * cos + normed[i] * sin;
            }
        }
    }
}

struct Gdn {
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    k: usize,
}

/// The gated delta net exactly as the header writes it, in double precision,
/// one row after another along `pred`.
#[allow(clippy::too_many_arguments)]
fn ref_gdn(g: &Gdn, qkv: &[f32], z: &[f32], ab: &[f32], kernel: &[f32], a_log: &[f32], dt_bias: &[f32], norm: &[f32], eps: f32, pred: &[Option<usize>]) -> Vec<f32> {
    let c = 2 * g.hk * g.dk + g.hv * g.dv;
    let t = qkv.len() / c;
    let silu = |v: f64| v / (1.0 + (-v).exp());
    // 1, 2: convolution along the chain, SiLU, unit queries and keys
    let mut conv = vec![0f64; t * c];
    for r in 0..t {
        let mut src = Some(r);
        for n in 0..g.k {
            let Some(p) = src else { break };
            for ch in 0..c {
                conv[r * c + ch] += kernel[ch * g.k + (g.k - 1 - n)] as f64 * qkv[p * c + ch] as f64;
            }
            src = pred[p];
        }
        for ch in 0..c {
            conv[r * c + ch] = silu(conv[r * c + ch]);
        }
        for head in 0..2 * g.hk {
            let v = &mut conv[r * c + head * g.dk..][..g.dk];
            let n = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt() * if head < g.hk { (g.dk as f64).sqrt() } else { 1.0 };
            v.iter_mut().for_each(|x| *x /= n);
        }
    }
    // 3, 4: the recurrence and the gated norm; S after every row is kept so a branch can start from the state's
    let mut out = vec![0f32; t * g.hv * g.dv];
    for h in 0..g.hv {
        let kh = h / (g.hv / g.hk);
        let mut states: Vec<Vec<f64>> = Vec::with_capacity(t);
        for r in 0..t {
            let mut s = pred[r].map_or_else(|| vec![0f64; g.dk * g.dv], |p| states[p].clone());
            let row = &conv[r * c..(r + 1) * c];
            let (q, k, v) = (&row[kh * g.dk..][..g.dk], &row[(g.hk + kh) * g.dk..][..g.dk], &row[2 * g.hk * g.dk + h * g.dv..][..g.dv]);
            let beta = 1.0 / (1.0 + (-(ab[r * 2 * g.hv + g.hv + h] as f64)).exp());
            let a = ab[r * 2 * g.hv + h] as f64 + dt_bias[h] as f64;
            let decay = (-(a_log[h] as f64).exp() * a.exp().ln_1p()).exp();
            s.iter_mut().for_each(|x| *x *= decay);
            let u: Vec<f64> = (0..g.dv).map(|j| v[j] - (0..g.dk).map(|i| s[i * g.dv + j] * k[i]).sum::<f64>()).collect();
            for i in 0..g.dk {
                for j in 0..g.dv {
                    s[i * g.dv + j] += k[i] * beta * u[j];
                }
            }
            let o: Vec<f64> = (0..g.dv).map(|j| (0..g.dk).map(|i| s[i * g.dv + j] * q[i]).sum()).collect();
            let rms = (o.iter().map(|x| x * x).sum::<f64>() / g.dv as f64 + eps as f64).sqrt();
            for j in 0..g.dv {
                out[(r * g.hv + h) * g.dv + j] = (norm[j] as f64 * o[j] / rms * silu(z[(r * g.hv + h) * g.dv + j] as f64)) as f32;
            }
            states.push(s);
        }
    }
    out
}

/// The rows of branch `b` as the single chain [state][branch b].
fn chain_rows(state_len: usize, group: &[i32], b: i32) -> Vec<usize> {
    (0..group.len()).filter(|i| *i < state_len || group[*i] == b).collect()
}

fn take_rows(x: &[f32], cols: usize, rows: &[usize]) -> Vec<f32> {
    rows.iter().flat_map(|r| x[r * cols..(r + 1) * cols].to_vec()).collect()
}

// ----------------------------------------------------- feature level 2 (tests)

#[test]
fn features_are_coherent() {
    let dev = device();
    let (c, f) = (dev.caps().unwrap(), dev.features().unwrap());
    assert!(f.level >= 1);
    if f.level == 1 {
        assert_eq!(f, Features::LEVEL_1, "a backend without glint_get_features is a level 1 backend");
        return;
    }
    if c.flags & CAP_BLOCKS != 0 {
        for kind in [BLOCK_CONV, BLOCK_ATTENTION, BLOCK_FFN] {
            assert!(f.block_kinds & (1 << kind) != 0, "the report lists the level 1 block kinds too");
        }
    }
    if f.ops & OP_GDN_BRANCH != 0 {
        assert!(f.ops & OP_GDN != 0, "branches are an extension of the single chain");
    }
    // the refusal names what is missing
    let none = Features { level: 2, ops: 0, block_kinds: 0, flags: 0 };
    let why = none.missing(&Features { level: 2, ops: OP_GDN, block_kinds: 1 << BLOCK_GDN, flags: FEATURE_PRENORM }).unwrap();
    assert!(why.contains("glint_gdn"), "{why}");
    assert!(none.missing(&Features { level: 2, ops: 0, block_kinds: 1 << BLOCK_GDN, flags: 0 }).unwrap().contains("GLINT_BLOCK_GDN"));
    assert!(f.missing(&f).is_none());
}

#[test]
fn level2_float_stages_match_plain_arithmetic() {
    let dev = device();
    let f = dev.features().unwrap();
    let (t, d) = (9, 48);
    let mut rng = Rng(21);
    let tl = tol(&dev);
    let x = rng.floats(t * d, 2.0);
    let y = rng.floats(t * d, 2.0);
    let (xb, yb, ob) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
    xb.write(&x).unwrap();
    yb.write(&y).unwrap();

    if f.ops & OP_ADD != 0 {
        let want: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
        dev.add(&xb, &yb, &ob).unwrap();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, "add");
        dev.add(&xb, &yb, &yb).unwrap();
        assert_close(&yb.read(0, t).unwrap(), &want, tl, "add written over an input");
        yb.write(&y).unwrap();
        assert!(dev.add(&xb, &dev.buffer(t, d + 1).unwrap(), &ob).is_err(), "shapes must agree");
    }
    if f.ops & OP_GATE != 0 {
        let want: Vec<f32> = x.iter().zip(&y).map(|(a, g)| a / (1.0 + (-g).exp())).collect();
        dev.gate(&xb, &yb, &ob).unwrap();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, "gate");
        let xb2 = dev.buffer(t, d).unwrap();
        xb2.write(&x).unwrap();
        dev.gate(&xb2, &yb, &xb2).unwrap();
        assert_close(&xb2.read(0, t).unwrap(), &want, tl, "gate in place");
    }
    let (w, bias) = (rng.floats(5 * d, 1.0), rng.floats(5, 3.0));
    let (wt, bt) = (dev.tensor_f32(&w, 5, d).unwrap(), dev.tensor_f32(&bias, 1, 5).unwrap());
    let lin = |row: &[f32], o: usize, w: &[f32], b: &[f32]| -> f32 { row.iter().zip(&w[o * d..(o + 1) * d]).map(|(a, b)| a * b).sum::<f32>() + b[o] };
    if f.ops & OP_LINEAR_BIAS != 0 {
        let lo = dev.buffer(t, 5).unwrap();
        dev.linear_bias(&xb, &wt, &bt, &lo).unwrap();
        let want: Vec<f32> = (0..t * 5).map(|i| lin(&x[(i / 5) * d..(i / 5 + 1) * d], i % 5, &w, &bias)).collect();
        assert_close(&lo.read(0, t).unwrap(), &want, tl, "linear with bias");
    }
    if f.ops & OP_POINTER_HEAD != 0 {
        // two questions: rows [decide, 3 options], then [decide, 4 options]
        let (wk, bk) = (rng.floats(5 * d, 1.0), rng.floats(5, 3.0));
        let (wkt, bkt) = (dev.tensor_f32(&wk, 5, d).unwrap(), dev.tensor_f32(&bk, 1, 5).unwrap());
        let scale = 1.0 / (5f32).sqrt();
        let head = Pointer { wq: &wt, bq: &bt, wk: &wkt, bk: &bkt, scale };
        let counts = [4u32, 5];
        let got = dev.pointer_head(&xb, &head, &counts).unwrap();
        let mut want = Vec::new();
        for (r0, n) in [(0usize, 4usize), (4, 5)] {
            let q: Vec<f32> = (0..5).map(|o| lin(&x[r0 * d..(r0 + 1) * d], o, &w, &bias)).collect();
            for j in 1..n {
                let k: Vec<f32> = (0..5).map(|o| lin(&x[(r0 + j) * d..(r0 + j + 1) * d], o, &wk, &bk)).collect();
                want.push(scale * k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>());
            }
        }
        assert_eq!(got.len(), 7);
        assert_close(&got, &want, tl, "pointer head");
        assert!(dev.pointer_head(&xb, &head, &[4, 4]).is_err(), "the counts must cover every row");
    }
    if f.ops & OP_ATTENTION_ROPE != 0 {
        let s = Shape { heads: 4, kv: 2, dim: 32 };
        let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 32, reserved: 0 };
        let cols = (4 + 4) * 32;
        let raw = rng.floats(t * cols, 2.0);
        let (qn, kn) = (rng.floats(32, 1.0), rng.floats(32, 1.0));
        let (qt, kt) = (dev.tensor_f32(&qn, 1, 32).unwrap(), dev.tensor_f32(&kn, 1, 32).unwrap());
        let positions = [0, 1, 2, 3, 4, 3, 4, 5, 3];
        for (theta, rope_dim, pos) in [(10_000_000.0, 8usize, Some(&positions[..])), (10_000.0, 32, None)] {
            let plain: Vec<i32> = (0..t as i32).collect();
            let mut want = raw.clone();
            ref_prepare_rope(&mut want, &s, &qn, &kn, 1e-6, theta, rope_dim, pos.unwrap_or(&plain));
            let qb = dev.buffer(t, cols).unwrap();
            qb.write(&raw).unwrap();
            dev.attention_prepare_rope(&qb, &shape, &qt, &kt, 1e-6, theta, rope_dim as u32, pos).unwrap();
            assert_close(&qb.read(0, t).unwrap(), &want, tl * 5.0, "attention_prepare_rope (norm, partial rotation by position; V untouched)");
            if rope_dim == 8 {
                // elements past rope_dim are normalised and not rotated
                let got = qb.read(5, 1).unwrap();
                assert_close(&got[8..32], &ref_rmsnorm(&raw[5 * cols..5 * cols + 32], &qn, 1e-6, 32)[8..32], tl * 5.0, "past rope_dim");
            }
        }
        // with the rotation over the whole head it is glint_attention_prepare with every pair turning
        let (a, b) = (dev.buffer(t, cols).unwrap(), dev.buffer(t, cols).unwrap());
        a.write(&raw).unwrap();
        b.write(&raw).unwrap();
        dev.attention_prepare(&a, &shape, &qt, &kt, 1e-5, 10_000.0, 16, 0).unwrap();
        dev.attention_prepare_rope(&b, &shape, &qt, &kt, 1e-5, 10_000.0, 32, None).unwrap();
        assert_close(&b.read(0, t).unwrap(), &a.read(0, t).unwrap(), tl * 5.0, "the full-head case of both prepare functions");
    }
}

#[test]
fn branch_mask_is_each_question_alone_after_the_state() {
    let dev = device();
    let f = dev.features().unwrap();
    if f.ops & OP_MASK_BRANCH == 0 || f.ops & OP_ATTENTION_ROPE == 0 {
        return;
    }
    let s = Shape { heads: 4, kv: 2, dim: 32 };
    let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 32, reserved: 0 };
    let (t, cols, eps) = (41usize, (4 + 4) * 32, 1e-6f32);
    let mut rng = Rng(8);
    let raw = rng.floats(t * cols, 2.0);
    let (qn, kn) = (rng.floats(32, 1.0), rng.floats(32, 1.0));
    let (qt, kt) = (dev.tensor_f32(&qn, 1, 32).unwrap(), dev.tensor_f32(&kn, 1, 32).unwrap());
    let tl = tol(&dev) * 5.0;
    // state of 20 rows, then branches of 8, 9 and 4 rows
    let state_len = 20;
    let group: Vec<i32> = (0..t).map(|i| if i < 20 { -1 } else if i < 28 { 1 } else if i < 37 { 2 } else { 3 }).collect();
    let (_, pos) = ref_chain(state_len, &group);
    assert_eq!((pos[19], pos[20], pos[27], pos[28], pos[37], pos[40]), (19, 20, 27, 20, 20, 23), "every branch restarts after the state");

    let mut prepared = raw.clone();
    ref_prepare_rope(&mut prepared, &s, &qn, &kn, eps, 10_000_000.0, 8, &pos);
    let qb = dev.buffer(t, cols).unwrap();
    qb.write(&raw).unwrap();
    dev.attention_prepare_rope(&qb, &shape, &qt, &kt, eps, 10_000_000.0, 8, Some(&pos)).unwrap();
    let sees = |i: usize, j: usize| j <= i && (j < state_len || group[j] == group[i]);
    let want = ref_attention(&prepared, None, &s, &sees);
    let mask = Mask::Branch { state_len, group: &group };
    let whole = dev.buffer(t, s.heads * s.dim).unwrap();
    dev.attention(&qb, None, &shape, &mask, 0, t, &whole).unwrap();
    let got = whole.read(0, t).unwrap();
    assert_close(&got, &want, tl, "attention under the branch mask");
    let parts = dev.buffer(t, s.heads * s.dim).unwrap();
    for (q0, nq) in [(30, 11), (0, 1), (1, 16), (17, 13)] {
        dev.attention(&qb, None, &shape, &mask, q0, nq, &parts).unwrap();
    }
    assert_close(&parts.read(0, t).unwrap(), &want, tl, "branch mask in query ranges");

    // what it means: every branch gives what the single chain [state][branch] gives under plain causal attention
    let ocols = s.heads * s.dim;
    for b in 1..=3 {
        let rows = chain_rows(state_len, &group, b);
        let n = rows.len();
        let cb = dev.buffer(n, cols).unwrap();
        cb.write(&take_rows(&raw, cols, &rows)).unwrap();
        dev.attention_prepare_rope(&cb, &shape, &qt, &kt, eps, 10_000_000.0, 8, None).unwrap();
        let co = dev.buffer(n, ocols).unwrap();
        dev.attention(&cb, None, &shape, &Mask::Window(u32::MAX), 0, n, &co).unwrap();
        assert_close(&co.read(0, n).unwrap(), &take_rows(&got, ocols, &rows), tl, "a branch against its own single chain");
        // a branch mask with no rows after the state is plain causal attention
        let cm = dev.buffer(n, ocols).unwrap();
        dev.attention(&cb, None, &shape, &Mask::Branch { state_len: n, group: &vec![0; n] }, 0, n, &cm).unwrap();
        assert_close(&cm.read(0, n).unwrap(), &co.read(0, n).unwrap(), tl, "a branch mask over a single chain");
    }
}

#[test]
fn gated_delta_net_is_the_recurrence_along_each_chain() {
    gated_delta_net_along_each_chain(2); // two value heads per key head: Qwen3.5-4B
}

#[test]
fn gated_delta_net_with_one_value_head_per_key_head() {
    gated_delta_net_along_each_chain(4); // Qwen3.5-2B and -0.8B
}

fn gated_delta_net_along_each_chain(hk: usize) {
    let dev = device();
    let f = dev.features().unwrap();
    if f.ops & OP_GDN == 0 {
        return;
    }
    // more rows than the reference model's chunk of 64, so a chunked backend crosses a chunk boundary
    let g = Gdn { hk, hv: 4, dk: 16, dv: 24, k: 4 };
    let shape = GdnShape { key_heads: hk as u32, value_heads: 4, key_dim: 16, value_dim: 24 };
    let (c, zc) = (2 * g.hk * g.dk + g.hv * g.dv, g.hv * g.dv);
    let (t, eps) = (150usize, 1e-6f32);
    let mut rng = Rng(77);
    let qkv = rng.floats(t * c, 2.0);
    let z = rng.floats(t * zc, 2.0);
    let ab = rng.floats(t * 2 * g.hv, 3.0);
    let kernel = rng.floats(c * g.k, 0.7);
    let a_log: Vec<f32> = (0..g.hv).map(|h| -3.0 + h as f32).collect(); // decays from slow to fast
    let dt_bias = rng.floats(g.hv, 1.0);
    let norm: Vec<f32> = rng.floats(g.dv, 0.3).iter().map(|v| 1.0 + v).collect();
    let up = |v: &[f32], cols: usize| dev.tensor_f32(v, v.len() / cols, cols).unwrap();
    let (kt, at, dt, nt) = (up(&kernel, g.k), up(&a_log, g.hv), up(&dt_bias, g.hv), up(&norm, g.dv));
    // float32 state against the double-precision reference over 150 rows
    let tl = tol(&dev).max(1e-3);
    let run = |rows: Rows, qkv: &[f32], z: &[f32], ab: &[f32]| -> Vec<f32> {
        let n = qkv.len() / c;
        let (qb, zb, abb, ob) = (dev.buffer(n, c).unwrap(), dev.buffer(n, zc).unwrap(), dev.buffer(n, 2 * g.hv).unwrap(), dev.buffer(n, zc).unwrap());
        qb.write(qkv).unwrap();
        zb.write(z).unwrap();
        abb.write(ab).unwrap();
        dev.gdn(&qb, &zb, &abb, &shape, &kt, &at, &dt, &nt, eps, rows, &ob).unwrap();
        ob.read(0, n).unwrap()
    };

    // one chain
    let chain: Vec<Option<usize>> = (0..t).map(|i| i.checked_sub(1)).collect();
    let want = ref_gdn(&g, &qkv, &z, &ab, &kernel, &a_log, &dt_bias, &norm, eps, &chain);
    assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|v| v.abs() > 0.05));
    let got = run(Rows::Chain, &qkv, &z, &ab);
    assert_close(&got, &want, tl, "gated delta net over one chain");
    // causal: a prefix of the rows gives the same rows
    let head = run(Rows::Chain, &qkv[..70 * c], &z[..70 * zc], &ab[..70 * 2 * g.hv]);
    assert_close(&head, &want[..70 * zc], tl, "the first 70 rows alone");

    if f.ops & OP_GDN_BRANCH == 0 {
        return;
    }
    // a state of 70 rows, then branches of 30, 2 and 48 rows (the second shorter than the convolution)
    let state_len = 70;
    let group: Vec<i32> = (0..t).map(|i| if i < 70 { -1 } else if i < 100 { 1 } else if i < 102 { 2 } else { 3 }).collect();
    let (pred, _) = ref_chain(state_len, &group);
    assert_eq!((pred[0], pred[70], pred[100], pred[102], pred[103]), (None, Some(69), Some(69), Some(69), Some(102)));
    let want = ref_gdn(&g, &qkv, &z, &ab, &kernel, &a_log, &dt_bias, &norm, eps, &pred);
    let got = run(Rows::Branched { state_len, group: &group }, &qkv, &z, &ab);
    assert_close(&got, &want, tl, "gated delta net over a branched sequence");
    // what a branch means: the single chain [state][branch], run alone
    for b in 1..=3 {
        let rows = chain_rows(state_len, &group, b);
        let alone = run(Rows::Chain, &take_rows(&qkv, c, &rows), &take_rows(&z, zc, &rows), &take_rows(&ab, 2 * g.hv, &rows));
        assert_close(&alone, &take_rows(&got, zc, &rows), tl, "a branch against its own single chain");
    }
    // branches straight from an empty state
    let none: Vec<i32> = (0..t).map(|i| if i < 60 { 1 } else { 2 }).collect();
    let (pred0, _) = ref_chain(0, &none);
    let want0 = ref_gdn(&g, &qkv, &z, &ab, &kernel, &a_log, &dt_bias, &norm, eps, &pred0);
    assert_close(&run(Rows::Branched { state_len: 0, group: &none }, &qkv, &z, &ab), &want0, tl, "branches with no state before them");
}

#[test]
fn level2_blocks_and_pointer_graph_equal_the_stages_they_stand_for() {
    for pair in pairs(&device()) {
        println!("{pair:?}");
        level2_blocks_and_pointer_graph_equal_the_stages_they_stand_for_with(pair);
    }
}

fn level2_blocks_and_pointer_graph_equal_the_stages_they_stand_for_with(pair: Pair) {
    let dev = device();
    let (caps, f) = (dev.caps().unwrap(), dev.features().unwrap());
    let stage_ops = OP_ADD | OP_ATTENTION_ROPE | OP_GATE | OP_GDN | OP_POINTER_HEAD;
    let kinds = (1 << BLOCK_GDN) | (1 << BLOCK_GATED_ATTENTION) | (1 << BLOCK_FFN);
    if caps.flags & CAP_STAGES == 0 || caps.flags & CAP_BLOCKS == 0 || f.ops & stage_ops != stage_ops || f.block_kinds & kinds != kinds || f.flags & FEATURE_PRENORM == 0 {
        return;
    }
    let (d, inter, t, eps) = (256usize, 384usize, 90usize, 1e-6f32);
    let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 64, reserved: 0 };
    let gshape = GdnShape { key_heads: 2, value_heads: 4, key_dim: 32, value_dim: 64 };
    let (qkv_cols, gate_cols, gdn_c, gdn_v) = ((4 + 2 * 2) * 64, 4 * 64, 2 * 2 * 32 + 4 * 64, 4 * 64);
    let mut rng = Rng(52);
    let mut weight = |o: usize, i: usize| {
        let scale: Vec<f32> = (0..o).map(|r| 4e-4 + (r % 7) as f32 * 1e-5).collect();
        pair.weight(&dev, &mut rng, o, i, &scale)
    };
    let (w_gqkv, w_z, w_gout) = (weight(gdn_c, d), weight(gdn_v, d), weight(d, gdn_v));
    let (w_qkv, w_gate, w_o, w_ab, w_2) = (weight(qkv_cols, d), weight(gate_cols, d), weight(d, gate_cols), weight(2 * inter, d), weight(d, inter));
    let mut rng = Rng(53);
    let mut quant = |n: usize| pair.quant(&dev, &mut rng, n);
    let (q_gin, q_gout, q_ain, q_aout, q_fin, q_mid) = (quant(d), quant(gdn_v), quant(d), quant(gate_cols), quant(d), quant(inter));
    let mut rng = Rng(54);
    let mut norm = |n: usize| dev.tensor_f32(&rng.floats(n, 1.0).iter().map(|v| 1.0 + 0.2 * v).collect::<Vec<_>>(), 1, n).unwrap();
    let norms: Vec<Tensor> = (0..4).map(|_| norm(d)).collect();
    let (qn, kn, gn) = (norm(64), norm(64), norm(64));
    let mut rng = Rng(55);
    let kernel = dev.tensor_f32(&rng.floats(gdn_c * 4, 0.5), gdn_c, 4).unwrap();
    let ab_proj = dev.tensor_f32(&rng.floats(8 * d, 0.1), 8, d).unwrap();
    let a_log = dev.tensor_f32(&[-2.0, -1.0, 0.0, 1.0], 1, 4).unwrap();
    let dt_bias = dev.tensor_f32(&rng.floats(4, 1.0), 1, 4).unwrap();
    let table = dev.tensor_f32(&rng.floats(50 * d, 1.0), 50, d).unwrap();
    let (pw, pb) = (rng.floats(2 * 16 * d, 0.2), rng.floats(2 * 16, 0.5));
    let (wq, wk) = (dev.tensor_f32(&pw[..16 * d], 16, d).unwrap(), dev.tensor_f32(&pw[16 * d..], 16, d).unwrap());
    let (bq, bk) = (dev.tensor_f32(&pb[..16], 1, 16).unwrap(), dev.tensor_f32(&pb[16..], 1, 16).unwrap());
    let head = Pointer { wq: &wq, bq: &bq, wk: &wk, bk: &bk, scale: 0.25 };
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7) % 50).collect();
    // a state of 70 rows and two questions of 12 and 8 rows; each reads its last row against two option rows
    let state_len = 70;
    let group: Vec<i32> = (0..t).map(|i| if i < 70 { -1 } else if i < 82 { 1 } else { 2 }).collect();
    let (rows, counts) = ([81, 75, 79, 89, 84, 86, 88], [3u32, 4]);
    let branched = f.ops & (OP_MASK_BRANCH | OP_GDN_BRANCH) == (OP_MASK_BRANCH | OP_GDN_BRANCH) && f.flags & FEATURE_BRANCH != 0;

    let blocks = |branch: bool| {
        vec![
            dev.block(&BlockDesc::Gdn {
                norm_in: &norms[0],
                q_in: &q_gin,
                w_qkv: &w_gqkv,
                w_z: &w_z,
                ab: &ab_proj,
                kernel: &kernel,
                a_log: &a_log,
                dt_bias: &dt_bias,
                norm: &gn,
                q_out: &q_gout,
                w_out: &w_gout,
                eps,
                shape: gshape,
            })
            .unwrap(),
            dev.block(&BlockDesc::GatedAttention {
                norm_in: &norms[1],
                q_in: &q_ain,
                w_qkv: &w_qkv,
                w_gate: Some(&w_gate),
                q_norm: &qn,
                k_norm: &kn,
                q_out: &q_aout,
                w_o: &w_o,
                eps,
                shape,
                rope_theta: 10_000_000.0,
                rope_dim: 16,
                branch,
                full: false,
            })
            .unwrap(),
            dev.block(&BlockDesc::Ffn { norm_in: &norms[2], q_in: &q_fin, w_ab: &w_ab, q_mid: &q_mid, w_out: &w_2, norm_out: None, eps }).unwrap(),
        ]
    };
    let fused_tol = if caps.flags & CAP_REFERENCE != 0 { tol(&dev) } else { 0.1 };

    // a layer norm in front of the head (GLINT_FEATURE_GRAPH_POINTER_LAYERNORM): any weight and bias do
    let head_norm = HeadNorm { weight: &norms[1], bias: &norms[0], eps: 1e-5 };
    if f.flags & FEATURE_GRAPH_POINTER_LAYERNORM != 0 {
        assert!(f.flags & FEATURE_GRAPH_POINTER != 0 && f.ops & OP_LAYERNORM != 0, "a graph's head norm is glint_layernorm in front of glint_pointer_head");
    }

    // the stages in the order the header documents, over `ids` as a chain or a branched sequence
    let stages = |ids: &[i32], seq: Rows, rows: &[i32], counts: &[u32]| -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
        let t = ids.len();
        let h = dev.buffer(t, d).unwrap();
        dev.embed(&table, ids, &h).unwrap();
        let (n, y2) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
        let quantize = |x: &Buffer, q: &Quant| {
            let c = dev.codes(t, q.cols, q.bits).unwrap();
            dev.quantize(x, q, &c).unwrap();
            c
        };
        // gated delta net block
        dev.rmsnorm(&h, &norms[0], eps, None, &n).unwrap();
        let c = quantize(&n, &q_gin);
        let (qkv, z, abb, g) = (dev.buffer(t, gdn_c).unwrap(), dev.buffer(t, gdn_v).unwrap(), dev.buffer(t, 8).unwrap(), dev.buffer(t, gdn_v).unwrap());
        dev.gemm(&c, &w_gqkv, &qkv).unwrap();
        dev.gemm(&c, &w_z, &z).unwrap();
        dev.linear(&n, &ab_proj, &abb).unwrap();
        dev.gdn(&qkv, &z, &abb, &gshape, &kernel, &a_log, &dt_bias, &gn, eps, seq, &g).unwrap();
        dev.gemm(&quantize(&g, &q_gout), &w_gout, &y2).unwrap();
        dev.add(&h, &y2, &h).unwrap();
        // gated attention block
        dev.rmsnorm(&h, &norms[1], eps, None, &n).unwrap();
        let c = quantize(&n, &q_ain);
        let (qkv, gate, a) = (dev.buffer(t, qkv_cols).unwrap(), dev.buffer(t, gate_cols).unwrap(), dev.buffer(t, gate_cols).unwrap());
        dev.gemm(&c, &w_qkv, &qkv).unwrap();
        dev.gemm(&c, &w_gate, &gate).unwrap();
        match seq {
            Rows::Chain => {
                dev.attention_prepare_rope(&qkv, &shape, &qn, &kn, eps, 10_000_000.0, 16, None).unwrap();
                dev.attention(&qkv, None, &shape, &Mask::Window(u32::MAX), 0, t, &a).unwrap();
            }
            Rows::Branched { state_len, group } => {
                let (_, pos) = ref_chain(state_len, group);
                dev.attention_prepare_rope(&qkv, &shape, &qn, &kn, eps, 10_000_000.0, 16, Some(&pos)).unwrap();
                dev.attention(&qkv, None, &shape, &Mask::Branch { state_len, group }, 0, t, &a).unwrap();
            }
        }
        dev.gate(&a, &gate, &a).unwrap();
        dev.gemm(&quantize(&a, &q_aout), &w_o, &y2).unwrap();
        dev.add(&h, &y2, &h).unwrap();
        // pre-norm feed-forward block
        dev.rmsnorm(&h, &norms[2], eps, None, &n).unwrap();
        let (abuf, mid) = (dev.buffer(t, 2 * inter).unwrap(), dev.buffer(t, inter).unwrap());
        dev.gemm(&quantize(&n, &q_fin), &w_ab, &abuf).unwrap();
        dev.swiglu(&abuf, &mid).unwrap();
        dev.gemm(&quantize(&mid, &q_mid), &w_2, &y2).unwrap();
        dev.add(&h, &y2, &h).unwrap();
        let picked = dev.buffer(rows.len(), d).unwrap();
        dev.gather(&h, rows, &picked).unwrap();
        dev.rmsnorm(&picked, &norms[3], eps, None, &picked).unwrap();
        let logits = dev.pointer_head(&picked, &head, counts).unwrap();
        // the same head behind a layer norm
        let normed = (f.ops & OP_LAYERNORM != 0).then(|| {
            dev.layernorm(&picked, head_norm.weight, head_norm.bias, head_norm.eps, &picked).unwrap();
            dev.pointer_head(&picked, &head, counts).unwrap()
        });
        (h.read(0, t).unwrap(), logits, normed)
    };
    let run = |ids: &[i32], seq: Rows, rows: &[i32], counts: &[u32]| {
        let (want_h, want_logits, want_normed) = stages(ids, seq, rows, counts);
        assert!(want_h.iter().all(|v| v.is_finite()) && want_logits.iter().any(|v| *v != 0.0));
        let bl = blocks(matches!(seq, Rows::Branched { .. }));
        let hb = dev.buffer(ids.len(), d).unwrap();
        dev.embed(&table, ids, &hb).unwrap();
        for b in &bl {
            dev.block_run_rows(b, seq, &hb).unwrap();
        }
        assert_close(&hb.read(0, ids.len()).unwrap(), &want_h, fused_tol, "hidden state after the level 2 blocks");
        if caps.flags & CAP_WHOLE_FORWARD != 0 && f.flags & FEATURE_GRAPH_POINTER != 0 {
            let graph = dev.graph_pointer(&bl, &table, &norms[3], eps, None, &head).unwrap();
            let got = dev.graph_run_pointer(&graph, ids, seq, rows, counts).unwrap();
            assert_close(&got, &want_logits, fused_tol, "logits from the whole forward with a pointer head");
            if f.flags & FEATURE_GRAPH_POINTER_LAYERNORM != 0 {
                let want = want_normed.unwrap();
                assert!(want.iter().zip(&want_logits).any(|(a, b)| (a - b).abs() > 1e-3), "the layer norm changes the answer");
                let graph = dev.graph_pointer(&bl, &table, &norms[3], eps, Some(head_norm), &head).unwrap();
                let got = dev.graph_run_pointer(&graph, ids, seq, rows, counts).unwrap();
                assert_close(&got, &want, fused_tol, "logits from the whole forward with a layer norm in front of the pointer head");
                let short = HeadNorm { weight: &gn, ..head_norm };
                assert!(dev.graph_pointer(&bl, &table, &norms[3], eps, Some(short), &head).is_err(), "a head norm of another width is refused");
            }
        }
        want_logits
    };

    // one chain per question: [state][branch]
    let mut by_chain = Vec::new();
    for (b, (r, c)) in [(1, (&rows[..3], &counts[..1])), (2, (&rows[3..], &counts[1..]))] {
        let keep = chain_rows(state_len, &group, b);
        let chain_ids: Vec<i32> = keep.iter().map(|i| ids[*i]).collect();
        let local: Vec<i32> = r.iter().map(|x| keep.iter().position(|k| *k == *x as usize).unwrap() as i32).collect();
        by_chain.extend(run(&chain_ids, Rows::Chain, &local, c));
    }
    assert_eq!(by_chain.len(), 5);
    if branched {
        // the same answers from one pass over the branched sequence, within the noise of a quantization boundary
        let together = run(&ids, Rows::Branched { state_len, group: &group }, &rows, &counts);
        assert_close(&together, &by_chain, 0.1, "one branched pass against one chain per question");
    }

    // A full-attention block (mask_kind GLINT_MASK_SET) over one complete chain equals its
    // stages, needs no branching, and refuses every other run context.
    if f.flags & FEATURE_FULL_ATTENTION != 0 {
        let block_with = |w_o: &Weight, full: bool| {
            dev.block(&BlockDesc::GatedAttention {
                norm_in: &norms[1], q_in: &q_ain, w_qkv: &w_qkv, w_gate: Some(&w_gate), q_norm: &qn, k_norm: &kn, q_out: &q_aout, w_o,
                eps, shape, rope_theta: 10_000_000.0, rope_dim: 16, branch: false, full,
            })
            .unwrap()
        };
        let ones = vec![1i32; t];
        let start = |ids: &[i32]| {
            let h = dev.buffer(t, d).unwrap();
            dev.embed(&table, ids, &h).unwrap();
            h
        };
        // the block's stages over one chain, under a given mask
        let stages_under = |mask: &Mask, w_o: &Weight| {
            let h = start(&ids);
            let (n, y2) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
            dev.rmsnorm(&h, &norms[1], eps, None, &n).unwrap();
            let c = dev.codes(t, q_ain.cols, q_ain.bits).unwrap();
            dev.quantize(&n, &q_ain, &c).unwrap();
            let (qkv, gate, a) = (dev.buffer(t, qkv_cols).unwrap(), dev.buffer(t, gate_cols).unwrap(), dev.buffer(t, gate_cols).unwrap());
            dev.gemm(&c, &w_qkv, &qkv).unwrap();
            dev.gemm(&c, &w_gate, &gate).unwrap();
            dev.attention_prepare_rope(&qkv, &shape, &qn, &kn, eps, 10_000_000.0, 16, None).unwrap();
            dev.attention(&qkv, None, &shape, mask, 0, t, &a).unwrap();
            dev.gate(&a, &gate, &a).unwrap();
            let c = dev.codes(t, q_aout.cols, q_aout.bits).unwrap();
            dev.quantize(&a, &q_aout, &c).unwrap();
            dev.gemm(&c, w_o, &y2).unwrap();
            dev.add(&h, &y2, &h).unwrap();
            h.read(0, t).unwrap()
        };
        let apart = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        // An output projection large enough that the mask shows in the residual stream at the backend's
        // precision: with 4-bit codes and float16 buffers the usual one moves it by less than a rounding step.
        let both = |w_o: &Weight| (stages_under(&Mask::Set { state_len: 0, group: &ones }, w_o), stages_under(&Mask::Window(u32::MAX), w_o));
        let (a, b) = both(&w_o);
        let boost = (0.5 / apart(&a, &b).max(1e-6)).clamp(1.0, 1e4);
        let w_big = {
            let scale: Vec<f32> = (0..d).map(|r| boost * (4e-4 + (r % 7) as f32 * 1e-5)).collect();
            pair.weight(&dev, &mut Rng(56), d, gate_cols, &scale)
        };
        let (want, want_causal) = both(&w_big);
        let gap = apart(&want, &want_causal);
        assert!(gap > 0.05, "full and causal attention must differ: the largest difference is {gap}");
        let (full, causal) = (block_with(&w_big, true), block_with(&w_big, false));
        let hb = start(&ids);
        dev.block_run_rows(&full, Rows::Branched { state_len: t, group: &ones }, &hb).unwrap();
        let hb = hb.read(0, t).unwrap();
        assert_close(&hb, &want, fused_tol, "a full-attention block against its stages");
        assert!(apart(&hb, &want) < gap / 4.0, "the full-attention block is {} from full attention and {} from causal", apart(&hb, &want), apart(&hb, &want_causal));
        // the causal block over the same rows stays causal
        let hc = start(&ids);
        dev.block_run_rows(&causal, Rows::Chain, &hc).unwrap();
        let hc = hc.read(0, t).unwrap();
        assert!(apart(&hc, &want_causal) < gap / 4.0, "the causal block is {} from causal attention and {} from full", apart(&hc, &want_causal), apart(&hc, &want));
        // contexts the block does not stand for are refused, not read as full attention
        let hb = start(&ids);
        assert!(dev.block_run_rows(&full, Rows::Chain, &hb).is_err(), "no group ids");
        assert!(dev.block_run_rows(&full, Rows::Branched { state_len, group: &group }, &hb).is_err(), "a state with branches");
        let mut two = ones.clone();
        two[t - 1] = 2;
        assert!(dev.block_run_rows(&full, Rows::Branched { state_len: t, group: &two }, &hb).is_err(), "two groups");
    }

    // The whole forward with hidden states read between the blocks: the same rows as the blocks leave, and the
    // same logits as without.
    if caps.flags & CAP_WHOLE_FORWARD != 0 && f.flags & FEATURE_GRAPH_TAPS != 0 {
        let bl = blocks(false);
        let hb = dev.buffer(t, d).unwrap();
        dev.embed(&table, &ids, &hb).unwrap();
        let mut after = vec![hb.read(0, t).unwrap()];
        for b in &bl {
            dev.block_run_rows(b, Rows::Chain, &hb).unwrap();
            after.push(hb.read(0, t).unwrap());
        }
        let graph = dev.graph(&bl, &table, &norms[3], eps).unwrap();
        let (slots, tokens, tapped) = ([t as i32 - 1, 7], [3i32, 0, 11], [t as i32 - 1, 0, 40]);
        let (logits, taps) = dev.graph_run_taps(&graph, &ids, &slots, &tokens, &[0, 2, 3], &tapped).unwrap();
        let want: Vec<f32> = [0, 2, 3].iter().flat_map(|k| tapped.iter().flat_map(|r| after[*k][*r as usize * d..][..d].to_vec()).collect::<Vec<_>>()).collect();
        assert_close(&taps, &want, fused_tol, "hidden states read between the blocks");
        let picked = dev.buffer(2, d).unwrap();
        dev.gather(&hb, &slots, &picked).unwrap();
        dev.rmsnorm(&picked, &norms[3], eps, None, &picked).unwrap();
        assert_close(&logits, &dev.head(&picked, &table, &tokens).unwrap(), fused_tol, "logits beside the taps");
        let (plain, none) = dev.graph_run_taps(&graph, &ids, &slots, &tokens, &[], &[]).unwrap();
        assert!(none.is_empty());
        assert_close(&plain, &logits, fused_tol, "logits without taps");
        assert!(dev.graph_run_taps(&graph, &ids, &slots, &tokens, &[4], &tapped).is_err(), "a tap past the last block");
        assert!(dev.graph_run_taps(&graph, &ids, &slots, &tokens, &[2, 1], &tapped).is_err(), "taps out of order");
        assert!(dev.graph_run_taps(&graph, &ids, &slots, &tokens, &[1], &[t as i32]).is_err(), "a tapped row past the last");
    }
}

// ---------------------------------- pre-norm convolution trunks (optional pieces)

#[test]
fn branched_convolution_continues_from_the_state() {
    let dev = device();
    let f = dev.features().unwrap();
    if f.ops & OP_CONV_BRANCH == 0 {
        println!("skipped: the backend does not list GLINT_OP_CONV_BRANCH");
        return;
    }
    let (t, c) = (120usize, 48usize);
    let mut rng = Rng(303);
    let bcx = rng.floats(t * 3 * c, 1.5);
    for k in [3usize, 7, 1] {
        let kernel = rng.floats(c * k, 0.8);
        let kt = dev.tensor_f32(&kernel, c, k).unwrap();
        let run = |bcx: &[f32], rows: Rows| -> Vec<f32> {
            let n = bcx.len() / (3 * c);
            let (ib, ob) = (dev.buffer(n, 3 * c).unwrap(), dev.buffer(n, c).unwrap());
            ib.write(bcx).unwrap();
            dev.conv_gate_branch(&ib, &kt, rows, &ob).unwrap();
            ob.read(0, n).unwrap()
        };
        let want = |pred: &[Option<usize>]| -> Vec<f32> {
            let mut out = vec![0f32; t * c];
            for i in 0..t {
                for ch in 0..c {
                    let (mut s, mut p) = (0f64, Some(i));
                    for n in 0..k {
                        let Some(r) = p else { break };
                        s += kernel[ch * k + k - 1 - n] as f64 * (bcx[r * 3 * c + ch] * bcx[r * 3 * c + 2 * c + ch]) as f64;
                        p = pred[r];
                    }
                    out[i * c + ch] = (s * bcx[i * 3 * c + c + ch] as f64) as f32;
                }
            }
            out
        };
        // a chain is glint_conv_gate
        let chain: Vec<Option<usize>> = (0..t).map(|i| i.checked_sub(1)).collect();
        let got = run(&bcx, Rows::Chain);
        assert_close(&got, &want(&chain), tol(&dev), "branched convolution over a single chain");
        let (ib, ob) = (dev.buffer(t, 3 * c).unwrap(), dev.buffer(t, c).unwrap());
        ib.write(&bcx).unwrap();
        dev.conv_gate(&ib, &kt, &ob).unwrap();
        assert_close(&got, &ob.read(0, t).unwrap(), tol(&dev), "a chain against glint_conv_gate");
        assert!(dev.conv_gate_branch(&ib, &kt, Rows::Chain, &dev.buffer(t, c + 1).unwrap()).is_err(), "shapes must agree");
        // states longer than, shorter than and without the convolution's reach; branches of one row up
        for (state_len, ends) in [(70usize, vec![100usize, 101, 103, 120]), (2, vec![3, 60, 120]), (1, vec![2, 3, 120]), (0, vec![5, 120])] {
            let group: Vec<i32> = (0..t).map(|i| if i < state_len { -1 } else { 1 + ends.iter().position(|e| i < *e).unwrap() as i32 }).collect();
            let (pred, _) = ref_chain(state_len, &group);
            let got = run(&bcx, Rows::Branched { state_len, group: &group });
            assert_close(&got, &want(&pred), tol(&dev), &format!("branched convolution, K {k}, state {state_len}"));
            for b in 1..=ends.len() as i32 {
                let rows = chain_rows(state_len, &group, b);
                let alone = run(&take_rows(&bcx, 3 * c, &rows), Rows::Chain);
                assert_close(&alone, &take_rows(&got, c, &rows), tol(&dev), "a branch against its own single chain");
            }
        }
    }
}

#[test]
fn prenorm_convolution_and_ungated_attention_blocks_equal_their_stages() {
    for pair in pairs(&device()) {
        println!("{pair:?}");
        prenorm_convolution_and_ungated_attention_blocks_equal_their_stages_with(pair);
    }
}

fn prenorm_convolution_and_ungated_attention_blocks_equal_their_stages_with(pair: Pair) {
    let dev = device();
    let (caps, f) = (dev.caps().unwrap(), dev.features().unwrap());
    let kinds = (1 << BLOCK_CONV) | (1 << BLOCK_GATED_ATTENTION) | (1 << BLOCK_FFN);
    let ops = OP_ADD | OP_ATTENTION_ROPE;
    if caps.flags & CAP_STAGES == 0 || caps.flags & CAP_BLOCKS == 0 || f.ops & ops != ops || f.block_kinds & kinds != kinds
        || f.flags & (FEATURE_PRENORM | FEATURE_UNGATED) != FEATURE_PRENORM | FEATURE_UNGATED
    {
        println!("skipped: the backend does not list pre-norm and ungated blocks");
        return;
    }
    let (d, inter, t, eps) = (256usize, 384usize, 90usize, 1e-5f32);
    let (heads, kv, dim) = (8usize, 2usize, 32usize);
    let shape = AttnShape { heads: heads as u32, kv_heads: kv as u32, head_dim: dim as u32, reserved: 0 };
    let qkv_cols = (heads + 2 * kv) * dim;
    let mut rng = Rng(61);
    let mut weight = |o: usize, i: usize| {
        let scale: Vec<f32> = (0..o).map(|r| 4e-4 + (r % 7) as f32 * 1e-5).collect();
        pair.weight(&dev, &mut rng, o, i, &scale)
    };
    let (w_in, w_out, w_qkv, w_o, w_ab, w_2) = (weight(3 * d, d), weight(d, d), weight(qkv_cols, d), weight(d, heads * dim), weight(2 * inter, d), weight(d, inter));
    let mut rng = Rng(62);
    let mut quant = |n: usize| pair.quant(&dev, &mut rng, n);
    let (q_cin, q_cout, q_ain, q_aout, q_fin, q_mid) = (quant(d), quant(d), quant(d), quant(heads * dim), quant(d), quant(inter));
    let mut rng = Rng(63);
    let mut norm = |n: usize| dev.tensor_f32(&rng.floats(n, 1.0).iter().map(|v| 1.0 + 0.2 * v).collect::<Vec<_>>(), 1, n).unwrap();
    let norms: Vec<Tensor> = (0..4).map(|_| norm(d)).collect();
    let (qn, kn) = (norm(dim), norm(dim));
    let mut rng = Rng(64);
    let kernel = dev.tensor_f32(&rng.floats(d * 3, 0.7), d, 3).unwrap();
    let table = dev.tensor_f32(&rng.floats(50 * d, 1.0), 50, d).unwrap();
    let ids: Vec<i32> = (0..t as i32).map(|i| (i * 7) % 50).collect();
    let tokens = [3, 49, 0, 11];
    // a state of 70 rows, then questions of 12, 1 and 7
    let state_len = 70;
    let group: Vec<i32> = (0..t).map(|i| if i < 70 { -1 } else if i < 82 { 1 } else if i < 83 { 2 } else { 3 }).collect();
    let slots = [81, 82, 89];
    let fused_tol = if caps.flags & CAP_REFERENCE != 0 { tol(&dev) } else { 0.1 };

    let blocks = |branch: bool| {
        vec![
            dev.block(&BlockDesc::Conv { norm_in: &norms[0], q_in: &q_cin, w_in: &w_in, kernel: &kernel, q_out: &q_cout, w_out: &w_out, norm_out: None, eps, branch }).unwrap(),
            dev.block(&BlockDesc::GatedAttention {
                norm_in: &norms[1],
                q_in: &q_ain,
                w_qkv: &w_qkv,
                w_gate: None,
                q_norm: &qn,
                k_norm: &kn,
                q_out: &q_aout,
                w_o: &w_o,
                eps,
                shape,
                rope_theta: 1_000_000.0,
                rope_dim: dim as u32,
                branch,
                full: false,
            })
            .unwrap(),
            dev.block(&BlockDesc::Ffn { norm_in: &norms[2], q_in: &q_fin, w_ab: &w_ab, q_mid: &q_mid, w_out: &w_2, norm_out: None, eps }).unwrap(),
        ]
    };
    let stages = |ids: &[i32], seq: Rows, slots: &[i32]| -> (Vec<f32>, Vec<f32>) {
        let t = ids.len();
        let (h, n, y) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
        dev.embed(&table, ids, &h).unwrap();
        let quantize = |x: &Buffer, q: &Quant| {
            let c = dev.codes(t, q.cols, q.bits).unwrap();
            dev.quantize(x, q, &c).unwrap();
            c
        };
        dev.rmsnorm(&h, &norms[0], eps, None, &n).unwrap();
        let (bcx, g) = (dev.buffer(t, 3 * d).unwrap(), dev.buffer(t, d).unwrap());
        dev.gemm(&quantize(&n, &q_cin), &w_in, &bcx).unwrap();
        match seq {
            Rows::Chain => dev.conv_gate(&bcx, &kernel, &g).unwrap(),
            _ => dev.conv_gate_branch(&bcx, &kernel, seq, &g).unwrap(),
        }
        dev.gemm(&quantize(&g, &q_cout), &w_out, &y).unwrap();
        dev.add(&h, &y, &h).unwrap();
        dev.rmsnorm(&h, &norms[1], eps, None, &n).unwrap();
        let (qkv, a) = (dev.buffer(t, qkv_cols).unwrap(), dev.buffer(t, heads * dim).unwrap());
        dev.gemm(&quantize(&n, &q_ain), &w_qkv, &qkv).unwrap();
        match seq {
            Rows::Chain => {
                dev.attention_prepare_rope(&qkv, &shape, &qn, &kn, eps, 1_000_000.0, dim as u32, None).unwrap();
                dev.attention(&qkv, None, &shape, &Mask::Window(u32::MAX), 0, t, &a).unwrap();
            }
            Rows::Branched { state_len, group } => {
                let (_, pos) = ref_chain(state_len, group);
                dev.attention_prepare_rope(&qkv, &shape, &qn, &kn, eps, 1_000_000.0, dim as u32, Some(&pos)).unwrap();
                dev.attention(&qkv, None, &shape, &Mask::Branch { state_len, group }, 0, t, &a).unwrap();
            }
        }
        dev.gemm(&quantize(&a, &q_aout), &w_o, &y).unwrap();
        dev.add(&h, &y, &h).unwrap();
        dev.rmsnorm(&h, &norms[2], eps, None, &n).unwrap();
        let (abuf, mid) = (dev.buffer(t, 2 * inter).unwrap(), dev.buffer(t, inter).unwrap());
        dev.gemm(&quantize(&n, &q_fin), &w_ab, &abuf).unwrap();
        dev.swiglu(&abuf, &mid).unwrap();
        dev.gemm(&quantize(&mid, &q_mid), &w_2, &y).unwrap();
        dev.add(&h, &y, &h).unwrap();
        let picked = dev.buffer(slots.len(), d).unwrap();
        dev.gather(&h, slots, &picked).unwrap();
        dev.rmsnorm(&picked, &norms[3], eps, None, &picked).unwrap();
        (h.read(0, t).unwrap(), dev.head(&picked, &table, &tokens).unwrap())
    };
    let run = |ids: &[i32], seq: Rows, slots: &[i32]| {
        let (want_h, want_logits) = stages(ids, seq, slots);
        assert!(want_h.iter().all(|v| v.is_finite()) && want_logits.iter().any(|v| *v != 0.0));
        let bl = blocks(matches!(seq, Rows::Branched { .. }));
        let hb = dev.buffer(ids.len(), d).unwrap();
        dev.embed(&table, ids, &hb).unwrap();
        for b in &bl {
            dev.block_run_rows(b, seq, &hb).unwrap();
        }
        assert_close(&hb.read(0, ids.len()).unwrap(), &want_h, fused_tol, "hidden state after the blocks");
        if caps.flags & CAP_WHOLE_FORWARD != 0 {
            let graph = dev.graph(&bl, &table, &norms[3], eps).unwrap();
            let (state_len, group) = match seq {
                Rows::Chain => (ids.len(), vec![-1; ids.len()]),
                Rows::Branched { state_len, group } => (state_len, group.to_vec()),
            };
            let got = dev.graph_run(&graph, ids, state_len, &group, slots, &tokens).unwrap();
            assert_close(&got, &want_logits, fused_tol, "logits from the whole forward");
        }
        want_logits
    };
    let mut by_chain = Vec::new();
    for b in 1..=3 {
        let keep = chain_rows(state_len, &group, b);
        let chain_ids: Vec<i32> = keep.iter().map(|i| ids[*i]).collect();
        by_chain.extend(run(&chain_ids, Rows::Chain, &[keep.len() as i32 - 1]));
    }
    if f.ops & (OP_CONV_BRANCH | OP_MASK_BRANCH) == OP_CONV_BRANCH | OP_MASK_BRANCH && f.block_kinds & (1 << BLOCK_CONV_BRANCH) != 0 && f.flags & FEATURE_BRANCH != 0 {
        let together = run(&ids, Rows::Branched { state_len, group: &group }, &slots);
        assert_close(&together, &by_chain, 0.1, "one branched pass against one chain per question");
    }
    // the plain convolution block never follows the branches, whatever the run context says (the d1 family relies on it)
    let plain = &blocks(false)[0];
    let (a, b) = (dev.buffer(t, d).unwrap(), dev.buffer(t, d).unwrap());
    dev.embed(&table, &ids, &a).unwrap();
    dev.embed(&table, &ids, &b).unwrap();
    dev.block_run_rows(plain, Rows::Branched { state_len, group: &group }, &a).unwrap();
    dev.block_run_rows(plain, Rows::Chain, &b).unwrap();
    assert_close(&a.read(0, t).unwrap(), &b.read(0, t).unwrap(), fused_tol, "GLINT_BLOCK_CONV runs straight down the rows");
}

// ------------------------------------------------- feature level 3 (vision)

/// Row of the patch at (y, x) of a grid in merge-block order (`glint_backend.h`, "Frames").
fn grid_row(g: &Grid, y: usize, x: usize) -> usize {
    let (w, m) = (g.width as usize, g.merge as usize);
    ((y / m) * (w / m) + x / m) * m * m + (y % m) * m + x % m
}

#[test]
fn level3_reports_are_coherent() {
    let dev = device();
    let f = dev.features().unwrap();
    const VISION: u64 = OP_SCATTER | OP_LAYERNORM | OP_GELU | OP_MERGE_ROWS | OP_CONV2D_GATE | OP_ATTENTION_AXIAL;
    if f.ops & VISION != 0 {
        assert!(f.level >= 3, "a backend listing a level 3 operation reports feature level 3");
    }
    if f.flags & FEATURE_GRAPH_FEATURES != 0 {
        assert!(f.ops & OP_SCATTER != 0, "the whole forward with features is embed, scatter, blocks");
    }
    // the refusal names what is missing, and a level 2 backend misses all of it
    let two = Features { level: 2, ops: (1 << 8) - 1, block_kinds: !0, flags: FEATURE_PRENORM | FEATURE_BRANCH | FEATURE_GRAPH_POINTER };
    let why = two.missing(&Features { level: 3, ops: VISION, block_kinds: 0, flags: 0 }).unwrap();
    assert!(why.contains("glint_scatter"), "{why}");
    assert!(two.missing(&Features { level: 3, ops: OP_CONV2D_GATE, block_kinds: 0, flags: 0 }).unwrap().contains("glint_conv2d_gate"));
    assert!(two.missing(&Features { level: 3, ops: 0, block_kinds: 0, flags: FEATURE_GRAPH_FEATURES }).unwrap().contains("GLINT_FEATURE_GRAPH_FEATURES"));
    // the grid's positions are the inverse of the row formula
    let g = Grid { height: 4, width: 6, merge: 2, reserved: 0 };
    let (ys, xs) = g.positions();
    for y in 0..4 {
        for x in 0..6 {
            let r = grid_row(&g, y, x);
            assert_eq!((ys[r], xs[r]), (y as i32, x as i32));
        }
    }
    assert_eq!((&ys[..6], &xs[..6]), (&[0, 0, 1, 1, 0, 0][..], &[0, 1, 0, 1, 2, 3][..]));
}

#[test]
fn level3_vision_stages_match_plain_arithmetic() {
    let dev = device();
    level3_stages(&dev, false);
}

/// The same stages in float32 buffers (`GLINT_FEATURE_BUFFER_F32`), held to float32 whatever the
/// backend's working precision, and the level 1 and 2 float stages that take them.
#[test]
fn level3_float32_buffers_compute_in_float32() {
    let dev = device();
    let f = dev.features().unwrap();
    if f.flags & FEATURE_BUFFER_F32 == 0 {
        assert!(dev.buffer_f32(2, 8).is_err() || dev.caps().unwrap().float_bits >= 32, "float32 buffers without the flag");
        return;
    }
    assert!(f.level >= 3 && f.ops & OP_SCATTER != 0, "float32 buffers belong to feature level 3");
    level3_stages(&dev, true);
    let tl = 2e-5f32;
    let narrow = dev.caps().unwrap().float_bits < 32;
    let mut rng = Rng(67);
    // values a float16 buffer cannot hold come back as written
    let exact = [1.0f32 + 1.0 / 8192.0, 70000.0, -3.0e-7, 0.1, 123456.79];
    let eb = dev.buffer_f32(1, exact.len()).unwrap();
    eb.write(&exact).unwrap();
    assert_eq!(eb.read(0, 1).unwrap(), exact, "a float32 buffer holds float32");
    for (t, d, o) in [(5usize, 24usize, 7usize), (9, 128, 16), (17, 200, 33)] {
        let x = rng.floats(t * d, 2.0);
        let xb = dev.buffer_f32(t, d).unwrap();
        xb.write(&x).unwrap();
        // linear and linear with bias, weights as a file gives them (bfloat16) and as float32
        let w = rng.floats(o * d, 1.0);
        let bias = rng.floats(o, 1.0);
        let wbf: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let wq: Vec<f32> = wbf.iter().map(|h| f32::from_bits((*h as u32) << 16)).collect();
        let dot = |w: &[f32], r: usize, k: usize| (0..d).map(|i| x[r * d + i] as f64 * w[k * d + i] as f64).sum::<f64>();
        let bytes = unsafe { std::slice::from_raw_parts(wbf.as_ptr().cast::<u8>(), wbf.len() * 2) };
        for (wt, wv, what) in [(dev.tensor_f32(&w, o, d).unwrap(), &w, "float32 weight"), (dev.tensor(DTYPE_BF16, bytes, o, d).unwrap(), &wq, "bfloat16 weight")] {
            // a float32 constant above 65,536 values may be held narrower by the backend; the file's bfloat16 never is
            let tlw = if what == "float32 weight" && narrow { tol(&dev) } else { tl };
            let ob = dev.buffer_f32(t, o).unwrap();
            dev.linear(&xb, &wt, &ob).unwrap();
            let want: Vec<f32> = (0..t * o).map(|i| dot(wv, i / o, i % o) as f32).collect();
            assert_close(&ob.read(0, t).unwrap(), &want, tlw, &format!("float32 linear [{t}, {d}] -> {o}, {what}"));
            if f.ops & OP_LINEAR_BIAS != 0 {
                let bt = dev.tensor_f32(&bias, 1, o).unwrap();
                dev.linear_bias(&xb, &wt, &bt, &ob).unwrap();
                let want: Vec<f32> = (0..t * o).map(|i| (dot(wv, i / o, i % o) + bias[i % o] as f64) as f32).collect();
                assert_close(&ob.read(0, t).unwrap(), &want, tlw, &format!("float32 linear_bias [{t}, {d}] -> {o}, {what}"));
            }
        }
        // rmsnorm, alone, with a residual and in place
        let nw = rng.floats(d, 1.0);
        let nt = dev.tensor_f32(&nw, 1, d).unwrap();
        let res = rng.floats(t * d, 1.0);
        let (rb, ob) = (dev.buffer_f32(t, d).unwrap(), dev.buffer_f32(t, d).unwrap());
        rb.write(&res).unwrap();
        let want = ref_rmsnorm(&x, &nw, 1e-5, d);
        dev.rmsnorm(&xb, &nt, 1e-5, None, &ob).unwrap();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, "float32 rmsnorm");
        dev.rmsnorm(&xb, &nt, 1e-5, Some(&rb), &ob).unwrap();
        let with: Vec<f32> = want.iter().zip(&res).map(|(a, b)| a + b).collect();
        assert_close(&ob.read(0, t).unwrap(), &with, tl, "float32 rmsnorm with a residual");
        let x2 = dev.buffer_f32(t, d).unwrap();
        x2.write(&x).unwrap();
        dev.rmsnorm(&x2, &nt, 1e-5, None, &x2).unwrap();
        assert_close(&x2.read(0, t).unwrap(), &want, tl, "float32 rmsnorm in place");
        // add, into a third buffer and into the first
        if f.ops & OP_ADD != 0 {
            dev.add(&xb, &rb, &ob).unwrap();
            let sum: Vec<f32> = x.iter().zip(&res).map(|(a, b)| a + b).collect();
            assert_close(&ob.read(0, t).unwrap(), &sum, tl, "float32 add");
            x2.write(&x).unwrap();
            dev.add(&x2, &rb, &x2).unwrap();
            assert_close(&x2.read(0, t).unwrap(), &sum, tl, "float32 add in place");
        }
        // swiglu
        if d % 2 == 0 {
            let n = d / 2;
            let ob = dev.buffer_f32(t, n).unwrap();
            dev.swiglu(&xb, &ob).unwrap();
            let want: Vec<f32> = (0..t * n)
                .map(|i| {
                    let (a, b) = (x[i / n * d + i % n] as f64, x[i / n * d + n + i % n] as f64);
                    (a / (1.0 + (-a).exp()) * b) as f32
                })
                .collect();
            assert_close(&ob.read(0, t).unwrap(), &want, tl, "float32 swiglu");
        }
    }
    // the set mask in float32 buffers, in query ranges: a state every row sees, then groups
    {
        let s = Shape { heads: 4, kv: 2, dim: 16 };
        let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 16, reserved: 0 };
        let (n, state) = (21usize, 6usize);
        let cols = (s.heads + 2 * s.kv) * s.dim;
        let qkv = rng.floats(n * cols, 1.0);
        let b = dev.buffer_f32(n, cols).unwrap();
        b.write(&qkv).unwrap();
        let out = dev.buffer_f32(n, s.heads * s.dim).unwrap();
        let group: Vec<i32> = (0..n).map(|i| if i < state { 0 } else { 1 + ((i - state) / 4) as i32 }).collect();
        let mask = Mask::Set { state_len: state, group: &group };
        for (q0, nq) in [(0usize, 8usize), (8, 1), (9, 12)] {
            dev.attention(&b, None, &shape, &mask, q0, nq, &out).unwrap();
        }
        let want = ref_attention(&qkv, None, &s, &|i, j| i < state || j < state || group[i] == group[j]);
        assert_close(&out.read(0, n).unwrap(), &want, tl, "float32 attention under the set mask");
    }
    // the features go into the language model's rows: float32 into a buffer of the working precision
    {
        let (t, d) = (6usize, 40usize);
        let (x, src) = (rng.floats(t * d, 1.0), rng.floats(2 * d, 1.0));
        let (dst, sb) = (dev.buffer(t, d).unwrap(), dev.buffer_f32(2, d).unwrap());
        dst.write(&x).unwrap();
        sb.write(&src).unwrap();
        dev.scatter(&sb, &[4, 1], &dst).unwrap();
        let mut want = x.clone();
        want[4 * d..5 * d].copy_from_slice(&src[..d]);
        want[d..2 * d].copy_from_slice(&src[d..]);
        assert_close(&dst.read(0, t).unwrap(), &want, tol(&dev), "float32 features scattered into working-precision rows");
        if narrow {
            // kinds are never mixed otherwise, and never misread
            let (a, b, c) = (dev.buffer_f32(t, d).unwrap(), dev.buffer(t, d).unwrap(), dev.buffer_f32(t, d).unwrap());
            a.write(&x).unwrap();
            b.write(&x).unwrap();
            assert!(dev.add(&a, &b, &c).is_err(), "a float32 and a float16 buffer in one add");
            assert!(dev.gelu(&b, &c).is_err(), "a float16 input into a float32 output");
            assert!(dev.scatter(&dev.buffer(2, d).unwrap(), &[0, 1], &a).is_err(), "working-precision rows into a float32 buffer");
        }
    }
}

fn level3_stages(dev: &Device, wide: bool) {
    let f = dev.features().unwrap();
    // float32 buffers are held to float32 on every backend
    let tl = if wide { 2e-5 } else { tol(dev) };
    let held32 = wide || dev.caps().unwrap().float_bits >= 32;
    let mk = |rows: usize, cols: usize| if wide { dev.buffer_f32(rows, cols) } else { dev.buffer(rows, cols) };
    let mut rng = Rng(61);
    let (t, d) = (12usize, 40usize);
    let x = rng.floats(t * d, 3.0);
    let xb = mk(t, d).unwrap();
    xb.write(&x).unwrap();

    if f.ops & OP_SCATTER != 0 {
        let src = rng.floats(3 * d, 1.0);
        let sb = mk(3, d).unwrap();
        sb.write(&src).unwrap();
        let dst = mk(t, d).unwrap();
        dst.write(&x).unwrap();
        let rows = [7i32, 0, 11];
        dev.scatter(&sb, &rows, &dst).unwrap();
        let mut want = x.clone();
        for (r, row) in rows.iter().enumerate() {
            want[*row as usize * d..][..d].copy_from_slice(&src[r * d..][..d]);
        }
        assert_close(&dst.read(0, t).unwrap(), &want, tl, "scatter");
        assert!(dev.scatter(&sb, &[0, 1, t as i32], &dst).is_err(), "a row past the end is refused");
        assert!(dev.scatter(&sb, &[0, 1, -1], &dst).is_err(), "a negative row is refused");
        assert_close(&dst.read(0, t).unwrap(), &want, tl, "a refused scatter writes nothing");
    }
    if f.ops & OP_LAYERNORM != 0 {
        let (w, b) = (rng.floats(d, 1.0), rng.floats(d, 0.5));
        let eps = 1e-6f32;
        let mut want = vec![0f32; t * d];
        for r in 0..t {
            let v = &x[r * d..][..d];
            let mean = v.iter().map(|a| *a as f64).sum::<f64>() / d as f64;
            let var = v.iter().map(|a| (*a as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            for k in 0..d {
                want[r * d + k] = (w[k] as f64 * (v[k] as f64 - mean) / (var + eps as f64).sqrt() + b[k] as f64) as f32;
            }
        }
        let (wt, bt, ob) = (dev.tensor_f32(&w, 1, d).unwrap(), dev.tensor_f32(&b, 1, d).unwrap(), mk(t, d).unwrap());
        dev.layernorm(&xb, &wt, &bt, eps, &ob).unwrap();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, "layernorm");
        let x2 = mk(t, d).unwrap();
        x2.write(&x).unwrap();
        dev.layernorm(&x2, &wt, &bt, eps, &x2).unwrap();
        assert_close(&x2.read(0, t).unwrap(), &want, tl, "layernorm in place");
        // a constant row has no variance: eps keeps it finite and the answer is the bias
        let flat = mk(1, d).unwrap();
        flat.write(&vec![2.5; d]).unwrap();
        dev.layernorm(&flat, &wt, &bt, eps, &flat).unwrap();
        assert_close(&flat.read(0, 1).unwrap(), &b, tl, "layernorm of a constant row");
    }
    if f.ops & OP_GELU != 0 {
        // erf by its series is too slow to converge at 4; a table of exact values instead
        let points = [-6.0f32, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 6.0];
        let exact = [-5.9204e-9f32, -0.004049694, -0.15865526, -0.15426877, 0.0, 0.34573123, 0.8413447, 1.9544997, 2.9959502, 6.0];
        let pb = mk(1, points.len()).unwrap();
        pb.write(&points).unwrap();
        let ob = mk(1, points.len()).unwrap();
        dev.gelu(&pb, &ob).unwrap();
        let got = ob.read(0, 1).unwrap();
        for ((g, w), p) in got.iter().zip(&exact).zip(&points) {
            assert!((g - w).abs() <= tl.max(2e-6) * w.abs().max(0.05), "gelu({p}): got {g}, want {w}");
        }
        dev.gelu(&pb, &pb).unwrap();
        assert_eq!(pb.read(0, 1).unwrap(), got, "gelu in place");
        // not the tanh approximation, which is 0.8412 at 1 and -0.1588 at -1
        assert!((got[6] - 0.8413447).abs() < (got[6] - 0.841192).abs() || !held32);
    }
    if f.ops & OP_MERGE_ROWS != 0 {
        let ob = mk(t / 4, d * 4).unwrap();
        dev.merge_rows(&xb, 4, &ob).unwrap();
        assert_close(&ob.read(0, t / 4).unwrap(), &x, tl, "merge_rows keeps the values in order");
        assert!(dev.merge_rows(&xb, 5, &mk(2, d * 5).unwrap()).is_err(), "rows must divide");
        assert!(dev.merge_rows(&xb, 4, &mk(t / 4, d * 4 + 1).unwrap()).is_err(), "out must be [rows / n, cols * n]");
    }
    if f.ops & OP_CONV2D_GATE != 0 {
        for (grid, c, k) in [
            (Grid { height: 4, width: 6, merge: 2, reserved: 0 }, 5usize, 3usize),
            (Grid { height: 2, width: 2, merge: 2, reserved: 0 }, 3, 3),
            (Grid { height: 6, width: 3, merge: 1, reserved: 0 }, 4, 5),
            (Grid { height: 3, width: 9, merge: 3, reserved: 0 }, 2, 1),
        ] {
            let (h, w) = (grid.height as usize, grid.width as usize);
            let n = h * w;
            let bcx = rng.floats(n * 3 * c, 1.5);
            let kernel = rng.floats(c * k * k, 1.0);
            // plain arithmetic on the raster grid
            let at = |y: i64, x: i64, ch: usize| -> f64 {
                if y < 0 || x < 0 || y >= h as i64 || x >= w as i64 {
                    return 0.0;
                }
                let r = grid_row(&grid, y as usize, x as usize);
                bcx[r * 3 * c + ch] as f64 * bcx[r * 3 * c + 2 * c + ch] as f64
            };
            let mut want = vec![0f32; n * c];
            for y in 0..h {
                for x in 0..w {
                    let r = grid_row(&grid, y, x);
                    for ch in 0..c {
                        let mut sum = 0f64;
                        for i in 0..k {
                            for j in 0..k {
                                sum += kernel[ch * k * k + i * k + j] as f64 * at(y as i64 + i as i64 - (k / 2) as i64, x as i64 + j as i64 - (k / 2) as i64, ch);
                            }
                        }
                        want[r * c + ch] = (bcx[r * 3 * c + c + ch] as f64 * sum) as f32;
                    }
                }
            }
            let (bb, kt, ob) = (mk(n, 3 * c).unwrap(), dev.tensor_f32(&kernel, c, k * k).unwrap(), mk(n, c).unwrap());
            bb.write(&bcx).unwrap();
            dev.conv2d_gate(&bb, &kt, &grid, &ob).unwrap();
            assert_close(&ob.read(0, n).unwrap(), &want, tl, &format!("conv2d_gate {h}x{w} merge {} kernel {k}", grid.merge));
            let wrong = Grid { height: grid.height + 1, ..grid };
            assert!(dev.conv2d_gate(&bb, &kt, &wrong, &ob).is_err(), "the grid must match the rows");
        }
        // an even kernel has no centre
        let (bb, kt, ob) = (mk(4, 3).unwrap(), dev.tensor_f32(&[0.0; 4], 1, 4).unwrap(), mk(4, 1).unwrap());
        assert!(dev.conv2d_gate(&bb, &kt, &Grid { height: 2, width: 2, merge: 2, reserved: 0 }, &ob).is_err());
    }
    if f.ops & OP_ATTENTION_AXIAL != 0 {
        let s = Shape { heads: 4, kv: 2, dim: 16 };
        let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 16, reserved: 0 };
        let grid = Grid { height: 4, width: 6, merge: 2, reserved: 0 };
        let (ys, xs) = grid.positions();
        let n = 24;
        let cols = (s.heads + 2 * s.kv) * s.dim;
        let (qn, kn) = (rng.floats(s.dim, 1.0), rng.floats(s.dim, 1.0));
        let (eps, theta) = (1e-5f32, 1.0e6f64);
        let qkv = rng.floats(n * cols, 2.0);
        for (with_q, with_k) in [(true, true), (false, false), (true, false)] {
            let mut want = qkv.clone();
            let (half, quarter) = (s.dim / 2, s.dim / 4);
            for (t, row) in want.chunks_mut(cols).enumerate() {
                for h in 0..s.heads + s.kv {
                    let v = &mut row[h * s.dim..(h + 1) * s.dim];
                    let normed = match (h < s.heads, with_q, with_k) {
                        (true, true, _) => ref_rmsnorm(v, &qn, eps, s.dim),
                        (false, _, true) => ref_rmsnorm(v, &kn, eps, s.dim),
                        _ => v.to_vec(),
                    };
                    for i in 0..half {
                        let pos = if i < quarter { ys[t] } else { xs[t] } as f64;
                        let ang = pos * theta.powf(-((2 * (i % quarter)) as f64) / half as f64);
                        let (sin, cos) = (ang.sin() as f32, ang.cos() as f32);
                        v[i] = normed[i] * cos - normed[i + half] * sin;
                        v[i + half] = normed[i + half] * cos + normed[i] * sin;
                    }
                }
            }
            let b = mk(n, cols).unwrap();
            b.write(&qkv).unwrap();
            let (qt, kt) = (dev.tensor_f32(&qn, 1, s.dim).unwrap(), dev.tensor_f32(&kn, 1, s.dim).unwrap());
            dev.attention_prepare_axial(&b, &shape, with_q.then_some(&qt), with_k.then_some(&kt), eps, theta, &ys, &xs).unwrap();
            assert_close(&b.read(0, n).unwrap(), &want, if wide { tl } else { tl.max(1e-4) }, &format!("attention_prepare_axial (norms {with_q} {with_k})"));
            // V is untouched
            let got = b.read(0, n).unwrap();
            let voff = (s.heads + s.kv) * s.dim;
            assert!(got.chunks(cols).zip(qkv.chunks(cols)).all(|(g, w)| g[voff..] == w[voff..]) || !held32);
        }
        // a patch at the origin is not rotated; two patches of one column share the across angles
        let b = mk(n, cols).unwrap();
        b.write(&qkv).unwrap();
        dev.attention_prepare_axial(&b, &shape, None, None, eps, theta, &ys, &xs).unwrap();
        assert_close(&b.read(0, 1).unwrap(), &qkv[..cols], tl, "the patch at (0, 0) is left as it is");
        let bad = AttnShape { head_dim: 18, ..shape };
        assert!(dev.attention_prepare_axial(&mk(n, 8 * 18).unwrap(), &bad, None, None, eps, theta, &ys, &xs).is_err(), "head_dim must divide by 4");
    }
    // all-to-all attention over a frame is the set mask with every row in the state; SigLIP2's heads are 72 wide,
    // which a backend's kernels may take in float32 buffers only (a tower runs there)
    if f.ops & OP_ATTENTION_AXIAL != 0 {
        for (dim, n) in [(16usize, 9usize), (72, 21)] {
            if dim == 72 && !wide {
                continue;
            }
            let s = Shape { heads: 4, kv: 2, dim };
            let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: dim as u32, reserved: 0 };
            let cols = (s.heads + 2 * s.kv) * s.dim;
            let qkv = rng.floats(n * cols, 1.0);
            let b = mk(n, cols).unwrap();
            b.write(&qkv).unwrap();
            let out = mk(n, s.heads * s.dim).unwrap();
            let group = vec![0i32; n];
            dev.attention(&b, None, &shape, &Mask::Set { state_len: n, group: &group }, 0, n, &out).unwrap();
            assert_close(&out.read(0, n).unwrap(), &ref_attention(&qkv, None, &s, &|_, _| true), tl, &format!("all-to-all attention, heads of {dim}"));
        }
    }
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

// ------------------------------------------------------- the encoder section

const ENCODER_STAGES: u64 = OP_ACTIVATE | OP_MASK_NEAR | OP_ROPE_NO_NORM;

fn ref_gelu(v: f32) -> f32 {
    // erf by its series (|x| <= 3.5 here), in double
    let x = (v as f64).clamp(-4.9, 4.9) / 2f64.sqrt();
    let (mut term, mut sum) = (x, x);
    for n in 1..80 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    (v as f64 * 0.5 * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * sum)) as f32
}

fn ref_activation(v: &[f32], bias: Option<&[f32]>, cols: usize, kind: Activation) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|row| {
            let x: Vec<f32> = (0..cols).map(|c| row[c] + bias.map_or(0.0, |b| b[c])).collect();
            match kind {
                Activation::None => x,
                Activation::Relu => x.iter().map(|v| v.max(0.0)).collect(),
                Activation::Gelu => x.iter().map(|v| ref_gelu(*v)).collect(),
                Activation::Geglu => (0..cols / 2).map(|c| ref_gelu(x[c]) * x[cols / 2 + c]).collect(),
            }
        })
        .collect()
}

#[test]
fn encoder_reports_are_coherent() {
    let f = device().features().unwrap();
    let blocks = (1 << BLOCK_ENCODER_ATTENTION) | (1 << BLOCK_ENCODER_FFN);
    if f.ops & ENCODER_STAGES != 0 || f.block_kinds & blocks != 0 || f.flags & FEATURE_GRAPH_SCORER != 0 {
        assert!(f.level >= 4, "a backend listing something of the encoder section reports feature level 4");
    }
    if f.flags & FEATURE_GRAPH_SCORER != 0 {
        assert_eq!(f.block_kinds & blocks, blocks, "a scorer graph is made of encoder blocks");
    }
    let three = Features { level: 3, ops: (1 << 14) - 1, block_kinds: 0x3e, flags: 0x1f };
    for (op, what) in [(OP_ACTIVATE, "glint_activate"), (OP_MASK_NEAR, "GLINT_MASK_NEAR"), (OP_ROPE_NO_NORM, "GLINT_OP_ROPE_NO_NORM")] {
        let why = three.missing(&Features { level: 4, ops: op, block_kinds: 0, flags: 0 }).unwrap();
        assert!(why.contains(what), "{why}");
    }
}

#[test]
fn encoder_stages_match_plain_arithmetic() {
    let dev = device();
    let (caps, f) = (dev.caps().unwrap(), dev.features().unwrap());
    let mut rng = Rng(71);
    if f.ops & OP_ACTIVATE != 0 {
        let (t, c) = (37usize, 96usize);
        let (x, b) = (rng.floats(t * c, 3.0), rng.floats(c, 1.0));
        let bias = dev.tensor_f32(&b, 1, c).unwrap();
        for kind in [Activation::None, Activation::Relu, Activation::Gelu, Activation::Geglu] {
            for with in [false, true] {
                let input = dev.buffer(t, c).unwrap();
                input.write(&x).unwrap();
                let want = ref_activation(&x, with.then_some(&b[..]), c, kind);
                let out = dev.buffer(t, want.len() / t).unwrap();
                dev.activate(&input, kind, with.then_some(&bias), &out).unwrap();
                assert_close(&out.read(0, out.rows).unwrap(), &want, tol(&dev), &format!("{kind:?}, bias {with}"));
                if kind != Activation::Geglu {
                    dev.activate(&input, kind, with.then_some(&bias), &input).unwrap();
                    assert_close(&input.read(0, input.rows).unwrap(), &want, tol(&dev), &format!("{kind:?} in place, bias {with}"));
                } else {
                    assert!(dev.activate(&input, kind, None, &input).is_err(), "GEGLU halves the width");
                }
            }
        }
        // an exact zero stays one: what padding a feed-forward to a multiple of 128 rests on
        let zeros = dev.buffer(2, 8).unwrap();
        zeros.write(&[0.0, 0.0, 0.0, 0.0, 5.0, -5.0, 0.0, 1e3, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
        let half = dev.buffer(2, 4).unwrap();
        dev.activate(&zeros, Activation::Geglu, None, &half).unwrap();
        assert!(half.read(0, half.rows).unwrap().iter().all(|v| *v == 0.0));
    }
    let shape = AttnShape { heads: 4, kv_heads: 4, head_dim: 64, reserved: 0 };
    let s = Shape { heads: 4, kv: 4, dim: 64 };
    let cols = 12 * 64;
    // three sequences in one call, the second longer than the window
    let (t, group): (usize, Vec<i32>) = (90, (0..90).map(|i| if i < 20 { 1 } else if i < 70 { 2 } else { 3 }).collect());
    if f.ops & OP_ROPE_NO_NORM != 0 {
        let pos: Vec<i32> = (0..t as i32).map(|i| if i < 20 { i } else if i < 70 { i - 20 } else { i - 70 }).collect();
        for theta in [10_000.0f64, 160_000.0] {
            let x = rng.floats(t * cols, 1.0);
            let mut want = x.clone();
            for (r, row) in want.chunks_mut(cols).enumerate() {
                for head in row[..8 * 64].chunks_mut(64) {
                    for i in 0..32 {
                        let (sin, cos) = (pos[r] as f64 / theta.powf(2.0 * i as f64 / 64.0)).sin_cos();
                        let (a, b) = (head[i] as f64, head[i + 32] as f64);
                        head[i] = (a * cos - b * sin) as f32;
                        head[i + 32] = (b * cos + a * sin) as f32;
                    }
                }
            }
            let q = dev.buffer(t, cols).unwrap();
            q.write(&x).unwrap();
            dev.attention_rope(&q, &shape, theta, 64, Some(&pos)).unwrap();
            assert_close(&q.read(0, q.rows).unwrap(), &want, tol(&dev), "rotary embedding without norms");
        }
    }
    if f.ops & OP_MASK_NEAR != 0 {
        let x = rng.floats(t * cols, 0.6);
        let q = dev.buffer(t, cols).unwrap();
        q.write(&x).unwrap();
        for window in [0u32, 1, 8, 19, 49, 1000, u32::MAX] {
            for grouped in [true, false] {
                let near = |i: usize, j: usize| i.abs_diff(j) <= window as usize && (!grouped || group[i] == group[j]);
                let want = ref_attention(&x, None, &s, &near);
                let mask = Mask::Near { window, group: grouped.then_some(&group[..]) };
                let out = dev.buffer(t, 4 * 64).unwrap();
                dev.attention(&q, None, &shape, &mask, 0, t, &out).unwrap();
                let whole = out.read(0, out.rows).unwrap();
                assert_close(&whole, &want, tol(&dev), &format!("near mask {window}, grouped {grouped}"));
                // the same rows in ranges
                let parts = dev.buffer(t, 4 * 64).unwrap();
                for (q0, nq) in [(0, 7), (7, 33), (40, 49), (89, 1)] {
                    dev.attention(&q, None, &shape, &mask, q0, nq, &parts).unwrap();
                }
                let parts = parts.read(0, parts.rows).unwrap();
                if caps.flags & CAP_REFERENCE != 0 {
                    assert_eq!(parts, whole, "query ranges");
                } else {
                    assert_close(&parts, &want, tol(&dev), "query ranges");
                }
            }
        }
        // a sequence computes the same alone as beside others
        let alone = dev.buffer(50, cols).unwrap();
        alone.write(&x[20 * cols..70 * cols]).unwrap();
        let (a, b) = (dev.buffer(50, 4 * 64).unwrap(), dev.buffer(t, 4 * 64).unwrap());
        dev.attention(&alone, None, &shape, &Mask::Near { window: 8, group: None }, 0, 50, &a).unwrap();
        dev.attention(&q, None, &shape, &Mask::Near { window: 8, group: Some(&group) }, 0, t, &b).unwrap();
        assert_close(&b.read(0, b.rows).unwrap()[20 * 256..70 * 256], &a.read(0, a.rows).unwrap(), tol(&dev), "a sequence beside others");
    }
}

// ----------------------------------------------------------- audio encoders

#[test]
fn audio_reports_are_coherent() {
    let f = device().features().unwrap();
    if f.flags & FEATURE_CAUSAL_F32 != 0 {
        assert!(f.flags & FEATURE_BUFFER_F32 != 0, "float32 causal stages need float32 buffers");
    }
    let none = Features { level: 4, ops: (1 << 19) - 1, block_kinds: !0, flags: (1 << 10) - 1 };
    for (ops, flags, what) in [(OP_CONV2D_DEPTHWISE, 0, "glint_conv2d_depthwise"), (OP_SILU, 0, "glint_silu"), (0, FEATURE_CAUSAL_F32, "GLINT_FEATURE_CAUSAL_F32")] {
        let why = none.missing(&Features { level: 4, ops, block_kinds: 0, flags }).unwrap();
        assert!(why.contains(what), "{why}");
    }
}

fn ref_conv2d_depthwise(x: &[f32], kernel: &[f32], bias: &[f32], (h, w): (usize, usize), k: usize, stride: usize) -> Vec<f32> {
    let c = bias.len();
    let half = (k / 2) as i64;
    let mut out = Vec::new();
    for y in (0..h).step_by(stride) {
        for xx in (0..w).step_by(stride) {
            for ch in 0..c {
                let mut sum = bias[ch] as f64;
                for i in 0..k {
                    for j in 0..k {
                        let (yy, xj) = (y as i64 + i as i64 - half, xx as i64 + j as i64 - half);
                        if yy >= 0 && xj >= 0 && (yy as usize) < h && (xj as usize) < w {
                            sum += kernel[ch * k * k + i * k + j] as f64 * x[(yy as usize * w + xj as usize) * c + ch] as f64;
                        }
                    }
                }
                out.push(sum as f32);
            }
        }
    }
    out
}

fn audio_stages(dev: &Device, wide: bool) {
    let f = dev.features().unwrap();
    let tl = if wide { 2e-5 } else { tol(dev) };
    let mk = |rows: usize, cols: usize| if wide { dev.buffer_f32(rows, cols) } else { dev.buffer(rows, cols) };
    let mut rng = Rng(83);
    if f.ops & OP_CONV2D_DEPTHWISE != 0 {
        // odd and even sides, one row, one column, one cell, strides 1 to 3, a 1 x 1 and a 5 x 5 kernel
        for ((h, w), c, k, stride) in
            [((8usize, 16usize), 24usize, 3usize, 2usize), ((7, 5), 40, 3, 2), ((1, 9), 8, 3, 2), ((9, 1), 8, 3, 2), ((1, 1), 256, 3, 2), ((6, 6), 16, 3, 1), ((7, 8), 16, 5, 3), ((4, 3), 8, 1, 1)]
        {
            let (x, kernel, bias) = (rng.floats(h * w * c, 1.0), rng.floats(c * k * k, 1.0), rng.floats(c, 1.0));
            let (oh, ow) = (h.div_ceil(stride), w.div_ceil(stride));
            let (xb, ob) = (mk(h * w, c).unwrap(), mk(oh * ow, c).unwrap());
            xb.write(&x).unwrap();
            let (kt, bt) = (dev.tensor_f32(&kernel, c, k * k).unwrap(), dev.tensor_f32(&bias, 1, c).unwrap());
            dev.conv2d_depthwise(&xb, &kt, &bt, h, w, stride, &ob).unwrap();
            let want = ref_conv2d_depthwise(&x, &kernel, &bias, (h, w), k, stride);
            assert_close(&ob.read(0, oh * ow).unwrap(), &want, tl, &format!("conv2d_depthwise {h} x {w} x {c}, kernel {k}, stride {stride}"));
            assert!(dev.conv2d_depthwise(&xb, &kt, &bt, h + 1, w, stride, &ob).is_err(), "a grid that is not x's rows");
            assert!(dev.conv2d_depthwise(&xb, &kt, &bt, h, w, 0, &ob).is_err(), "stride 0");
        }
    }
    if f.ops & OP_SILU != 0 {
        let (t, d) = (9usize, 40usize);
        let mut x = rng.floats(t * d, 6.0);
        x[..4].copy_from_slice(&[0.0, 60.0, -60.0, -1.278]);
        let want: Vec<f32> = x.iter().map(|v| (*v as f64 / (1.0 + (-(*v as f64)).exp())) as f32).collect();
        let (xb, ob) = (mk(t, d).unwrap(), mk(t, d).unwrap());
        xb.write(&x).unwrap();
        dev.silu(&xb, &ob).unwrap();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, "silu");
        dev.silu(&xb, &xb).unwrap();
        assert_close(&xb.read(0, t).unwrap(), &want, tl, "silu in place");
        assert!(dev.silu(&xb, &mk(t, d + 1).unwrap()).is_err(), "another shape");
    }
}

#[test]
fn audio_stages_match_plain_arithmetic() {
    let dev = device();
    audio_stages(&dev, false);
    if dev.features().unwrap().flags & FEATURE_BUFFER_F32 != 0 {
        audio_stages(&dev, true);
    }
}

/// `GLINT_FEATURE_CAUSAL_F32`: the causal convolution, Q and K preparation and
/// windowed attention in float32 buffers, held to float32.
#[test]
fn causal_stages_compute_in_float32() {
    let dev = device();
    if dev.features().unwrap().flags & FEATURE_CAUSAL_F32 == 0 {
        return;
    }
    let tl = 2e-5f32;
    let mut rng = Rng(89);
    for (t, d) in [(1usize, 24usize), (2, 24), (3, 40), (50, 96)] {
        let (bcx, kernel) = (rng.floats(t * 3 * d, 1.0), rng.floats(d * 3, 1.0));
        let (xb, ob) = (dev.buffer_f32(t, 3 * d).unwrap(), dev.buffer_f32(t, d).unwrap());
        xb.write(&bcx).unwrap();
        dev.conv_gate(&xb, &dev.tensor_f32(&kernel, d, 3).unwrap(), &ob).unwrap();
        let at = |r: i64, c: usize| if r < 0 { 0.0 } else { bcx[r as usize * 3 * d + c] as f64 * bcx[r as usize * 3 * d + 2 * d + c] as f64 };
        let want: Vec<f32> = (0..t * d)
            .map(|i| {
                let (r, c) = ((i / d) as i64, i % d);
                let sum: f64 = (0..3).map(|j| kernel[c * 3 + j as usize] as f64 * at(r - 2 + j, c)).sum();
                (bcx[r as usize * 3 * d + d + c] as f64 * sum) as f32
            })
            .collect();
        assert_close(&ob.read(0, t).unwrap(), &want, tl, &format!("float32 conv_gate [{t}, {d}]"));
    }
    let s = Shape { heads: 8, kv: 4, dim: 24 };
    let shape = AttnShape { heads: 8, kv_heads: 4, head_dim: 24, reserved: 0 };
    let cols = (s.heads + 2 * s.kv) * s.dim;
    let n = 75usize;
    let mut qkv = rng.floats(n * cols, 1.0);
    let (qn, kn) = (rng.floats(s.dim, 1.5), rng.floats(s.dim, 1.5));
    let b = dev.buffer_f32(n, cols).unwrap();
    b.write(&qkv).unwrap();
    dev.attention_prepare(&b, &shape, &dev.tensor_f32(&qn, 1, s.dim).unwrap(), &dev.tensor_f32(&kn, 1, s.dim).unwrap(), 1e-5, 1e6, 12, 0).unwrap();
    ref_prepare(&mut qkv, &s, &qn, &kn, 1e-5, 1e6, 12);
    assert_close(&b.read(0, n).unwrap(), &qkv, tl, "float32 attention_prepare");
    let out = dev.buffer_f32(n, s.heads * s.dim).unwrap();
    for window in [1usize, 7, 32, 200] {
        for (q0, nq) in [(0usize, 40usize), (40, 1), (41, 34)] {
            dev.attention(&b, None, &shape, &Mask::Window(window as u32), q0, nq, &out).unwrap();
        }
        let want = ref_attention(&qkv, None, &s, &|i, j| j <= i && j + window > i);
        assert_close(&out.read(0, n).unwrap(), &want, tl, &format!("float32 attention within a window of {window}"));
    }
}

// ------------------------------------------------- vision-language trunks with multi-axis positions

fn axes_stages(dev: &Device, wide: bool) {
    let f = dev.features().unwrap();
    let held32 = wide || dev.caps().unwrap().float_bits == 32;
    let tl = if held32 { 2e-6 } else { tol(dev) };
    let mk = |r: usize, c: usize| if wide { dev.buffer_f32(r, c) } else { dev.buffer(r, c) };
    let mut rng = Rng(77);
    if f.ops & OP_GELU_TANH != 0 {
        let (t, d) = (7usize, 130usize);
        let mut x = rng.floats(t * d, 4.0);
        x[..10].copy_from_slice(&[-40.0, -6.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 6.0, 40.0]);
        let want: Vec<f32> = x.iter().map(|v| { let v = *v as f64; (v * 0.5 * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())) as f32 }).collect();
        let (xb, ob) = (mk(t, d).unwrap(), mk(t, d).unwrap());
        xb.write(&x).unwrap();
        dev.gelu_tanh(&xb, &ob).unwrap();
        let got = ob.read(0, t).unwrap();
        for ((g, w), v) in got.iter().zip(&want).zip(&x) {
            assert!((g - w).abs() <= tl * w.abs().max(0.2), "gelu_tanh({v}): got {g}, want {w}");
        }
        dev.gelu_tanh(&xb, &xb).unwrap();
        assert_eq!(xb.read(0, t).unwrap(), got, "gelu_tanh in place");
        assert!(dev.gelu_tanh(&xb, &mk(t, d + 1).unwrap()).is_err(), "another shape");
    }
    if f.ops & OP_ATTENTION_AXES != 0 && !wide {
        let s = Shape { heads: 4, kv: 2, dim: 24 };
        let shape = AttnShape { heads: 4, kv_heads: 2, head_dim: 24, reserved: 0 };
        let (n, cols) = (11usize, (s.heads + 2 * s.kv) * s.dim);
        let (eps, theta) = (1e-6f32, 1.0e7f64);
        let (qn, kn) = (rng.floats(s.dim, 1.0), rng.floats(s.dim, 1.0));
        let (qt, kt) = (dev.tensor_f32(&qn, 1, s.dim).unwrap(), dev.tensor_f32(&kn, 1, s.dim).unwrap());
        let qkv = rng.floats(n * cols, 2.0);
        let loose = tl.max(1e-5);
        for rope_dim in [12usize, 24, 6] {
            let half = rope_dim / 2;
            // three axes interleaved, as the Qwen3.5 trunk's
            let axis_of: Vec<u32> = (0..half as u32).map(|i| i % 3).collect();
            let positions: Vec<i32> = (0..3).flat_map(|a| (0..n as i32).map(move |t| if t < 3 { t } else { 3 + a * (t % 4) + (a == 0) as i32 * 2 })).collect();
            for norms in [true, false] {
                let mut want = qkv.clone();
                for (t, row) in want.chunks_mut(cols).enumerate() {
                    for h in 0..s.heads + s.kv {
                        let v = &mut row[h * s.dim..(h + 1) * s.dim];
                        let normed = if norms { ref_rmsnorm(v, if h < s.heads { &qn } else { &kn }, eps, s.dim) } else { v.to_vec() };
                        v.copy_from_slice(&normed);
                        for i in 0..half {
                            let ang = positions[axis_of[i] as usize * n + t] as f64 * theta.powf(-2.0 * i as f64 / rope_dim as f64);
                            let (sin, cos) = (ang.sin() as f32, ang.cos() as f32);
                            v[i] = normed[i] * cos - normed[i + half] * sin;
                            v[i + half] = normed[i + half] * cos + normed[i] * sin;
                        }
                    }
                }
                let b = mk(n, cols).unwrap();
                b.write(&qkv).unwrap();
                dev.attention_prepare_axes(&b, &shape, norms.then_some((&qt, &kt)), eps, theta, rope_dim as u32, &axis_of, &positions).unwrap();
                assert_close(&b.read(0, n).unwrap(), &want, loose, &format!("attention_prepare_axes, rope {rope_dim}, norms {norms}"));
            }
            // every axis alike is the one-position rotary, value for value
            let line: Vec<i32> = (0..n as i32).map(|t| 2 * t + 1).collect();
            let (a, b) = (mk(n, cols).unwrap(), mk(n, cols).unwrap());
            a.write(&qkv).unwrap();
            b.write(&qkv).unwrap();
            dev.attention_prepare_axes(&a, &shape, Some((&qt, &kt)), eps, theta, rope_dim as u32, &axis_of, &[&line[..], &line, &line].concat()).unwrap();
            dev.attention_prepare_rope(&b, &shape, &qt, &kt, eps, theta, rope_dim as u32, Some(&line)).unwrap();
            assert_close(&a.read(0, n).unwrap(), &b.read(0, n).unwrap(), loose, "attention_prepare_axes with every axis alike");
        }
        let b = mk(n, cols).unwrap();
        assert!(dev.attention_prepare_axes(&b, &shape, None, eps, theta, 12, &[0, 1, 2, 3, 0, 1], &vec![0; 3 * n]).is_err(), "an axis that is not there");
    }
}

#[test]
fn axes_stages_match_plain_arithmetic() {
    let dev = device();
    axes_stages(&dev, false);
    if dev.features().unwrap().flags & FEATURE_BUFFER_F32 != 0 {
        axes_stages(&dev, true);
    }
    let two = Features { level: 2, ops: (1 << 8) - 1, block_kinds: 0, flags: 0 };
    for (ops, what) in [(OP_GELU_TANH, "glint_gelu_tanh"), (OP_ATTENTION_AXES, "glint_attention_prepare_axes")] {
        assert!(two.missing(&Features { level: 2, ops, block_kinds: 0, flags: 0 }).unwrap().contains(what));
    }
}

/// Not a test: how fast each pair the backend lists is multiplied, on the shape of a feed-forward layer. The products are
/// timed together (the device works through them without waiting), after one run that is not counted.
/// `cargo test --release --test backend_conformance -- --ignored --nocapture product_rates`
#[test]
#[ignore]
fn product_rates() {
    let dev = device();
    let caps = dev.caps().unwrap();
    let mut rng = Rng(3);
    let (o, d) = (7680, 2048);
    let ints = caps.precisions.iter().map(|p| (format!("w{}a{}", p.weight_bits, p.activation_bits), Pair::Int(p.weight_bits as u32, p.activation_bits as u32)));
    let list: Vec<_> = ints.chain(caps.floats.iter().map(|f| (f.name().to_string(), Pair::Float(f.format, f.activation)))).collect();
    println!("{}: weight [{o}, {d}], x10^12 multiply-accumulates a second", caps.device_name);
    for (name, pair) in &list {
        let (w, q) = (pair.weight(&dev, &mut rng, o, d, &vec![1e-4; o]), pair.quant(&dev, &mut rng, d));
        let kind = match pair { Pair::Int(_, a) => *a, Pair::Float(_, a) => *a };
        print!("  {name:<14}");
        for t in [128, 1024, 4096] {
            let x = dev.buffer(t, d).unwrap();
            x.write(&rng.floats(t * d, 1.0)).unwrap();
            let (a, y) = (dev.codes(t, d, kind).unwrap(), dev.buffer(t, o).unwrap());
            dev.quantize(&x, &q, &a).unwrap();
            dev.gemm(&a, &w, &y).unwrap();
            dev.sync().unwrap();
            let (mut n, mut each, start) = (0, 1, std::time::Instant::now());
            while start.elapsed().as_secs_f64() < 0.4 {
                (0..each).for_each(|_| dev.gemm(&a, &w, &y).unwrap());
                dev.sync().unwrap();
                n += each;
                each = (each * 2).min(16);
            }
            print!("  T={t}: {:6.2}", n as f64 * (t * o * d) as f64 / start.elapsed().as_secs_f64() / 1e12);
        }
        println!();
    }
}
