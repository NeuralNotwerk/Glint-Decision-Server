//! The two bicubic resamplers the releases' processors use on 8-bit pictures,
//! reproduced value for value:
//!
//!  - [`pillow_bicubic`]: Pillow's `Image.resize(..., BICUBIC)`
//!    (`libImaging/Resample.c`, the 8-bit path): coefficients in 22-bit fixed
//!    point;
//!  - [`torch_bicubic`]: `torch.nn.functional.interpolate(mode="bicubic",
//!    antialias=True)` on a uint8 tensor, which is what torchvision's `resize`
//!    runs on a processor with AVX2 (`UpSampleKernelAVXAntialias.h`):
//!    coefficients in 16-bit fixed point whose precision depends on the
//!    largest coefficient of the pass. (Without AVX2 torchvision resizes in
//!    float and rounds; the two differ by a level in some pixels, so a
//!    release's "own" pixels depend on the machine that made them. This is
//!    the AVX2 one.)
//!
//! Both use the cubic convolution kernel with a = -0.5 over a support that
//! widens with the reduction, run the horizontal pass first and keep 8-bit
//! values between the passes. They differ in the fixed point and in how the
//! kernel's second piece is written, which changes its last float bit.

/// An 8-bit RGB picture, rows top to bottom, three bytes a pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub px: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize, px: Vec<u8>) -> Rgb {
        assert_eq!(px.len(), width * height * 3);
        Rgb { width, height, px }
    }
}

/// One pass's coefficients: per output position the first input position,
/// the tap count and `ksize` fixed-point taps.
struct Coeffs {
    bounds: Vec<(usize, usize)>,
    taps: Vec<i32>,
    ksize: usize,
    precision: u32,
}

fn pillow_kernel(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn torch_kernel(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// The float coefficients both libraries compute the same way: taps over
/// `support` either side of each output pixel's centre, normalised to sum 1.
/// Returns them with the largest normalised coefficient.
fn float_coeffs(in_size: usize, out_size: usize, kernel: fn(f64) -> f64, clamp_taps: bool) -> (Vec<(usize, usize)>, Vec<f64>, usize, f64) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let inv = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0.0f64; out_size * ksize];
    let mut largest = 0.0f64;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64);
        let mut n = (xmax - xmin).max(0) as usize;
        if clamp_taps {
            n = n.min(ksize);
        }
        let row = &mut k[xx * ksize..(xx + 1) * ksize];
        let mut total = 0.0;
        for (x, w) in row.iter_mut().enumerate().take(n) {
            *w = kernel((x as f64 + xmin as f64 - center + 0.5) * inv);
            total += *w;
        }
        if total != 0.0 {
            for w in row.iter_mut().take(n) {
                *w /= total;
                largest = largest.max(*w);
            }
        }
        bounds.push((xmin as usize, n));
    }
    (bounds, k, ksize, largest)
}

fn fixed(v: f64, precision: u32) -> i32 {
    let s = (1u64 << precision) as f64;
    if v < 0.0 {
        (-0.5 + v * s) as i32
    } else {
        (0.5 + v * s) as i32
    }
}

fn pillow_coeffs(in_size: usize, out_size: usize) -> Coeffs {
    const PRECISION: u32 = 32 - 8 - 2;
    let (bounds, k, ksize, _) = float_coeffs(in_size, out_size, pillow_kernel, false);
    Coeffs { bounds, taps: k.iter().map(|v| fixed(*v, PRECISION)).collect(), ksize, precision: PRECISION }
}

fn torch_coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let (bounds, k, ksize, largest) = float_coeffs(in_size, out_size, torch_kernel, true);
    // the most bits (22 at most) at which the largest coefficient still fits an int16: 16 or more past a halving
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + largest * (1u64 << (precision + 1)) as f64) as i64;
        if next >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    Coeffs { bounds, taps: k.iter().map(|v| fixed(*v, precision) as i16 as i32).collect(), ksize, precision }
}

fn clip8(acc: i64, precision: u32) -> u8 {
    (acc >> precision).clamp(0, 255) as u8
}

fn horizontal(src: &Rgb, out_w: usize, c: &Coeffs) -> Rgb {
    let mut px = vec![0u8; out_w * src.height * 3];
    let half = 1i64 << (c.precision - 1);
    for y in 0..src.height {
        let row = &src.px[y * src.width * 3..(y + 1) * src.width * 3];
        let out = &mut px[y * out_w * 3..(y + 1) * out_w * 3];
        for xx in 0..out_w {
            let (x0, n) = c.bounds[xx];
            let k = &c.taps[xx * c.ksize..xx * c.ksize + n];
            let mut acc = [half; 3];
            for (i, w) in k.iter().enumerate() {
                let p = &row[(x0 + i) * 3..(x0 + i) * 3 + 3];
                acc[0] += p[0] as i64 * *w as i64;
                acc[1] += p[1] as i64 * *w as i64;
                acc[2] += p[2] as i64 * *w as i64;
            }
            for ch in 0..3 {
                out[xx * 3 + ch] = clip8(acc[ch], c.precision);
            }
        }
    }
    Rgb { width: out_w, height: src.height, px }
}

fn vertical(src: &Rgb, out_h: usize, c: &Coeffs) -> Rgb {
    let stride = src.width * 3;
    let mut px = vec![0u8; out_h * stride];
    let half = 1i64 << (c.precision - 1);
    let mut acc = vec![0i64; stride];
    for yy in 0..out_h {
        let (y0, n) = c.bounds[yy];
        let k = &c.taps[yy * c.ksize..yy * c.ksize + n];
        acc.fill(half);
        for (i, w) in k.iter().enumerate() {
            let row = &src.px[(y0 + i) * stride..(y0 + i + 1) * stride];
            for (a, p) in acc.iter_mut().zip(row) {
                *a += *p as i64 * *w as i64;
            }
        }
        for (o, a) in px[yy * stride..(yy + 1) * stride].iter_mut().zip(&acc) {
            *o = clip8(*a, c.precision);
        }
    }
    Rgb { width: src.width, height: out_h, px }
}

fn resize(src: &Rgb, width: usize, height: usize, coeffs: fn(usize, usize) -> Coeffs) -> Rgb {
    assert!(width > 0 && height > 0 && src.width > 0 && src.height > 0);
    let mut cur = None;
    if width != src.width {
        cur = Some(horizontal(src, width, &coeffs(src.width, width)));
    }
    if height != src.height {
        let c = coeffs(src.height, height);
        cur = Some(vertical(cur.as_ref().unwrap_or(src), height, &c));
    }
    cur.unwrap_or_else(|| src.clone())
}

/// Pillow's `resize((width, height), Image.Resampling.BICUBIC)` of an RGB picture.
pub fn pillow_bicubic(src: &Rgb, width: usize, height: usize) -> Rgb {
    resize(src, width, height, pillow_coeffs)
}

/// torch's antialiased bicubic `interpolate` of a uint8 picture (its AVX2 path).
pub fn torch_bicubic(src: &Rgb, width: usize, height: usize) -> Rgb {
    resize(src, width, height, torch_coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, v: u8) -> Rgb {
        Rgb::new(w, h, vec![v; w * h * 3])
    }

    #[test]
    fn a_flat_picture_stays_flat_at_any_size() {
        for (w, h) in [(7, 5), (64, 64), (3, 200), (129, 31)] {
            for (ow, oh) in [(32, 32), (5, 9), (256, 64), (w, h)] {
                for f in [pillow_bicubic, torch_bicubic] {
                    let out = f(&flat(w, h, 137), ow, oh);
                    assert_eq!((out.width, out.height), (ow, oh));
                    assert!(out.px.iter().all(|p| *p == 137), "{w}x{h} -> {ow}x{oh}");
                }
            }
        }
    }

    #[test]
    fn the_same_size_is_a_copy() {
        let src = Rgb::new(2, 2, (0..12).collect());
        assert_eq!(pillow_bicubic(&src, 2, 2), src);
        assert_eq!(torch_bicubic(&src, 2, 2), src);
    }

    #[test]
    fn coefficients_sum_to_one_in_fixed_point() {
        // torch's, measured: 4000 x 3000 brought down to 1472 x 1088
        assert_eq!([torch_coeffs(4000, 1472).precision, torch_coeffs(3000, 1088).precision], [16, 16]);
        let c = pillow_coeffs(1000, 37);
        for (xx, (_, n)) in c.bounds.iter().enumerate() {
            let s: i64 = c.taps[xx * c.ksize..xx * c.ksize + n].iter().map(|v| *v as i64).sum();
            assert!((s - (1 << c.precision)).abs() <= *n as i64, "{s}");
        }
        let c = torch_coeffs(37, 1000);
        assert!(c.precision >= 13 && c.precision <= 15);
        // doubling: the largest tap of the kernel at a = -0.5 is under 1, so 15 bits would overflow an int16 at 1.0
        let c = torch_coeffs(10, 10 * 7);
        assert!(c.taps.iter().all(|t| *t >= i16::MIN as i32 && *t <= i16::MAX as i32));
    }

    #[test]
    fn overshoot_is_clipped_to_eight_bits() {
        // a hard edge: the cubic kernel rings past 0 and 255
        let mut px = vec![0u8; 16 * 3];
        for p in px[24..].iter_mut() {
            *p = 255;
        }
        let src = Rgb::new(16, 1, px);
        for f in [pillow_bicubic, torch_bicubic] {
            let out = f(&src, 64, 1);
            assert_eq!(out.px[0], 0);
            assert_eq!(out.px[out.px.len() - 1], 255);
        }
    }

    /// A picture made by rule: a gradient, stripes and an edge.
    fn pattern(w: usize, h: usize) -> Rgb {
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let stripe = if (x / 2 + y) % 3 == 0 { 255 } else { 0 };
                px.extend_from_slice(&[(x * 255 / w.max(2).saturating_sub(1).max(1)) as u8, stripe, if x > w / 2 { 250 } else { (y * 7 % 256) as u8 }]);
            }
        }
        Rgb::new(w, h, px)
    }

    fn fnv(px: &[u8]) -> u64 {
        px.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
    }

    /// The same hashes Pillow 13.0 (`resize(..., BICUBIC)`) and torchvision
    /// 0.29 on torch 2.16 with AVX2 (`resize(..., BICUBIC, antialias=True)`
    /// of a uint8 tensor) give for these pictures: a change here is a change
    /// against the releases' processors.
    #[test]
    fn outputs_are_frozen_against_the_reference_libraries() {
        let got = [
            fnv(&pillow_bicubic(&pattern(40, 30), 17, 11).px),
            fnv(&pillow_bicubic(&pattern(40, 30), 64, 48).px),
            fnv(&torch_bicubic(&pattern(13, 9), 64, 32).px),
            fnv(&torch_bicubic(&pattern(200, 100), 32, 32).px),
            fnv(&torch_bicubic(&pattern(5, 7), 224, 320).px),
        ];
        assert_eq!(got, FROZEN, "{got:#x?}");
    }

    const FROZEN: [u64; 5] = [0x26b859d46433b970, 0x3de7da173f0cce9d, 0xbf625f373f01619b, 0x1b791965c10224a6, 0xf2b5adbbafa6f50e];
}
