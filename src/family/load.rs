//! What families share when they put a d1q container on a device.

use crate::backend::{Buffer, Codes, Device, Quant, Tensor, Weight, DTYPE_BF16, DTYPE_F32, FEATURE_BUFFER_F32};
use crate::d1q::{Manifest, SafeTensors, WeightKind};
use crate::model::{LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;

/// One request's code buffers, one per quantizer shape.
pub struct CodesPool<'a> {
    dev: &'a Device,
    rows: usize,
    map: HashMap<(usize, u32), Codes>,
}

impl<'a> CodesPool<'a> {
    pub fn new(dev: &'a Device, rows: usize) -> Self {
        CodesPool { dev, rows, map: HashMap::new() }
    }

    /// Rotate and quantize `x` into this request's codes of the quantizer's shape.
    pub fn quantize(&mut self, x: &Buffer, q: &(String, Quant), trace: &mut Option<Trace>) -> Result<&Codes> {
        let key = (q.1.cols, q.1.bits);
        if !self.map.contains_key(&key) {
            self.map.insert(key, self.dev.codes(self.rows, q.1.cols, q.1.bits)?);
        }
        let codes = &self.map[&key];
        self.dev.quantize(x, &q.1, codes)?;
        if let Some(f) = trace.as_mut() {
            f(&q.0, codes)?;
        }
        Ok(codes)
    }
}

/// Tensors of one input stacked by rows into one weight on the device: a copy
/// of the file's bytes, in the file's precision.
pub fn float(dev: &Device, st: &SafeTensors, names: &[String], rows: usize, cols: usize) -> Result<Tensor> {
    let mut code = None;
    let mut bytes: Vec<u8> = Vec::new();
    for name in names {
        let (c, b) = raw(st, name)?;
        if code.is_some_and(|k| k != c) {
            bail!("{names:?} differ in precision; cannot stack them");
        }
        code = Some(c);
        bytes.extend_from_slice(b);
    }
    let code = code.ok_or_else(|| anyhow!("no tensor named"))?;
    let width = if code == DTYPE_F32 { 4 } else { 2 };
    if bytes.len() != rows * cols * width {
        bail!("{names:?}: {} values, expected {rows} x {cols}", bytes.len() / width);
    }
    dev.tensor(code, &bytes, rows, cols)
}

/// A float tensor's type for the backend and its bytes.
pub fn raw<'a>(st: &'a SafeTensors, name: &str) -> Result<(u32, &'a [u8])> {
    let dtype = st.entry(name)?.dtype.clone();
    let code = match dtype.as_str() {
        "BF16" => DTYPE_BF16,
        "F32" => DTYPE_F32,
        other => bail!("{name}: float tensors are BF16 or F32, not {other}"),
    };
    Ok((code, st.bytes(name, &dtype)?.0))
}

/// A float tensor of the file as float32.
pub fn on_host(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let (code, b) = raw(st, name)?;
    Ok(if code == DTYPE_F32 {
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    } else {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    })
}

/// A buffer of a media encoder: float32 where the backend has them. In float16
/// buffers the features land 1e-3 to 9e-3 from the float model
/// (docs/multimodal.md, section 9).
pub fn buffer(dev: &Device, rows: usize, cols: usize) -> Result<Buffer> {
    if dev.caps()?.float_bits < 32 && dev.features()?.flags & FEATURE_BUFFER_F32 != 0 { dev.buffer_f32(rows, cols) } else { dev.buffer(rows, cols) }
}

/// Load one media section (`kind`) from the model file or a file of its own:
/// the encoder, or why this server has none. A file given that is not the
/// model's (`belongs`) stops the start.
pub fn section<T>(
    file: &SafeTensors,
    own: Option<&std::path::Path>,
    kind: &str,
    has: fn(&SafeTensors) -> bool,
    belongs: impl FnOnce(&SafeTensors) -> Result<()>,
    load: impl FnOnce(&SafeTensors) -> Result<T>,
) -> Result<Result<T, String>> {
    Ok(match (has(file), own) {
        (false, None) => Err(format!("this server was started without the model's {kind} weights (give --{kind} <file>; calib/{kind}_pack.py writes it)")),
        (true, Some(_)) => anyhow::bail!("the model file has a {kind} section and --{kind} names another: give one"),
        (true, None) => load(file).map_err(|e| format!("{e:#}")),
        (false, Some(path)) => {
            let st = SafeTensors::open(path)?;
            if !has(&st) {
                anyhow::bail!("{}: no {kind} section (no `{kind}.*` tensors)", path.display());
            }
            belongs(&st).map_err(|e| anyhow!("{}: {e}", path.display()))?;
            load(&st).map_err(|e| format!("{e:#}"))
        }
    })
}

/// Uploads a d1q container's tensors: float tensors by name, quantizers by
/// GEMM input, and integer weights (linears that read one input may be
/// stacked by rows into one weight).
pub struct Loader<'a> {
    pub dev: &'a Device,
    pub st: &'a SafeTensors,
    pub manifest: &'a Manifest,
    pub prefix: String,
    pub weights: Vec<Weight>,
    pub quants: Vec<(String, Quant)>,
    pub linears: HashMap<String, LinearRef>,
}

impl<'a> Loader<'a> {
    pub fn new(dev: &'a Device, st: &'a SafeTensors, manifest: &'a Manifest, prefix: String) -> Self {
        Loader { dev, st, manifest, prefix, weights: Vec::new(), quants: Vec::new(), linears: HashMap::new() }
    }

    /// A float tensor, in the precision the file holds it (bfloat16 or float32).
    pub fn float(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor> {
        let full = format!("{}{name}", self.prefix);
        let dtype = self.st.entry(&full)?.dtype.clone();
        let code = match dtype.as_str() {
            "BF16" => DTYPE_BF16,
            "F32" => DTYPE_F32,
            other => bail!("{full}: float tensors are BF16 or F32, not {other}"),
        };
        let (bytes, shape) = self.st.bytes(&full, &dtype)?;
        if shape.iter().product::<usize>() != rows * cols {
            bail!("{full}: shape {shape:?}, expected {rows} x {cols}");
        }
        self.dev.tensor(code, bytes, rows, cols)
    }

    pub fn quant(&mut self, group: &str) -> Result<usize> {
        let g = self.manifest.groups.get(group).ok_or_else(|| anyhow!("GEMM input `{group}` is not in the manifest"))?;
        if let Some(codes) = g.float_codes()? {
            let q = self.dev.quant_float(g.width, codes)?;
            self.quants.push((group.to_string(), q));
            return Ok(self.quants.len() - 1);
        }
        let signs = self.st.i8(&format!("{group}.signs"))?;
        if signs.len() != g.width {
            bail!("{group}.signs: {} values, expected {}", signs.len(), g.width);
        }
        let q = self.dev.quant(signs, g.alpha as f32, g.act_bits)?;
        self.quants.push((group.to_string(), q));
        Ok(self.quants.len() - 1)
    }

    /// The named linears, which read one input, stacked by rows into one weight.
    pub fn weight(&mut self, names: &[String], quant: usize) -> Result<usize> {
        let group = &self.quants[quant].0;
        let mut bits = 0;
        let mut kind: Option<&WeightKind> = None;
        let mut cols = 0;
        let mut rows = 0;
        for n in names {
            let l = self.manifest.linears.get(n).ok_or_else(|| anyhow!("linear `{n}` is not in the manifest"))?;
            if &l.input != group {
                bail!("linear {n} reads {}, expected {group}", l.input);
            }
            if bits != 0 && (bits != l.weight_bits || cols != l.shape[1] || kind != l.weight_kind.as_ref()) {
                bail!("linears {names:?} read one input but differ in width, bits or kind; cannot stack them");
            }
            kind = l.weight_kind.as_ref();
            bits = l.weight_bits;
            cols = l.shape[1];
            rows += l.shape[0];
        }
        let float = kind.map(WeightKind::format).transpose()?;
        let dtype = if bits == 4 || float.is_some() { "U8" } else { "I8" };
        let index = self.weights.len();
        let mut codes: Vec<u8> = Vec::new();
        let mut block_scales: Vec<u8> = Vec::new();
        let mut scale: Vec<f32> = Vec::with_capacity(rows);
        let mut row0 = 0;
        for n in names {
            let l = &self.manifest.linears[n];
            let (bytes, _) = self.st.bytes(&format!("{n}.codes"), dtype)?;
            let stride = match &float {
                Some(f) => f.stride(cols),
                None if bits == 4 => cols.div_ceil(2),
                None => cols,
            };
            if float.is_some_and(|f| f.block != 0) {
                block_scales.extend_from_slice(self.st.bytes(&format!("{n}.block_scale"), "U8")?.0);
            }
            if bytes.len() != l.shape[0] * stride {
                bail!("{n}.codes: {} bytes for {:?} at {bits} bits", bytes.len(), l.shape);
            }
            if names.len() > 1 {
                codes.extend_from_slice(bytes);
            }
            let s = self.st.f32(&format!("{n}.scale"))?;
            if s.len() != l.shape[0] {
                bail!("{n}.scale: {} values for {} rows", s.len(), l.shape[0]);
            }
            scale.extend_from_slice(&s);
            self.linears.insert(n.clone(), LinearRef { weight: index, row0, rows: l.shape[0], quant });
            row0 += l.shape[0];
        }
        let bytes = if names.len() > 1 { &codes[..] } else { self.st.bytes(&format!("{}.codes", names[0]), dtype)?.0 };
        let w = match &float {
            Some(f) => self.dev.weight_float(f, bytes, &block_scales, rows, cols, &scale).with_context(|| format!("linears {names:?}"))?,
            None => self.dev.weight(bits, bytes, rows, cols, &scale)?,
        };
        self.weights.push(w);
        Ok(index)
    }
}

