//! Reading a `d1q` container (a safetensors file) and the golden-vector file.
//!
//! The file is memory-mapped; tensors are handed to the backend straight from
//! the map, in the file's own layout.

use crate::backend::{codes_name, FloatFormat, CODES_E4M3, CODES_NVFP4, ELEMENT_E2M1, ELEMENT_E4M3, ELEMENT_E5M2, SCALE_E4M3, SCALE_E8M0, SCALE_NONE};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct SafeTensors {
    map: Mmap,
    data0: usize,
    pub entries: BTreeMap<String, Entry>,
    pub metadata: BTreeMap<String, String>,
}

/// Parse a safetensors header (the JSON after the 8-byte length).
pub fn parse_header(header: &[u8], payload_len: usize) -> Result<(BTreeMap<String, Entry>, BTreeMap<String, String>)> {
    let v: Value = serde_json::from_slice(header).context("safetensors header is not JSON")?;
    let obj = v.as_object().ok_or_else(|| anyhow!("safetensors header is not an object"))?;
    let mut entries = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (name, e) in obj {
        if name == "__metadata__" {
            if let Some(m) = e.as_object() {
                for (k, val) in m {
                    metadata.insert(k.clone(), val.as_str().unwrap_or_default().to_string());
                }
            }
            continue;
        }
        let dtype = e["dtype"].as_str().ok_or_else(|| anyhow!("{name}: no dtype"))?.to_string();
        let shape: Vec<usize> = e["shape"]
            .as_array()
            .ok_or_else(|| anyhow!("{name}: no shape"))?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(|| anyhow!("{name}: bad shape")))
            .collect::<Result<_>>()?;
        let off = e["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: no data_offsets"))?;
        let (start, end) = (
            off.first().and_then(Value::as_u64).ok_or_else(|| anyhow!("{name}: bad offsets"))? as usize,
            off.get(1).and_then(Value::as_u64).ok_or_else(|| anyhow!("{name}: bad offsets"))? as usize,
        );
        let width = match dtype.as_str() {
            "I8" | "U8" | "BOOL" => 1,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "F32" | "I32" | "U32" => 4,
            "F64" | "I64" | "U64" => 8,
            other => bail!("{name}: unsupported dtype {other}"),
        };
        let count: usize = shape.iter().product();
        if start > end || end > payload_len || end - start != count * width {
            bail!("{name}: data range {start}..{end} does not hold {shape:?} of {dtype}");
        }
        entries.insert(name.clone(), Entry { dtype, shape, start, end });
    }
    Ok((entries, metadata))
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        if map.len() < 8 {
            bail!("{}: too short for a safetensors file", path.display());
        }
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        if n > map.len() - 8 {
            bail!("{}: header length {n} exceeds the file", path.display());
        }
        let data0 = 8 + n;
        let (entries, metadata) =
            parse_header(&map[8..data0], map.len() - data0).with_context(|| path.display().to_string())?;
        Ok(SafeTensors { map, data0, entries, metadata })
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).ok_or_else(|| anyhow!("tensor `{name}` is not in the file"))
    }

    /// A tensor's raw bytes, checked against the dtype expected.
    pub fn bytes(&self, name: &str, dtype: &str) -> Result<(&[u8], &[usize])> {
        let e = self.entry(name)?;
        if e.dtype != dtype {
            bail!("tensor `{name}` is {}, expected {dtype}", e.dtype);
        }
        Ok((&self.map[self.data0 + e.start..self.data0 + e.end], &e.shape))
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (b, _) = self.bytes(name, "F32")?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn i32(&self, name: &str) -> Result<Vec<i32>> {
        let (b, _) = self.bytes(name, "I32")?;
        Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn i8(&self, name: &str) -> Result<&[i8]> {
        let (b, _) = self.bytes(name, "I8")?;
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<i8>(), b.len()) })
    }

    /// A half-precision tensor widened to float32.
    pub fn f16_as_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (b, _) = self.bytes(name, "F16")?;
        Ok(b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut m = man;
            let mut e: i32 = -1;
            loop {
                m <<= 1;
                e += 1;
                if m & 0x400 != 0 {
                    break;
                }
            }
            (sign << 31) | (((127 - 15 - e) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// How a float weight's codes are laid out, as the manifest says it: the element grid ("e4m3", "e5m2", "e2m1") and, with
/// block scales, their type ("e8m0", "e4m3") and how many neighbouring inputs share one. fp8 is `{"element": "e4m3"}`,
/// mxfp4 `{"element": "e2m1", "block": 32, "block_scale": "e8m0"}`, nvfp4 `{"element": "e2m1", "block": 16, "block_scale": "e4m3"}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightKind {
    pub element: String,
    #[serde(default)]
    pub block: u32,
    #[serde(default)]
    pub block_scale: Option<String>,
}

impl WeightKind {
    pub fn format(&self) -> Result<FloatFormat> {
        let element = match self.element.as_str() {
            "e4m3" => ELEMENT_E4M3,
            "e5m2" => ELEMENT_E5M2,
            "e2m1" => ELEMENT_E2M1,
            other => bail!("weight_kind: element `{other}` is none of e4m3, e5m2, e2m1"),
        };
        let scale_type = match self.block_scale.as_deref() {
            None => SCALE_NONE,
            Some("e8m0") => SCALE_E8M0,
            Some("e4m3") => SCALE_E4M3,
            Some(other) => bail!("weight_kind: block_scale `{other}` is none of e8m0, e4m3"),
        };
        if (scale_type == SCALE_NONE) != (self.block == 0) {
            bail!("weight_kind: `block` and `block_scale` go together");
        }
        Ok(FloatFormat { element, scale_type, block: self.block, reserved: 0 })
    }
}

/// One GEMM input in the manifest.
#[derive(Debug, Clone, Deserialize)]
pub struct Group {
    pub act_bits: u32,
    /// "e4m3" or "nvfp4": float codes with a step per row, no rotation (`alpha` unused, no `signs`). Absent: integers.
    #[serde(default)]
    pub act_kind: Option<String>,
    #[serde(default)]
    pub alpha: f64,
    pub width: usize,
}

impl Group {
    /// The float code type of this input (`CODES_*`); None: integers.
    pub fn float_codes(&self) -> Result<Option<u32>> {
        Ok(match self.act_kind.as_deref() {
            None => None,
            Some("e4m3") => Some(CODES_E4M3),
            Some("nvfp4") => Some(CODES_NVFP4),
            Some(other) => bail!("act_kind `{other}` is not supported (e4m3, nvfp4)"),
        })
    }
}

/// One weight GEMM in the manifest.
#[derive(Debug, Clone, Deserialize)]
pub struct Linear {
    pub weight_bits: u32,
    /// Absent: signed integers of `weight_bits`.
    #[serde(default)]
    pub weight_kind: Option<WeightKind>,
    pub shape: [usize; 2],
    pub input: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format: String,
    #[serde(default)]
    pub source: String,
    pub groups: BTreeMap<String, Group>,
    pub linears: BTreeMap<String, Linear>,
    /// The build's name when the file records one ("w8a8", "int4", ...).
    #[serde(default)]
    pub build: Option<String>,
    /// Set when the file was calibrated for one backend family ("sycl", "hip", ...).
    #[serde(default)]
    pub backend_family: Option<String>,
    #[serde(default)]
    pub config: Value,
    /// The model family that serves the file ("d1"); see `family`.
    #[serde(default)]
    pub family: Option<String>,
    /// The architecture the family builds its graph from (for d1: the
    /// release's `config.json`, with its `model_type`).
    #[serde(default)]
    pub arch: Option<Value>,
    /// The model's name, as responses report it.
    #[serde(default)]
    pub model: Option<String>,
}

impl Manifest {
    pub fn from_file(st: &SafeTensors) -> Result<Manifest> {
        let raw = st.metadata.get("manifest").ok_or_else(|| anyhow!("not a d1q container: no `manifest` in its metadata"))?;
        let m: Manifest = serde_json::from_str(raw).context("d1q manifest")?;
        m.check_format()?;
        Ok(m)
    }

    /// d1q-1 holds integers only. A file with float codes says d1q-2, so that a gds from before them refuses it
    /// and does not read packed 4-bit floats as integers.
    fn check_format(&self) -> Result<()> {
        if !matches!(self.format.as_str(), "d1q-1" | "d1q-2") {
            bail!("d1q format `{}` is not supported (this gds reads d1q-1 and d1q-2)", self.format);
        }
        for (name, g) in &self.groups {
            g.float_codes().with_context(|| format!("GEMM input {name}"))?;
        }
        for (name, l) in &self.linears {
            let float = self.groups.get(&l.input).is_some_and(|g| g.act_kind.is_some());
            if l.weight_kind.is_some() != float {
                bail!("linear {name}: a float weight and float activations go together (its input is {})", l.input);
            }
            if let Some(k) = &l.weight_kind {
                k.format().with_context(|| format!("linear {name}"))?;
                if self.format == "d1q-1" {
                    bail!("linear {name}: a d1q-1 file holds integer weights only; one with float weights is d1q-2");
                }
            }
        }
        Ok(())
    }

    /// nvfp4 by itself is NVIDIA's format, on both sides; its weights with FP8 activations are "nvfp4 x fp8".
    fn float_name(&self, weights: &str, input: &str) -> String {
        let nvfp4 = self.groups.get(input).is_some_and(|g| g.act_kind.as_deref() == Some("nvfp4"));
        if weights == "nvfp4" && !nvfp4 { "nvfp4 x fp8".into() } else { weights.into() }
    }

    /// The build's name: as recorded, else w<bits>a<bits> when the whole file is one pair, else "mixed".
    pub fn build_name(&self) -> String {
        if let Some(b) = &self.build {
            return b.clone();
        }
        let kinds: BTreeSet<String> =
            self.linears.values().map(|l| l.weight_kind.as_ref().and_then(|k| k.format().ok()).map_or(String::new(), |f| self.float_name(&f.name(), &l.input))).collect();
        if kinds.len() == 1 && !kinds.contains("") {
            return kinds.into_iter().next().unwrap_or_default();
        }
        if kinds.len() > 1 {
            return "mixed".to_string();
        }
        match self.pairs().ok().filter(|p| p.len() == 1).and_then(|p| p.keys().next().copied()) {
            Some((w, a)) => format!("w{w}a{a}"),
            None => "mixed".to_string(),
        }
    }

    /// The file's multiply work at a device's rates (multiply-accumulates per
    /// token over each pair's relative rate), or why the device cannot run it.
    pub fn cost(&self, caps: &crate::backend::Caps, backend: &str) -> std::result::Result<f64, String> {
        if let Some(family) = self.backend_family.as_deref().filter(|f| *f != backend) {
            return Err(format!("calibrated for the `{family}` backend family"));
        }
        let mut cost = 0.0;
        for (name, l) in &self.linears {
            let g = self.groups.get(&l.input).ok_or_else(|| format!("linear {name}: input {} is not in the manifest", l.input))?;
            if let Some(k) = &l.weight_kind {
                let f = k.format().map_err(|e| format!("linear {name}: {e}"))?;
                let act = g.float_codes().map_err(|e| format!("{}: {e}", l.input))?.unwrap_or_default();
                let Some(rate) = caps.float_rate(&f, act) else {
                    return Err(format!(
                        "it has {} weights x {} activations, which {backend} ({}) does not run (it runs: {})",
                        f.name(),
                        codes_name(act),
                        caps.device_name,
                        caps.precision_list()
                    ));
                };
                cost += (l.shape[0] * l.shape[1]) as f64 / rate;
                continue;
            }
            match caps.rate(l.weight_bits, g.act_bits) {
                Some(rate) => cost += (l.shape[0] * l.shape[1]) as f64 / rate,
                None => {
                    return Err(format!(
                        "it has GEMMs with {}-bit weights x {}-bit activations, which {backend} ({}) does not multiply natively (it runs: {})",
                        l.weight_bits,
                        g.act_bits,
                        caps.device_name,
                        caps.precision_list()
                    ))
                }
            }
        }
        Ok(cost)
    }

    /// Every (weight bits, activation bits) pair the file multiplies, with its count.
    pub fn pairs(&self) -> Result<BTreeMap<(u32, u32), usize>> {
        let mut out = BTreeMap::new();
        for (name, l) in &self.linears {
            let g = self.groups.get(&l.input).ok_or_else(|| anyhow!("linear {name}: input {} is not in the manifest", l.input))?;
            *out.entry((l.weight_bits, g.act_bits)).or_insert(0) += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_parses_and_checks_ranges() {
        let h = br#"{"__metadata__":{"k":"v"},"a":{"dtype":"I8","shape":[2,3],"data_offsets":[0,6]},"b":{"dtype":"F32","shape":[2],"data_offsets":[6,14]}}"#;
        let (e, m) = parse_header(h, 14).unwrap();
        assert_eq!(m["k"], "v");
        assert_eq!(e["a"].shape, vec![2, 3]);
        assert_eq!(e["b"].dtype, "F32");
        assert!(parse_header(h, 10).is_err(), "payload shorter than the offsets");
        let bad = br#"{"a":{"dtype":"I8","shape":[2,3],"data_offsets":[0,5]}}"#;
        assert!(parse_header(bad, 100).is_err(), "size does not match shape");
    }

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn float_kinds_are_read_and_checked() {
        let parse = |format: &str, act: &str, kind: &str| {
            let m: Manifest = serde_json::from_str(&format!(
                r#"{{"format":"{format}","groups":{{"L0.x":{{"act_bits":8,{act}"width":256}}}},"linears":{{"L0.w":{{"weight_bits":8,{kind}"shape":[8,256],"input":"L0.x"}}}}}}"#
            ))
            .unwrap();
            m.check_format().map(|_| m.build_name()).map_err(|e| format!("{e:#}"))
        };
        let act = r#""act_kind":"e4m3","#;
        assert_eq!(parse("d1q-2", act, r#""weight_kind":{"element":"e4m3"},"#).unwrap(), "fp8");
        assert_eq!(parse("d1q-2", act, r#""weight_kind":{"element":"e2m1","block":32,"block_scale":"e8m0"},"#).unwrap(), "mxfp4");
        assert_eq!(parse("d1q-2", act, r#""weight_kind":{"element":"e2m1","block":16,"block_scale":"e4m3"},"#).unwrap(), "nvfp4 x fp8");
        assert_eq!(parse("d1q-2", r#""act_kind":"nvfp4","#, r#""weight_kind":{"element":"e2m1","block":16,"block_scale":"e4m3"},"#).unwrap(), "nvfp4");
        assert!(parse("d1q-2", r#""act_kind":"fp3","#, r#""weight_kind":{"element":"e4m3"},"#).unwrap_err().contains("fp3"));
        assert_eq!(parse("d1q-2", act, r#""weight_kind":{"element":"e4m3","block":32,"block_scale":"e8m0"},"#).unwrap(), "mxfp8");
        assert_eq!(parse("d1q-1", "", "").unwrap(), "w8a8");
        assert!(parse("d1q-1", act, r#""weight_kind":{"element":"e4m3"},"#).unwrap_err().contains("d1q-2"));
        assert!(parse("d1q-2", "", r#""weight_kind":{"element":"e4m3"},"#).unwrap_err().contains("go together"));
        assert!(parse("d1q-2", act, "").unwrap_err().contains("go together"));
        assert!(parse("d1q-2", act, r#""weight_kind":{"element":"e4m3","block":32},"#).unwrap_err().contains("go together"));
        assert!(parse("d1q-3", "", "").unwrap_err().contains("not supported"));
    }

    #[test]
    fn manifest_pairs() {
        let m: Manifest = serde_json::from_str(
            r#"{"format":"d1q-1","groups":{"L0.ffn_in":{"act_bits":8,"alpha":0.03,"width":2048},"L0.ffn_mid":{"act_bits":4,"alpha":0.3,"width":7680}},
                "linears":{"L0.feed_forward.w1":{"weight_bits":8,"shape":[7680,2048],"input":"L0.ffn_in"},
                           "L0.feed_forward.w3":{"weight_bits":8,"shape":[7680,2048],"input":"L0.ffn_in"},
                           "L0.feed_forward.w2":{"weight_bits":4,"shape":[2048,7680],"input":"L0.ffn_mid"}}}"#,
        )
        .unwrap();
        let p = m.pairs().unwrap();
        assert_eq!(p[&(8, 8)], 2);
        assert_eq!(p[&(4, 4)], 1);
    }
}
