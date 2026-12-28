//! The small models the graph tests write hold integer codes. Here each becomes a float build of the same shapes, so
//! that one test drives a family's graph through every kind of GEMM.
#![allow(dead_code)]

use glint::d1q::SafeTensors;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The checkout: where cargo runs the test, or where it was built. A test binary copied to another machine is told with
/// CARGO_MANIFEST_DIR=<folder>, under which it looks for `target/` and writes its small models.
pub fn root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")), PathBuf::from)
}

/// "fp8", "mxfp4", "nvfp4" (weights and activations), or "mixed": every third GEMM input's linears in mxfp4 and the others in fp8.
pub const FLOAT_BUILDS: [&str; 4] = ["fp8", "mxfp4", "nvfp4", "mixed"];

/// Rewrite the 8-bit container `src` as a d1q-2 file with float codes. The values are other random values: only shapes
/// and structure carry over.
pub fn as_float(src: &Path, build: &str) -> PathBuf {
    let st = SafeTensors::open(src).unwrap();
    let mut manifest: Value = serde_json::from_str(&st.metadata["manifest"]).unwrap();
    let mut header = Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut put = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
        data.extend_from_slice(bytes);
    };
    let inputs: Vec<String> = manifest["groups"].as_object().unwrap().keys().cloned().collect();
    let small = |input: &str| match build {
        "fp8" => false,
        "mxfp4" | "nvfp4" => true,
        _ => inputs.iter().position(|g| g == input).unwrap() % 3 == 0,
    };
    let nvfp4 = build == "nvfp4";
    let block = if nvfp4 { 16 } else { 32 };
    let linears = manifest["linears"].as_object().unwrap().clone();
    for (name, e) in &st.entries {
        let bytes = st.bytes(name, &e.dtype).unwrap().0;
        if name.ends_with(".signs") {
            continue;
        }
        let owner = name.strip_suffix(".codes").or_else(|| name.strip_suffix(".scale")).filter(|n| linears.contains_key(*n));
        let Some(linear) = owner else {
            put(name, &e.dtype, &e.shape, bytes);
            continue;
        };
        let four = small(linears[linear]["input"].as_str().unwrap());
        if name.ends_with(".scale") {
            // values of E2M1 codes are about an eighth of the integers'
            let up = if four { 8.0 } else { 1.0 };
            let v: Vec<u8> = st.f32(name).unwrap().iter().flat_map(|s| (s * up).to_le_bytes()).collect();
            put(name, "F32", &e.shape, &v);
        } else if four {
            let (rows, cols) = (e.shape[0], e.shape[1]);
            let codes: Vec<u8> = (0..rows * cols.div_ceil(2)).map(|i| bytes[i]).collect();
            put(name, "U8", &[rows, cols.div_ceil(2)], &codes);
            // a row of padding stays zero whatever its block scales
            let blocks: Vec<u8> = (0..rows * cols.div_ceil(block))
                .map(|i| bytes[(i * 31) % bytes.len()])
                .map(|b| if nvfp4 { 0x2c + b % 0x1c } else { 124 + b % 7 }) // E4M3 0.19 to 1.9, or powers of two about 1
                .collect();
            put(&format!("{linear}.block_scale"), "U8", &[rows, cols.div_ceil(block)], &blocks);
        } else {
            let codes: Vec<u8> = bytes.iter().map(|c| if c & 0x7f == 0x7f { c - 1 } else { *c }).collect();
            put(name, "U8", &e.shape, &codes);
        }
    }
    for g in manifest["groups"].as_object_mut().unwrap().values_mut() {
        *g = json!({"act_bits": if nvfp4 { 4 } else { 8 }, "act_kind": if nvfp4 { "nvfp4" } else { "e4m3" }, "width": g["width"]});
    }
    for l in manifest["linears"].as_object_mut().unwrap().values_mut() {
        let four = small(l["input"].as_str().unwrap());
        l["weight_bits"] = json!(if four { 4 } else { 8 });
        l["weight_kind"] = if four { json!({"element": "e2m1", "block": block, "block_scale": if nvfp4 { "e4m3" } else { "e8m0" }}) } else { json!({"element": "e4m3"}) };
    }
    manifest["format"] = json!("d1q-2");
    header.insert("__metadata__".into(), json!({"manifest": manifest.to_string()}));
    let header = Value::Object(header).to_string().into_bytes();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    let path = src.with_file_name(format!("{}.{build}.safetensors", src.file_name().unwrap().to_str().unwrap().trim_end_matches(".safetensors")));
    std::fs::write(&path, out).unwrap();
    path
}

/// The file as written and, on a backend that runs float codes, its float builds.
pub fn builds(dev: &glint::backend::Device, src: &Path) -> Vec<(String, SafeTensors)> {
    let caps = dev.caps().unwrap();
    let mut out = vec![("integer".to_string(), SafeTensors::open(src).unwrap())];
    for build in FLOAT_BUILDS {
        let st = SafeTensors::open(&as_float(src, build)).unwrap();
        match glint::d1q::Manifest::from_file(&st).unwrap().cost(&caps, dev.name()) {
            Ok(_) => out.push((build.to_string(), st)),
            Err(why) => println!("{build}: {why}"),
        }
    }
    out
}
