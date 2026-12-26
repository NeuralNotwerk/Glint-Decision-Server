//! What every model family shares about a loaded model: the level the
//! backend is driven at, the choice of file by device, and the hooks the
//! checks use.

use crate::backend::{Caps, Codes, CAP_BLOCKS, CAP_STAGES, CAP_WHOLE_FORWARD};
use crate::d1q::{Manifest, SafeTensors};
use anyhow::{bail, Context, Result};
use std::path::PathBuf;

/// Where one of the file's linears sits in the (stacked) weights on the device.
#[derive(Clone, Copy, Debug)]
pub struct LinearRef {
    pub weight: usize,
    pub row0: usize,
    pub rows: usize,
    pub quant: usize,
}

/// A request stopped because its caller went away.
#[derive(Debug)]
pub struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cancelled")
    }
}
impl std::error::Error for Cancelled {}

/// Called after each quantize with the GEMM input's name (`L3.ffn_in`) and its codes.
pub type Trace<'a> = &'a mut dyn FnMut(&str, &Codes) -> Result<()>;

/// How much of the graph one backend call takes (`glint_backend.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// One call per fused step; the fallback, and what `gds check` traces through.
    Stages,
    /// One call per residual half of a layer.
    Blocks,
    /// One call per request.
    Graph,
}

impl Level {
    pub fn parse(s: &str) -> Result<Option<Level>> {
        Ok(match s {
            "auto" => None,
            "stages" => Some(Level::Stages),
            "blocks" => Some(Level::Blocks),
            "graph" | "forward" => Some(Level::Graph),
            other => bail!("level `{other}`: one of auto, stages, blocks, graph"),
        })
    }
    pub fn flag(self) -> u32 {
        match self {
            Level::Stages => CAP_STAGES,
            Level::Blocks => CAP_BLOCKS,
            Level::Graph => CAP_WHOLE_FORWARD,
        }
    }
}

/// Among several d1q files, the one this device should serve: every
/// precision pair native, then the build the backend names as its fastest,
/// then the least multiply work at the rates it reports. A file may be
/// calibrated for one backend family (`backend_family` in its manifest); such
/// a file is only used on that family. Returns the file and the reason.
pub fn choose(files: &[PathBuf], caps: &Caps, backend: &str) -> Result<(PathBuf, String)> {
    if files.is_empty() {
        bail!("no model file given");
    }
    let mut best: Option<(bool, f64, PathBuf, String)> = None;
    let mut refused = Vec::new();
    for f in files {
        let st = SafeTensors::open(f)?;
        let m = Manifest::from_file(&st).with_context(|| f.display().to_string())?;
        match m.cost(caps, backend) {
            Err(why) => refused.push(format!("{}: {why}", f.display())),
            Ok(cost) => {
                let named = !caps.preferred_build.is_empty() && m.build_name() == caps.preferred_build;
                let better = match &best {
                    None => true,
                    Some((b_named, b_cost, _, _)) => (named && !b_named) || (named == *b_named && cost < *b_cost),
                };
                if better {
                    let why = if named {
                        format!("build `{}` is the backend's preferred one", caps.preferred_build)
                    } else if files.len() > 1 {
                        format!("least multiply work at this device's rates: {cost:.3e}")
                    } else {
                        "the only file given".to_string()
                    };
                    best = Some((named, cost, f.clone(), why));
                }
            }
        }
    }
    match best {
        Some((_, _, f, why)) => Ok((f, why)),
        None => bail!("no model file can run on {backend} ({}): {}", caps.device_name, refused.join("; ")),
    }
}

