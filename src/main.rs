//! `gds`: the Glint Decision Server command.
//!
//! A decision model answers typed questions (yes/no, choice, score) about a
//! piece of text with probabilities. It generates no text: one request is one
//! pass over the input, run on a device backend loaded at run time.

use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand};
use glint::backend::{self, Device};
use glint::engine::{Engine, Options};
use glint::family::{self, Source};
use glint::model::Level;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "gds", version, about = "Glint Decision Server")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Release {
    /// The model release's folder: tokenizer.json, config.json, and (when it has them) tokenizer_config.json, calibration.json
    #[arg(long)]
    release: PathBuf,
    /// Longest input, in tokens; a longer request gets HTTP 400
    #[arg(long, default_value_t = 32768)]
    max_tokens: usize,
}

#[derive(Args)]
struct Load {
    /// A d1q model file. Give several (builds for different hardware) and the one that suits the device is served
    #[arg(long, required = true)]
    model: Vec<PathBuf>,
    #[command(flatten)]
    release: Release,
    /// Device backend: a name (libglint_<name>.so is looked up) or a path to the library
    #[arg(long, default_value = "cpu")]
    backend: String,
    /// Folder holding the backend libraries (else $GLINT_BACKEND_DIR, else beside the executable)
    #[arg(long)]
    backend_dir: Option<PathBuf>,
    /// Options passed to the backend as they are, "key=value;key=value" (device choice, threads, tuning)
    #[arg(long, default_value = "")]
    backend_opt: String,
    /// How much of the graph one backend call takes: auto (the backend's preference), stages, blocks, graph
    #[arg(long, default_value = "auto")]
    level: String,
    /// The model name reported in responses (default: the manifest's, else the file name)
    #[arg(long)]
    model_name: Option<String>,
    /// The model family, for a file whose manifest does not name one
    #[arg(long)]
    family: Option<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Serve POST /v1/systemone
    Serve {
        #[command(flatten)]
        load: Load,
        /// Address to listen on, addr:port
        #[arg(long)]
        listen: String,
    },
    /// Check a backend against the golden integer sums and expected answers
    Check {
        #[command(flatten)]
        load: Load,
        /// Golden-vector file for this model build
        #[arg(long)]
        golden: Option<PathBuf>,
        /// Requests to answer (JSON lines: {"id", "purpose", "request"} or bare requests)
        #[arg(long)]
        requests: Option<PathBuf>,
        /// Expected answers for --requests (JSON lines: {"id", "answers"})
        #[arg(long)]
        expect: Option<PathBuf>,
        /// Write the answers here (JSON lines); answers already there are reused
        #[arg(long)]
        out: Option<PathBuf>,
        /// Answer about this many requests, spread over every purpose (0 = all)
        #[arg(long, default_value_t = 0)]
        sample: usize,
        /// Holds for the answer statistics, replacing the defaults for the backend's float precision: "mean=0.01,p99=0.06,max=0.15,flips=0.015"
        #[arg(long, default_value = "")]
        tolerance: String,
    },
    /// Print each request's token ids, or compare them with the release's own
    Tokens {
        #[command(flatten)]
        release: Release,
        /// The model family whose prompt is built
        #[arg(long, default_value = "d1")]
        family: String,
        #[arg(long)]
        requests: PathBuf,
        /// Reference dump to compare with (calib/tokens_ref.py)
        #[arg(long)]
        expect: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Describe a backend's device: precisions, preferred level and build
    Backend {
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long)]
        backend_dir: Option<PathBuf>,
        #[arg(long, default_value = "")]
        backend_opt: String,
    },
}

fn open(backend: &str, dir: Option<&PathBuf>, opt: &str) -> Result<Device> {
    let lib = backend::resolve(backend, dir.map(|p| p.as_path()))?;
    Device::open(&lib, opt)
}

fn load(l: &Load) -> Result<Engine> {
    let dev = open(&l.backend, l.backend_dir.as_ref(), &l.backend_opt)?;
    let caps = dev.caps()?;
    eprintln!("gds: backend {} on {} (float{}, runs {})", dev.name(), caps.device_name, caps.float_bits, caps.precision_list());
    let t = std::time::Instant::now();
    let engine = Engine::load(
        &dev,
        &Options {
            model_files: &l.model,
            release: &l.release.release,
            max_tokens: l.release.max_tokens,
            model_name: l.model_name.clone(),
            family: l.family.as_deref(),
            level: Level::parse(&l.level)?,
        },
    )?;
    let level = engine.model.lock().unwrap().level();
    eprintln!(
        "gds: `{}` (family {}, build {}) loaded in {:.1}s, driving the backend at the {level:?} level",
        engine.model_name,
        engine.family.name(),
        engine.manifest.build_name(),
        t.elapsed().as_secs_f64()
    );
    Ok(engine)
}

fn run() -> Result<bool> {
    match Cli::parse().command {
        Command::Serve { load: l, listen } => {
            let engine = Arc::new(load(&l)?);
            tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(glint::server::serve(engine, &listen))?;
            Ok(true)
        }
        Command::Check { load: l, golden, requests, expect, out, sample, tolerance } => {
            if golden.is_none() && requests.is_none() {
                bail!("nothing to check: give --golden and/or --requests");
            }
            let engine = load(&l)?;
            let mut ok = true;
            if let Some(g) = golden {
                let report = glint::check::golden(&engine, &g)?;
                println!("golden: {}  (judged on (a) exact integer sums, (b) the quantizer and the prompt length)", if report.passed { "PASS" } else { "FAIL" });
                ok &= report.passed;
            }
            if let Some(r) = requests {
                let hold = glint::check::Tolerance::for_float_bits(engine.device.caps()?.float_bits).with(&tolerance)?;
                ok &= glint::check::requests(&engine, &r, expect.as_deref(), out.as_deref(), sample, hold)?;
            }
            Ok(ok)
        }
        Command::Tokens { release, family, requests, expect, out } => {
            let text = family::find(&family)?.text(&Source { manifest: None, release: &release.release }, release.max_tokens)?;
            glint::check::tokens(text.as_ref(), &requests, expect.as_deref(), out.as_deref())
        }
        Command::Backend { backend, backend_dir, backend_opt } => {
            let dev = open(&backend, backend_dir.as_ref(), &backend_opt)?;
            let c = dev.caps()?;
            println!("backend:          {}", dev.name());
            println!("device:           {}", c.device_name);
            println!("float precision:  {} bits", c.float_bits);
            for p in &c.precisions {
                println!("native pair:      {}-bit weights x {}-bit activations, relative rate {}", p.weight_bits, p.activation_bits, p.relative_rate);
            }
            println!("preferred level:  {}", ["?", "stages", "blocks", "graph"][c.preferred_level.min(3) as usize]);
            println!("preferred build:  {}", if c.preferred_build.is_empty() { "(none)" } else { &c.preferred_build });
            println!("levels:           stages {}  blocks {}  graph {}", c.flags & backend::CAP_STAGES != 0, c.flags & backend::CAP_BLOCKS != 0, c.flags & backend::CAP_WHOLE_FORWARD != 0);
            println!("max rows:         {}", if c.max_rows == 0 { "unknown".to_string() } else { c.max_rows.to_string() });
            println!("memory:           {} MiB free of {} MiB", c.memory_free >> 20, c.memory_total >> 20);
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("gds: {e:#}");
            ExitCode::from(2)
        }
    }
}
