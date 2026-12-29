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
    /// Longest input, in tokens (picture tokens included); a longer request gets HTTP 400
    #[arg(long, default_value_t = 32768)]
    max_tokens: usize,
    #[command(flatten)]
    media: Media,
}

/// What a request may carry as media. Pictures come inline (data URLs,
/// base64); gds never fetches a URL.
#[derive(Args)]
struct Media {
    /// Folder that {"path": ...} media items are read from. Without it, paths are refused
    #[arg(long)]
    media_dir: Option<PathBuf>,
    /// Most media items in one request (a video counts once, a spoken question too)
    #[arg(long, default_value_t = 8)]
    max_media: usize,
    /// Most frames in one video
    #[arg(long, default_value_t = 64)]
    max_frames: usize,
    /// Largest picture, in encoded bytes
    #[arg(long, default_value_t = 16 << 20)]
    max_media_bytes: usize,
    /// Largest picture or video frame, in decoded pixels (width x height)
    #[arg(long, default_value_t = 40_000_000)]
    max_image_pixels: usize,
    /// The ffmpeg program (ffprobe beside it), run as a separate process to decode video files and compressed audio. Without it, a video is taken as its frames only and audio as WAV
    #[arg(long)]
    ffmpeg: Option<PathBuf>,
    /// Largest video file, in bytes
    #[arg(long, default_value_t = 32 << 20)]
    max_video_bytes: usize,
    /// Longest video file, in seconds
    #[arg(long, default_value_t = 300.0)]
    max_video_seconds: f64,
    /// Longest one decode of a video or audio file may take, in seconds
    #[arg(long, default_value_t = 60.0)]
    video_timeout: f64,
    /// Largest audio clip, in bytes
    #[arg(long, default_value_t = 32 << 20)]
    max_audio_bytes: usize,
    /// Longest audio clip, in seconds
    #[arg(long, default_value_t = 300.0)]
    max_audio_seconds: f64,
}

impl Media {
    fn limits(&self) -> glint::media::Limits {
        glint::media::Limits {
            max_items: self.max_media,
            max_frames: self.max_frames,
            max_bytes: self.max_media_bytes,
            max_pixels: self.max_image_pixels,
            look: Default::default(),
            dir: self.media_dir.clone(),
            files: self.ffmpeg.clone().map(|ffmpeg| glint::media::clip::Files {
                ffmpeg,
                max_bytes: self.max_video_bytes,
                max_seconds: self.max_video_seconds,
                timeout: self.video_timeout,
            }),
            max_audio_bytes: self.max_audio_bytes,
            max_audio_seconds: self.max_audio_seconds,
            pictures: Ok(()),
            audio: Ok(()),
        }
    }
}

#[derive(Args)]
struct Load {
    /// A d1q model file. Give several (builds for different hardware) and the one that suits the device is served
    #[arg(long, required = true)]
    model: Vec<PathBuf>,
    #[command(flatten)]
    release: Release,
    /// Device backend: a name (libglint_<name>.so is looked up, .dylib on macOS) or a path to the library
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
    /// The model's vision section, when the model file has none (calib/vision_pack.py writes it). Without one, pictures and video are refused
    #[arg(long)]
    vision: Option<PathBuf>,
    /// The model's audio section, likewise (calib/audio_pack.py writes it). Without one, audio is refused
    #[arg(long)]
    audio: Option<PathBuf>,
    /// Most rows of one device pass that several waiting requests (or the requests of a batch) share, where the family runs them together; 0 runs every request alone. Default: 4096 on the backends such passes are proven on (cpu, sycl, cuda), 0 on the others
    #[arg(long)]
    join_rows: Option<usize>,
    /// Most tokens of other waiting requests that a request takes along when its turn comes
    #[arg(long, default_value_t = glint::engine::Join::default().tokens)]
    join_tokens: usize,
    /// Most rows a request may be longer in a shared pass than alone (its state again for each question after the first); one with more runs alone
    #[arg(long, default_value_t = glint::engine::Join::default().repeat)]
    join_repeat: usize,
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
    /// Compare the features of each request's pictures, video and audio with the release's float model
    Vision {
        #[command(flatten)]
        load: Load,
        #[arg(long)]
        requests: PathBuf,
        /// Reference features (calib/vision_ref.py): its .safetensors
        #[arg(long)]
        expect: PathBuf,
        /// Largest relative error of a request's features
        #[arg(long, default_value_t = 1e-3)]
        tolerance: f64,
        /// Write the features computed here, and each clip's mel frames, to this .safetensors
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// The same for a vision file by itself: no model is loaded, only the family's processor and the tower
    Tower {
        #[command(flatten)]
        release: Release,
        /// The model family whose processor is run
        #[arg(long)]
        family: String,
        #[arg(long)]
        vision: PathBuf,
        /// Device backend, as for the other commands
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long)]
        backend_dir: Option<PathBuf>,
        #[arg(long, default_value = "")]
        backend_opt: String,
        #[arg(long)]
        requests: PathBuf,
        /// Reference features (calib/qwen35_media_ref.py): its .safetensors
        #[arg(long)]
        expect: PathBuf,
        /// Largest relative error of a request's features
        #[arg(long, default_value_t = 1e-3)]
        tolerance: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare each request's tokens, pixel tensors and mel frames with the release's own processor
    Media {
        #[command(flatten)]
        release: Release,
        /// The model family whose processor is run
        #[arg(long, default_value = "d1")]
        family: String,
        #[arg(long)]
        requests: PathBuf,
        /// Reference dump to compare with (calib/media_ref.py): its .jsonl
        #[arg(long)]
        expect: PathBuf,
        /// The reference dump's pixel tensors (.safetensors)
        #[arg(long)]
        expect_pixels: PathBuf,
        /// Largest difference a pixel value may show, in 8-bit levels, for pictures stored lossy (JPEG); lossless pictures must be equal
        #[arg(long, default_value_t = 0.0)]
        lossy_levels: f64,
        /// Largest difference a mel value may show, of a scale where 1 is a factor of 10,000 in power
        #[arg(long, default_value_t = 1e-3)]
        mel_tolerance: f64,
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
            vision: l.vision.as_deref(),
            audio: l.audio.as_deref(),
            media: l.release.media.limits(),
            join: glint::engine::Join { tokens: l.join_tokens, rows: l.join_rows.unwrap_or(if glint::engine::Join::PROVEN.contains(&dev.name().to_string().as_str()) { glint::engine::Join::default().rows } else { 0 }), repeat: l.join_repeat },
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
                println!("golden: {}  (judged on (a) every GEMM: exact integer sums, float outputs within a tolerance, (b) the quantizer and the prompt length)", if report.passed { "PASS" } else { "FAIL" });
                ok &= report.passed;
            }
            if let Some(r) = requests {
                let hold = engine.family.answer_holds(engine.device.caps()?.float_bits).with(&tolerance)?;
                if tolerance.is_empty() {
                    println!("answers: held to what two correct runs of the {} family's files may differ by: is the backend right? How close a file must be to float32 is its model's own (docs/results, `limits`)", engine.family.name());
                }
                ok &= glint::check::requests(&engine, &r, expect.as_deref(), out.as_deref(), sample, hold)?;
            }
            Ok(ok)
        }
        Command::Tokens { release, family, requests, expect, out } => {
            let mut text = family::find(&family)?.text(&Source { manifest: None, release: &release.release, vision: None, audio: None }, release.max_tokens)?;
            text.media(release.media.limits());
            glint::check::tokens(text.as_ref(), &requests, expect.as_deref(), out.as_deref())
        }
        Command::Vision { load: l, requests, expect, tolerance, out } => {
            let engine = load(&l)?;
            let model = engine.model.lock().unwrap_or_else(|p| p.into_inner());
            glint::check::vision(engine.text.as_ref(), &|p| model.vision_features(p, None), &requests, &expect, out.as_deref(), tolerance)
        }
        Command::Tower { release, family, vision, backend, backend_dir, backend_opt, requests, expect, tolerance, out } => {
            let dev = open(&backend, backend_dir.as_ref(), &backend_opt)?;
            let mut text = family::find(&family)?.text(&Source { manifest: None, release: &release.release, vision: None, audio: None }, release.max_tokens)?;
            text.media(release.media.limits());
            let see: Box<dyn Fn(&glint::family::Prepared) -> Result<Option<(usize, usize, Vec<f32>)>>> = if family == "lfm2" {
                let tower = glint::family::lfm2::tower::Tower::open(&dev, &vision)?;
                Box::new(move |p| tower.features(p.visuals.iter().flat_map(|v| &v.frames), None).and_then(|f| Ok(Some((f.rows, f.cols, f.read(0, f.rows)?)))))
            } else {
                let sight = glint::family::qwen35::media::Sight::open(&dev, &vision)?;
                Box::new(move |p| sight.values(p, None))
            };
            glint::check::vision(text.as_ref(), &*see, &requests, &expect, out.as_deref(), tolerance)
        }
        Command::Media { release, family, requests, expect, expect_pixels, lossy_levels, mel_tolerance } => {
            let mut text = family::find(&family)?.text(&Source { manifest: None, release: &release.release, vision: None, audio: None }, release.max_tokens)?;
            text.media(release.media.limits());
            glint::check::media(text.as_ref(), &requests, &expect, &expect_pixels, lossy_levels, mel_tolerance)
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
            for f in &c.floats {
                println!(
                    "float format:     {} weights x {} activations, {}, {} bits per weight on the device, relative rate {}",
                    f.format.name(),
                    backend::codes_name(f.activation),
                    if f.native != 0 { "by a matrix instruction for 8-bit or 4-bit floats" } else { "multiplied as a wider float" },
                    f.weight_bits,
                    if f.relative_rate > 0.0 { f.relative_rate.to_string() } else { "not measured".into() }
                );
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
