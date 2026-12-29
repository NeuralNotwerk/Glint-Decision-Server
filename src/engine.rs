//! One loaded model behind the decision API: request JSON in, answer JSON out.
//! Nothing here is about any one model: the family named by the model file
//! builds the prompt, the graph and the read-out.

pub use crate::contract::Refusal;
use crate::backend::Device;
use crate::d1q::{Manifest, SafeTensors};
use crate::family::{self, Family, Loaded, Prepared, Source, Text};
use crate::model::{Cancelled, Level, Trace};
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

pub struct Engine {
    pub family: &'static dyn Family,
    pub text: Box<dyn Text>,
    /// The device runs one thing at a time.
    pub model: Mutex<Box<dyn Loaded>>,
    /// Requests waiting for it. Whoever gets the device next takes the others along where the family can (`Text::join`,
    /// `Loaded::together`).
    waiting: Mutex<Vec<Arc<Waiting>>>,
    /// Whether the family on this backend runs requests together at all.
    together: bool,
    pub join: Join,
    /// Since the start: runs that several requests shared, and the requests answered by them.
    shared: [std::sync::atomic::AtomicU64; 2],
    pub manifest: Manifest,
    pub model_file: PathBuf,
    pub model_name: String,
    pub device: Device,
}

/// What to load and how.
pub struct Options<'a> {
    /// d1q files; the one that suits the device is served (`model::choose`).
    /// A file may be calibrated for one backend family, and nothing here
    /// assumes one file fits every device.
    pub model_files: &'a [PathBuf],
    pub release: &'a Path,
    pub max_tokens: usize,
    /// The name reported in responses; else the manifest's `model`, else the file's name.
    pub model_name: Option<String>,
    /// The family of a file whose manifest predates the field.
    pub family: Option<&'a str>,
    pub level: Option<Level>,
    /// The vision section, when it is a file of its own.
    pub vision: Option<&'a Path>,
    /// The audio section, likewise.
    pub audio: Option<&'a Path>,
    /// What requests may carry as media (count, size, the folder paths are read from).
    pub media: crate::media::Limits,
    pub join: Join,
}

/// How far requests are run together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Join {
    /// Most tokens of other requests that a request takes along from the queue: they all wait for the last of them.
    pub tokens: usize,
    /// Most rows of one device pass that several requests share (`Loaded::together`): what bounds the pass's memory. A
    /// request with more runs alone, as ever. 0: such passes are off, and only a family whose `Text::join` packs
    /// requests itself runs them together.
    pub rows: usize,
    /// Most rows a request may be longer in such a pass than alone (`Text::repeated`: its state again for each question
    /// after the first); one with more runs alone. Sharing saves a request the device's fixed cost and costs these
    /// rows: batches of 8 broke even at about 96 such rows on an RTX 4090 and 128 on an Arc Pro B50 (a 2B trunk).
    pub repeat: usize,
}

impl Join {
    /// The backends on which chains sharing a pass are proven to answer as alone (`tests/qwen35_graph.rs` with
    /// GLINT_TEST_EXACT=1, and whole models): where the server shares passes without being asked. The others have the
    /// operations, and `--join-rows` turns it on there.
    pub const PROVEN: [&'static str; 3] = ["cpu", "sycl", "cuda"];
}

impl Default for Join {
    /// A pass of 4,096 rows took 230 MiB of request memory beside the weights for a trunk 1,024 wide (measured on an
    /// RTX 4090); by width that is about 0.6 GiB for the widest trunk here, 2,560.
    fn default() -> Join {
        Join { tokens: 1024, rows: 4096, repeat: 64 }
    }
}

/// A request in the queue: another one's turn may answer it.
struct Waiting {
    prep: Prepared,
    probabilities: Mutex<Option<Vec<Vec<f64>>>>,
    /// Set when its caller has gone: nobody takes it along then.
    gone: Option<Arc<AtomicBool>>,
}

fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn refusal(e: anyhow::Error) -> Refusal {
    if e.downcast_ref::<Cancelled>().is_some() {
        Refusal::Cancelled
    } else {
        Refusal::Failed(e)
    }
}

/// Out of the queue however its request ends.
struct Queued<'a>(&'a Engine, Arc<Waiting>);
impl Drop for Queued<'_> {
    fn drop(&mut self) {
        hold(&self.0.waiting).retain(|w| !Arc::ptr_eq(w, &self.1));
    }
}

impl Engine {
    pub fn load(dev: &Device, o: &Options) -> Result<Engine> {
        let caps = dev.caps()?;
        let (model_file, why) = crate::model::choose(o.model_files, &caps, dev.name())?;
        eprintln!("gds: model {} ({why})", model_file.display());
        let st = SafeTensors::open(&model_file)?;
        let manifest = Manifest::from_file(&st)?;
        let family = family::of(&manifest, o.family).with_context(|| model_file.display().to_string())?;
        let src = Source { manifest: Some(&manifest), release: o.release, vision: o.vision, audio: o.audio };
        let mut text = family.text(&src, o.max_tokens)?;
        let model = family.load(dev, &st, &src, o.level).with_context(|| format!("loading {}", model_file.display()))?;
        if caps.max_rows > 0 {
            text.limit_tokens(caps.max_rows as usize);
        }
        let limits = crate::media::Limits { pictures: model.takes_media(), audio: model.takes_audio(), ..o.media.clone() };
        if let Some(files) = &o.media.files {
            files.check().map_err(|e| anyhow::anyhow!("--ffmpeg: {e}"))?;
        }
        for (what, served) in [("media", &limits.pictures), ("audio", &limits.audio)] {
            match served {
                Ok(()) => {
                    // float32 buffers where the backend has them: float16 buffers do not hold the encoders to their reference
                    let bits = if dev.features()?.flags & crate::backend::FEATURE_BUFFER_F32 != 0 { 32 } else { caps.float_bits };
                    let encoder = if what == "audio" { "audio encoder" } else { "vision tower" };
                    eprintln!("gds: {what} is served (the {encoder} runs in float{bits} on the {} backend)", dev.name())
                }
                Err(why) => eprintln!("gds: {what} is not served: {why}"),
            }
        }
        text.media(limits);
        let model_name = o.model_name.clone().or_else(|| manifest.model.clone()).unwrap_or_else(|| {
            let stem = model_file.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            stem.trim_end_matches(".safetensors").to_string()
        });
        Ok(Engine::of(family, text, model, manifest, model_file, model_name, dev.clone(), o.join))
    }

    /// An engine of parts already made (`load` makes them from files).
    #[allow(clippy::too_many_arguments)]
    pub fn of(family: &'static dyn Family, text: Box<dyn Text>, model: Box<dyn Loaded>, manifest: Manifest, model_file: PathBuf, model_name: String, device: Device, join: Join) -> Engine {
        let together = text.join(&[]).is_some() || (join.rows > 0 && model.runs_together());
        Engine { family, text, model: Mutex::new(model), waiting: Mutex::default(), together, join, shared: Default::default(), manifest, model_file, model_name, device }
    }

    /// Run a prepared request on the device and shape the response.
    pub fn run(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Value, Refusal> {
        let model = hold(&self.model);
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(Refusal::Cancelled); // the caller left while this waited for the device
        }
        let probabilities = model.probabilities(prep, cancel, trace).map_err(refusal)?;
        Ok(self.answer(prep, &probabilities))
    }

    fn answer(&self, prep: &Prepared, probabilities: &[Vec<f64>]) -> Value {
        let mut answers = Map::new();
        for ((name, q), p) in prep.questions.iter().zip(probabilities) {
            answers.insert(name.clone(), self.text.answer(q, p));
        }
        json!({
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": prep.input_tokens, "output_tokens": 0},
        })
    }

    /// Whether a request runs with others: not one with media (encoded per request), nor one that a shared pass would
    /// make much longer.
    fn shares(&self, prep: &Prepared) -> bool {
        self.together && prep.visuals.is_empty() && self.text.repeated(prep) <= self.join.repeat
    }

    /// Several requests in one run, each one's probabilities; None where the family has no such thing.
    fn joined(&self, model: &dyn Loaded, requests: &[&Prepared], cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        let done = self.joined_run(model, requests, cancel);
        if let Some(Ok(_)) = &done {
            self.shared[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.shared[1].fetch_add(requests.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        done
    }

    fn joined_run(&self, model: &dyn Loaded, requests: &[&Prepared], cancel: Option<&AtomicBool>) -> Option<Result<Vec<Vec<Vec<f64>>>>> {
        let Some(all) = self.text.join(requests) else {
            // not one `Prepared`, but perhaps one pass on the device
            let all = if self.join.rows > 0 { model.together(requests, self.join.rows, cancel)? } else { return None };
            return Some(all.and_then(|all| {
                if all.len() != requests.len() || all.iter().zip(requests).any(|(p, r)| p.len() != r.questions.len()) {
                    anyhow::bail!("requests run together came back as {} answers for {}", all.len(), requests.len());
                }
                Ok(all)
            }));
        };
        Some(model.probabilities(&all, cancel, None).map(|p| {
            let mut p = p.into_iter();
            requests.iter().map(|r| p.by_ref().take(r.questions.len()).collect()).collect()
        }))
    }

    /// `run` through the queue: answered by another request's turn, or taking along those that wait.
    fn run_queued(&self, prep: Prepared, cancel: Option<&AtomicBool>, gone: Option<Arc<AtomicBool>>) -> Result<Value, Refusal> {
        if !self.shares(&prep) {
            return self.run(&prep, cancel, None);
        }
        let me = Queued(self, Arc::new(Waiting { prep, probabilities: Mutex::new(None), gone }));
        hold(&self.waiting).push(me.1.clone());
        let model = hold(&self.model);
        if let Some(p) = hold(&me.1.probabilities).take() {
            return Ok(self.answer(&me.1.prep, &p));
        }
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(Refusal::Cancelled);
        }
        let mut tokens = 0;
        let mut others = hold(&self.waiting).clone();
        others.retain(|w| {
            let waits = w.gone.as_ref().is_none_or(|g| !g.load(std::sync::atomic::Ordering::Relaxed));
            let fits = !Arc::ptr_eq(w, &me.1) && waits && hold(&w.probabilities).is_none() && tokens + w.prep.input_tokens <= self.join.tokens;
            tokens += if fits { w.prep.input_tokens } else { 0 };
            fits
        });
        if !others.is_empty() {
            let requests: Vec<&Prepared> = std::iter::once(&me.1).chain(&others).map(|w| &w.prep).collect();
            // not to be cancelled by one of them; if it fails, everyone runs alone and gets an error of their own
            if let Some(Ok(all)) = self.joined(&**model, &requests, None) {
                let mut all = all.into_iter();
                let mine = all.next().unwrap_or_default();
                for (w, p) in others.iter().zip(all) {
                    *hold(&w.probabilities) = Some(p);
                }
                return Ok(self.answer(&me.1.prep, &mine));
            }
        }
        let p = model.probabilities(&me.1.prep, cancel, None).map_err(refusal)?;
        Ok(self.answer(&me.1.prep, &p))
    }

    /// Most requests one batch call may hold.
    pub const MAX_BATCH: usize = 64;

    /// `POST /v1/systemone/batch`: `{"requests": [<a systemone body>, ...]}`.
    /// Each is validated, run and answered on its own, in order; one that is
    /// refused has its error object in its place and the others still run.
    pub fn batch(&self, body: &Value, cancel: Option<&AtomicBool>) -> Result<Value, Refusal> {
        let Some(requests) = body.get("requests").and_then(Value::as_array).filter(|a| !a.is_empty()) else {
            return Err(Refusal::Invalid("\"requests\" must be a non-empty list of request bodies".into()));
        };
        if requests.len() > Self::MAX_BATCH {
            return Err(Refusal::Invalid(format!("{} requests; a batch holds at most {}", requests.len(), Self::MAX_BATCH)));
        }
        let prepared: Vec<Result<Prepared, Refusal>> = requests.iter().map(|r| self.text.prepare(r)).collect();
        let shares = |p: &Prepared| self.shares(p);
        let good: Vec<&Prepared> = prepared.iter().filter_map(|p| p.as_ref().ok()).filter(|p| shares(p)).collect();
        let together = if good.len() > 1 { self.joined(&**hold(&self.model), &good, cancel) } else { None };
        let mut together = match together {
            Some(Ok(p)) => Some(p.into_iter()),
            Some(Err(e)) if e.downcast_ref::<Cancelled>().is_some() => return Err(Refusal::Cancelled),
            _ => None, // no such thing here, or it failed: one at a time, each with an error of its own
        };
        let mut responses = Vec::with_capacity(requests.len());
        let (mut input_tokens, mut refused) = (0u64, 0usize);
        for p in prepared {
            let answered = p.and_then(|p| match together.as_mut().filter(|_| shares(&p)).and_then(Iterator::next) {
                Some(done) => Ok(self.answer(&p, &done)),
                None => self.run(&p, cancel, None),
            });
            match answered {
                Ok(mut v) => {
                    input_tokens += v["usage"]["input_tokens"].as_u64().unwrap_or(0);
                    if let Some(o) = v.as_object_mut() {
                        o.shift_remove("model");
                    }
                    responses.push(v);
                }
                Err(Refusal::Cancelled) => return Err(Refusal::Cancelled),
                Err(e) => {
                    if let Refusal::Failed(err) = &e {
                        eprintln!("gds: batch request failed: {err:#}");
                    }
                    refused += 1;
                    responses.push(e.body());
                }
            }
        }
        Ok(json!({
            "model": self.model_name,
            "responses": responses,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0, "requests": requests.len(), "refused": refused},
        }))
    }

    /// `POST /v1/tokens`: what a request would cost, without running the
    /// model: its tokens (media included), its forward passes, and each
    /// media item as the model's processor sized it. The request is
    /// validated exactly as `/v1/systemone` validates it.
    pub fn tokens(&self, body: &Value) -> Result<Value, Refusal> {
        let prep = self.text.prepare(body)?;
        let media: Vec<Value> = prep
            .visuals
            .iter()
            .map(|v| match &v.mel {
                Some(mel) => json!({
                    "type": v.kind.name(),
                    "frames": mel.frames,
                    "tokens": v.tokens,
                    "question": v.question.map(|q| prep.questions[q].0.as_str()),
                }),
                None => json!({
                    "type": v.kind.name(),
                    "frames": v.frames.len(),
                    "patch_grid": v.frames.first().map(|f| json!([f.grid_h, f.grid_w])),
                }),
            })
            .collect();
        Ok(json!({
            "model": self.model_name,
            "input_tokens": prep.input_tokens,
            "max_tokens": self.text.max_tokens(),
            "passes": prep.sequences.iter().map(|s| json!({"tokens": s.ids.len(), "questions": s.slots.len()})).collect::<Vec<_>>(),
            "questions": prep.questions.len(),
            "media": media,
        }))
    }

    /// `GET /v1/capabilities`: what this server, with this model on this
    /// device, takes and answers.
    pub fn capabilities(&self) -> Value {
        let mut out = json!({
            "model": self.model_name,
            "family": self.family.name(),
            "backend": self.device.name(),
            "together": {
                "runs": self.shared[0].load(std::sync::atomic::Ordering::Relaxed),
                "requests": self.shared[1].load(std::sync::atomic::Ordering::Relaxed),
                "join_rows": self.join.rows, "join_tokens": self.join.tokens, "join_repeat": self.join.repeat,
            },
        });
        if let (Some(o), Value::Object(c)) = (out.as_object_mut(), self.text.capabilities()) {
            o.extend(c);
            o.insert(
                "endpoints".into(),
                json!({
                    "POST /v1/systemone": "one request: a state, its media, named questions",
                    "POST /v1/systemone/batch": format!("{{\"requests\": [...]}}, at most {}, answered in order", Self::MAX_BATCH),
                    "POST /v1/tokens": "a request's token count and media sizes, without running the model",
                    "GET /v1/capabilities": "this object",
                    "GET /v1/models": "the model's name",
                    "GET /health": "liveness",
                }),
            );
        }
        out
    }

    /// Validate, run and answer one request body.
    pub fn decide(&self, body: &Value, cancel: Option<&AtomicBool>) -> Result<Value, Refusal> {
        let prep = self.text.prepare(body)?;
        self.run_queued(prep, cancel, None)
    }

    /// `decide` for a caller that may leave while its request waits (`gone` is set then): another request's turn does
    /// not take it along after that.
    pub fn decide_while(&self, body: &Value, gone: &Arc<AtomicBool>) -> Result<Value, Refusal> {
        let prep = self.text.prepare(body)?;
        self.run_queued(prep, Some(gone), Some(gone.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;

    #[test]
    fn refusals_have_the_served_error_shape() {
        let r = Refusal::Invalid("\"questions\" must be a non-empty object".into());
        assert_eq!(r.status(), 400);
        assert_eq!(r.body().to_string(), r#"{"error":{"code":400,"message":"\"questions\" must be a non-empty object","type":"invalid_request_error"}}"#);
        let r = Refusal::TooLong { tokens: 40000, limit: 32768 };
        assert_eq!(r.status(), 400);
        let b = r.body();
        assert_eq!(b["error"]["type"], "exceed_context_size_error");
        assert_eq!((b["error"]["n_prompt_tokens"].as_u64(), b["error"]["n_ctx"].as_u64()), (Some(40000), Some(32768)));
        // the phrase clients recognise an over-long input by
        assert!(b.to_string().contains("exceeds the available context size"));
        assert_eq!(Refusal::Failed(anyhow!("x")).status(), 500);
    }
}
