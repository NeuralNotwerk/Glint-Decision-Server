//! One loaded model behind the decision API: request JSON in, answer JSON out.
//! Nothing here is about any one model: the family named by the model file
//! builds the prompt, the graph and the read-out.

pub use crate::contract::Refusal;
use crate::backend::Device;
use crate::d1q::{Manifest, SafeTensors};
use crate::family::{self, Family, Loaded, Prepared, Source, Text};
use crate::model::{Cancelled, Level, Trace};
use crate::readout::answer;
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

pub struct Engine {
    pub family: &'static dyn Family,
    pub text: Box<dyn Text>,
    /// The device runs one request at a time.
    pub model: Mutex<Box<dyn Loaded>>,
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
    /// What requests may carry as media (count, size, the folder paths are read from).
    pub media: crate::media::Limits,
}

impl Engine {
    pub fn load(dev: &Device, o: &Options) -> Result<Engine> {
        let caps = dev.caps()?;
        let (model_file, why) = crate::model::choose(o.model_files, &caps, dev.name())?;
        eprintln!("gds: model {} ({why})", model_file.display());
        let st = SafeTensors::open(&model_file)?;
        let manifest = Manifest::from_file(&st)?;
        let family = family::of(&manifest, o.family).with_context(|| model_file.display().to_string())?;
        let src = Source { manifest: Some(&manifest), release: o.release };
        let mut text = family.text(&src, o.max_tokens)?;
        let model = family.load(dev, &st, &src, o.level).with_context(|| format!("loading {}", model_file.display()))?;
        if caps.max_rows > 0 {
            text.limit_tokens(caps.max_rows as usize);
        }
        text.media(model.takes_media().map(|()| o.media.clone()));
        let model_name = o.model_name.clone().or_else(|| manifest.model.clone()).unwrap_or_else(|| {
            let stem = model_file.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            stem.trim_end_matches(".safetensors").to_string()
        });
        Ok(Engine { family, text, model: Mutex::new(model), manifest, model_file, model_name, device: dev.clone() })
    }

    /// Run a prepared request on the device and shape the response.
    pub fn run(&self, prep: &Prepared, cancel: Option<&AtomicBool>, trace: Option<Trace>) -> Result<Value, Refusal> {
        let model = self.model.lock().unwrap_or_else(|p| p.into_inner());
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(Refusal::Cancelled); // the caller left while this waited for the device
        }
        let probabilities = model.probabilities(prep, cancel, trace).map_err(|e| {
            if e.downcast_ref::<Cancelled>().is_some() {
                Refusal::Cancelled
            } else {
                Refusal::Failed(e)
            }
        })?;
        let mut answers = Map::new();
        for ((name, q), p) in prep.questions.iter().zip(&probabilities) {
            answers.insert(name.clone(), answer(q, p));
        }
        Ok(json!({
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": prep.input_tokens, "output_tokens": 0},
        }))
    }

    /// Validate, run and answer one request body.
    pub fn decide(&self, body: &Value, cancel: Option<&AtomicBool>) -> Result<Value, Refusal> {
        let prep = self.text.prepare(body)?;
        self.run(&prep, cancel, None)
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
        // the phrase nkb's client recognises an over-long input by
        assert!(b.to_string().contains("exceeds the available context size"));
        assert_eq!(Refusal::Failed(anyhow!("x")).status(), 500);
    }
}
