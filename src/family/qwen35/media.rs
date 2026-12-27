//! Pictures and video for the families on this trunk: the text side
//! ([`Reader`]: a request's media through the processor, and its markup as
//! tokens) and the model side ([`Sight`]: the tower's features and where they
//! go in a sequence). What a family adds is where its prompt puts the markup
//! and the bounds its release sets.
//!
//! The tower comes from a file of its own (`--vision`, `calib/vision_pack.py`)
//! or from a section of the model file. The section says which release it was
//! packed for, and any other model refuses it: these releases' towers have the
//! same names and shapes, and some have different weights.

use super::graph::{media_needs, Placed, Run};
use super::tokenizer::{Encode, Tokenizer};
use super::tower::{Tower, TowerSpec};
use crate::backend::{Buffer, Device};
use crate::contract::Refusal;
use crate::d1q::SafeTensors;
use crate::family::load::{buffer, section};
use crate::family::vision::{Bounds, Mark, Processor};
use crate::family::{Frame, Kind, Prepared, Sequence, Source, Visual};
use crate::media::decode::Look;
use crate::media::{self, Limits};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::sync::atomic::AtomicBool;

pub const IMAGE: &str = "<|image_pad|>";
pub const VIDEO: &str = "<|video_pad|>";

/// The text side.
pub struct Reader {
    pub processor: Processor,
    /// The release reads video too.
    video: bool,
    /// The most pictures the release takes a request, when it says.
    pictures: Option<usize>,
    pub limits: Limits,
    /// Most rows the device takes in one call: a frame's patches.
    max_rows: usize,
    /// How the release opens a picture.
    look: Look,
}

/// A media item as the tower takes it, and its markup as tokens.
pub struct Seen {
    pub visual: Visual,
    pub ids: Vec<u32>,
}

impl Reader {
    pub fn new(tok: &Tokenizer, bounds: Bounds, video: bool, pictures: Option<usize>) -> Result<Reader> {
        let id = |t: &str| tok.token_id(t).ok_or_else(|| anyhow!("the tokenizer has no {t:?}, which stands for a picture"));
        let off = || Err("media is not enabled on this server".to_string());
        Ok(Reader {
            processor: Processor::qwen35(bounds, id(IMAGE)?, id(VIDEO)?),
            video,
            pictures,
            limits: Limits { pictures: off(), audio: off(), ..Limits::default() },
            max_rows: usize::MAX,
            look: Look::default(),
        })
    }

    pub fn opened(self, look: Look) -> Reader {
        Reader { look, ..self }
    }

    pub fn limit_rows(&mut self, n: usize) {
        self.max_rows = self.max_rows.min(n);
    }

    pub fn set(&mut self, limits: Limits) {
        self.limits = Limits { look: self.look, ..limits };
    }

    /// A request's pictures, then its videos: these releases take the two as lists and show them in that order.
    pub fn read(&self, tok: &Tokenizer, body: &Map<String, Value>) -> Result<Vec<Seen>, Refusal> {
        if !media::present(body) {
            return Ok(Vec::new());
        }
        let mut items = media::parse(body, &self.limits)?;
        let is_image = |i: &media::Item| matches!(i, media::Item::Image(_));
        if !self.video && !items.iter().all(is_image) {
            return Err(Refusal::Invalid("this model reads pictures, not video".into()));
        }
        if let Some(most) = self.pictures.filter(|n| items.len() > *n) {
            return Err(Refusal::Invalid(format!("{} pictures; this model takes at most {most} a request", items.len())));
        }
        items.sort_by_key(|i| !is_image(i));
        items.iter().enumerate().map(|(i, item)| self.see(tok, item).map_err(|e| match e {
            Refusal::Invalid(m) => Refusal::Invalid(format!("media[{i}]: {m}")),
            other => other,
        })).collect()
    }

    /// One item through the processor.
    pub fn see(&self, tok: &Tokenizer, item: &media::Item) -> Result<Seen, Refusal> {
        let (visual, marks) = self.processor.item(item, self.limits.max_frames).map_err(Refusal::Invalid)?;
        self.fits(&visual)?;
        Ok(Seen { visual, ids: ids(tok, &marks).map_err(Refusal::Failed)? })
    }

    /// Refuses a request with media whose text spells out a placeholder token that its tokenizer reads as one: it would
    /// be taken for a picture's.
    pub fn only_ours(&self, sequences: &[Sequence], visuals: &[Visual]) -> Result<(), Refusal> {
        let ours: usize = visuals.iter().map(|v| v.tokens).sum();
        let holds = |s: &Sequence| s.ids.iter().filter(|i| [self.processor.image_token_id, self.processor.video_token_id].contains(i)).count();
        if ours > 0 && sequences.iter().any(|s| holds(s) != ours) {
            return Err(Refusal::Invalid(format!("the state or a question contains a literal {IMAGE} or {VIDEO}, which stand for the request's media")));
        }
        Ok(())
    }

    pub fn fits(&self, v: &Visual) -> Result<(), Refusal> {
        match v.frames.iter().map(|f| f.grid_h * f.grid_w).max().filter(|n| *n > self.max_rows) {
            Some(most) => Err(Refusal::Invalid(format!(
                "a picture or frame of {most} patches after the model's resize; this device takes at most {} rows in one call (send a smaller picture)",
                self.max_rows
            ))),
            None => Ok(()),
        }
    }

    /// The media part of `GET /v1/capabilities`.
    pub fn capabilities(&self) -> Value {
        let l = &self.limits;
        if let Err(why) = &l.pictures {
            return json!({"served": false, "why": why});
        }
        let mut forms = vec!["data URL", "base64"];
        if l.dir.is_some() {
            forms.push("path under the media folder");
        }
        let mut out = json!({
            "served": true, "kinds": ["image"], "forms": forms, "max_items": self.pictures.map_or(l.max_items, |n| n.min(l.max_items)),
            "max_bytes": l.max_bytes, "max_pixels": l.max_pixels, "pictures": ["PNG", "JPEG"], "video": false, "audio": false,
        });
        if self.video {
            out["kinds"] = json!(["image", "video"]);
            out["max_frames"] = l.max_frames.into();
            out["video"] = match &l.files {
                Some(f) => json!({
                    "forms": ["frames with fps", "a video file"], "containers": ["MP4 / MOV", "WebM / Matroska"], "codecs": media::clip::CODECS,
                    "max_bytes": f.max_bytes, "max_seconds": f.max_seconds,
                }),
                None => json!({"forms": ["frames with fps"]}),
            };
        }
        out
    }
}

/// Markup as tokens.
pub fn ids(tok: &Tokenizer, marks: &[Mark]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for m in marks {
        match m {
            Mark::Token(t, n) => out.extend(std::iter::repeat_n(tok.token_id(t).ok_or_else(|| anyhow!("the tokenizer has no {t:?}"))?, *n)),
            Mark::Text(t) => out.extend(tok.encode(t)?),
        }
    }
    Ok(out)
}

/// The items' tokens one after another, and the items.
pub fn split(seen: Vec<Seen>) -> (Vec<u32>, Vec<Visual>) {
    let ids = seen.iter().flat_map(|s| s.ids.iter().copied()).collect();
    (ids, seen.into_iter().map(|s| s.visual).collect())
}

/// The model side.
pub struct Sight {
    /// The tower, or why pictures are not served.
    tower: Result<Tower, String>,
    placeholders: [u32; 2],
}

/// The section of a file's manifest that describes its tower, with the file's `vision_config` under `config`.
fn described(st: &SafeTensors) -> Result<Value> {
    let raw = st.metadata.get("manifest").ok_or_else(|| anyhow!("the file has no manifest"))?;
    let manifest: Value = serde_json::from_str(raw)?;
    Ok(manifest["vision"].clone())
}

/// Whether a file carries a vision section.
fn has_section(st: &SafeTensors) -> bool {
    st.entries.keys().any(|k| k.starts_with("vision."))
}

/// A vision file names the release it serves; any other model's is refused.
fn same_release(section: &Value, src: &Source) -> Result<()> {
    let (Some(of), Some(model)) = (section["for"].as_str(), src.manifest.map(|m| m.source.as_str()).filter(|s| !s.is_empty())) else {
        bail!("the vision file does not say which release it is for, or the model file does not say which it is of: they cannot be told to belong together");
    };
    if of != model {
        bail!("the vision file is for `{of}`; the model served is `{model}`");
    }
    Ok(())
}

/// The tower of a file's vision section, and the placeholder tokens it names.
fn tower(dev: &Device, st: &SafeTensors) -> Result<(Tower, [u32; 2])> {
    let about = described(st)?;
    let id = |key: &str| about[key].as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("the vision section does not name its {key}"));
    let ids = [id("image_token_id")?, id("video_token_id")?];
    Ok((Tower::load(dev, st, TowerSpec::from_config(&about["config"])?)?, ids))
}

impl Sight {
    /// A vision file's tower by itself, without the model it is for.
    pub fn open(dev: &Device, path: &std::path::Path) -> Result<Sight> {
        let st = SafeTensors::open(path)?;
        let (tower, placeholders) = tower(dev, &st)?;
        Ok(Sight { tower: Ok(tower), placeholders })
    }

    /// `width`: the trunk's. A vision file that is not this model's stops the start; a backend that lacks an operation
    /// serves text and says why it refuses pictures.
    pub fn load(dev: &Device, file: &SafeTensors, src: &Source, width: usize) -> Result<Sight> {
        let mut placeholders = [u32::MAX; 2];
        let belongs = |st: &SafeTensors| -> Result<()> { same_release(&described(st)?, src) };
        let tower = section(file, src.vision, "vision", has_section, belongs, |st| {
            dev.require(&media_needs(), "a prompt with pictures")?;
            let (tower, ids) = tower(dev, st)?;
            if tower.spec.out != width {
                bail!("the tower gives {} values a token and the trunk takes {width}", tower.spec.out);
            }
            placeholders = ids;
            Ok(tower)
        })?;
        Ok(Sight { tower, placeholders })
    }

    pub fn takes_media(&self) -> Result<(), String> {
        self.tower.as_ref().map(|_| ()).map_err(String::clone)
    }

    /// The features of a request's media, once for all its sequences; None for a request without any.
    pub fn features(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<Buffer>> {
        self.see(&prep.visuals, cancel)
    }

    /// The same for some of a request's media.
    pub fn see(&self, visuals: &[Visual], cancel: Option<&AtomicBool>) -> Result<Option<Buffer>> {
        if visuals.is_empty() {
            return Ok(None);
        }
        let tower = self.tower.as_ref().map_err(|why| anyhow!("media reached a model that does not serve it: {why}"))?;
        tower.features(visuals.iter().flat_map(|v| &v.frames), cancel).map(Some)
    }

    /// For a request some of whose media belong to one question (`Visual::question`): the media question `k` sees, in
    /// order, and their features by themselves. None when every question sees all of them.
    #[allow(clippy::type_complexity)]
    pub fn of_question(&self, features: Option<&Buffer>, visuals: &[Visual], k: usize) -> Result<Option<(Option<Buffer>, Vec<Visual>)>> {
        let (Some(all), Ok(tower)) = (features, &self.tower) else { return Ok(None) };
        let sees = |v: &Visual| v.question.is_none_or(|q| q == k);
        if visuals.iter().all(sees) {
            return Ok(None);
        }
        let (mut rows, mut own, mut at) = (Vec::new(), Vec::new(), 0i32);
        for v in visuals {
            let next = at + v.tokens as i32;
            if sees(v) {
                rows.extend(at..next);
                own.push(Visual { frames: v.frames.iter().map(|f| Frame { pixels: Vec::new(), ..*f }).collect(), mel: None, ..*v });
            }
            at = next;
        }
        if rows.is_empty() {
            return Ok(Some((None, own)));
        }
        let picked = buffer(&tower.dev, rows.len(), all.cols)?;
        tower.dev.gather(all, &rows, &picked)?;
        Ok(Some((Some(picked), own)))
    }

    /// `Loaded::vision_features`.
    pub fn values(&self, prep: &Prepared, cancel: Option<&AtomicBool>) -> Result<Option<(usize, usize, Vec<f32>)>> {
        self.features(prep, cancel)?.map(|f| Ok((f.rows, f.cols, f.read(0, f.rows)?))).transpose()
    }

    /// The features at their places in one sequence, which holds all of the request's media in order.
    pub fn place<'a>(&self, features: Option<&'a Buffer>, prep: &Prepared, ids: &[u32]) -> Result<Option<Placed<'a>>> {
        self.place_these(features, &prep.visuals, ids)
    }

    /// The same for the media `features` was made from.
    pub fn place_these<'a>(&self, features: Option<&'a Buffer>, visuals: &[Visual], ids: &[u32]) -> Result<Option<Placed<'a>>> {
        features.map(|features| Ok(Placed { features, runs: runs(self.placeholders, visuals, ids)? })).transpose()
    }
}

/// Where each frame's placeholder tokens (a picture's, a video's) stand in a sequence.
fn runs(placeholders: [u32; 2], visuals: &[Visual], ids: &[u32]) -> Result<Vec<Run>> {
    let mut runs = Vec::new();
    let mut i = 0;
    for v in visuals {
        let id = placeholders[usize::from(v.kind == Kind::Video)];
        for f in &v.frames {
            let (height, width) = (f.grid_h / 2, f.grid_w / 2);
            while i < ids.len() && !placeholders.contains(&ids[i]) {
                i += 1;
            }
            let end = i + height * width;
            if end > ids.len() || ids[i..end].iter().any(|t| *t != id) {
                bail!("a {} x {} frame has no {} placeholder tokens from {i} on", f.grid_h, f.grid_w, height * width);
            }
            runs.push(Run { at: i, height, width });
            i = end;
        }
    }
    if ids[i..].iter().any(|t| placeholders.contains(t)) {
        bail!("a placeholder token past the request's last picture");
    }
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::Frame;

    #[test]
    fn features_go_where_their_placeholders_are() {
        let frame = |h, w| Frame { grid_h: h, grid_w: w, pixels: Vec::new() };
        let visual = |kind, frames: Vec<Frame>| Visual { kind, tokens: frames.iter().map(|f| f.grid_h * f.grid_w / 4).sum(), frames, mel: None, question: None };
        let seen = [visual(Kind::Image, vec![frame(2, 4)]), visual(Kind::Video, vec![frame(2, 2), frame(2, 2)])];
        let of = |ids: &[u32]| runs([7, 8], &seen, ids).map(|p| p.iter().map(|r| (r.at, r.height, r.width)).collect::<Vec<_>>());
        assert_eq!(of(&[1, 7, 7, 2, 8, 3, 8, 4]).unwrap(), [(1, 1, 2), (4, 1, 1), (6, 1, 1)]);
        for bad in [&[1, 7, 2, 8, 3, 8][..], &[7, 7, 8, 8, 8], &[7, 7, 8], &[8, 8, 7, 7]] {
            assert!(of(bad).is_err(), "{bad:?}");
        }
    }
}
