//! The picture and video processor the families share: decoded pictures and
//! video frames to what a release's own processor hands its vision tower,
//! value for value, and the placeholder markup that goes into the prompt.
//!
//! Two lines of releases use this arithmetic, which is the Qwen-VL
//! processors': LiquidAI's d1 (`from_config`: `media.py`,
//! `image_processing_lfm3_vl.py`, `video_processing_lfm3_vl.py`,
//! `processing_lfm3_vl.py`) and everything on a Qwen3.5 trunk (`qwen35`:
//! `Qwen2VLImageProcessor`, `Qwen3VLVideoProcessor`, `Qwen3VLProcessor` of
//! HF transformers), where the families differ in the pixel bounds only.
//!
//! A picture: d1's is capped at `d1_vision_max_pixels` (Pillow's bicubic); sized to
//! multiples of patch x merge within the processor's pixel bounds (torch's
//! antialiased bicubic on 8-bit values), normalised, cut into patches. Rows
//! are in merge-block order: the `merge x merge` patches the projector joins
//! are consecutive. Each row is a patch as `[channel][time][y][x]`; a picture
//! is repeated over the time axis.
//!
//! A video: frames sampled at the processor's rate from the clip's own
//! (`fps`), all sized together under one pixel budget for the clip, paired
//! in time (the last repeated when odd). Each pair is one grid of patches,
//! written in the prompt as its time and its tokens.
//!
//! The omni checkpoints' processor (`processing_lfm3_omni.py`) is the same
//! but for the arithmetic of a pair's time (`omni_times`), and its audio
//! (`mel`).

use crate::family::{Frame, Kind, Visual};
use crate::media::resample::{pillow_bicubic, torch_bicubic};
use crate::media::clip::Clip;
use crate::media::{Item, Rgb, Video};
use anyhow::{bail, Result};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Processor {
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
    /// A picture's pixel cap before the processor (`d1_vision_max_pixels`).
    pub cap_pixels: usize,
    pub fit: Fit,
    pub image_pixels: (usize, usize),
    /// A clip's bounds, over frames x height x width.
    pub video_pixels: (usize, usize),
    /// Frames sampled a second of the clip, and their count's bounds.
    pub video_fps: f64,
    pub frames: (usize, usize),
    /// Value of each 8-bit level per channel, normalised.
    levels: [[f32; 256]; 3],
    pub image_token: String,
    pub video_token: String,
    pub vision_start: String,
    pub vision_end: String,
    pub image_token_id: u32,
    pub video_token_id: u32,
    /// A pair's time as the omni processor computes it, (i + j) / (2 fps),
    /// not as the vision-language one does, (i / fps + j / fps) / 2: the two
    /// round to a different tenth of a second now and then.
    pub omni_times: bool,
    /// A clip's pairs stand inside one more `vision_start` ... `vision_end`.
    pub clip_marks: bool,
    /// An odd number of sampled frames is made even before the clip is sized, not after: a clip may be one frame.
    pub even: bool,
    /// `cap_pixels_per_frame`: most tokens a frame of a clip may take before its budget is shared out.
    pub frame_tokens: Option<usize>,
}

/// How a release brings a picture to its grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fit {
    /// `smart_resize` and torchvision's bicubic.
    Torch,
    /// The longer side brought down to this many pixels, then `smart_resize`, both with Pillow's bicubic (strands).
    Pillow { long_side: usize },
    /// The nearest grid, or when that is out of bounds the picture's own shape scaled to the bound; one Pillow bicubic
    /// resize (SenseNova's `_image_size`).
    Nearest,
}

/// What a family on a Qwen3.5 trunk sets of its processor: its pixel bounds, and how it samples a clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub image_pixels: (usize, usize),
    pub video_pixels: (usize, usize),
    pub video_fps: f64,
    pub frames: (usize, usize),
    pub frame_tokens: Option<usize>,
    /// The chat template writes a clip's marks and the processor writes each pair's inside them.
    pub clip_marks: bool,
    /// The release pairs the frames up before its processor sizes them.
    pub even: bool,
    pub fit: Fit,
}

impl Bounds {
    /// The Qwen3.5 releases' own processor settings.
    pub const QWEN35: Bounds = Bounds { image_pixels: (65_536, 16_777_216), video_pixels: (4_096, 25_165_824), video_fps: 2.0, frames: (4, 768), frame_tokens: None, clip_marks: true, even: false, fit: Fit::Torch };
}

/// A piece of the markup a media item puts into a prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum Mark {
    /// A token of the tokenizer, this many times.
    Token(String, usize),
    Text(String),
}

/// The markup as the one string the release tokenizes.
pub fn joined(marks: &[Mark]) -> String {
    marks.iter().map(|m| match m { Mark::Token(t, n) => t.repeat(*n), Mark::Text(t) => t.clone() }).collect()
}

const MAX_RATIO: f64 = 200.0;

fn uint(v: &Value, what: &str) -> Result<usize> {
    match v.as_u64() {
        Some(n) if n > 0 => Ok(n as usize),
        _ => bail!("{what} is missing or not a positive whole number"),
    }
}

pub(crate) fn levels(p: &Value, what: &str) -> Result<[[f32; 256]; 3]> {
    for key in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
        if p[key].as_bool() != Some(true) {
            bail!("{what}.{key} is not true: this processor is not the one gds reproduces");
        }
    }
    if p["resample"].as_u64() != Some(3) {
        bail!("{what}.resample is not 3 (bicubic): gds reproduces the bicubic resize only");
    }
    let rescale = p["rescale_factor"].as_f64().unwrap_or(0.0);
    let three = |key: &str| -> Result<[f64; 3]> {
        match p[key].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()) {
            Some(v) if v.len() == 3 => Ok([v[0], v[1], v[2]]),
            _ => bail!("{what}.{key} is not three numbers"),
        }
    };
    let (mean, std) = (three("image_mean")?, three("image_std")?);
    if rescale <= 0.0 || std.iter().any(|s| *s <= 0.0) {
        bail!("{what}: rescale_factor and image_std must be positive");
    }
    Ok(normalised(rescale, mean, std))
}

/// Each 8-bit level's value. transformers fuses the two steps: (x - mean / rescale) / (std / rescale), in float32.
fn normalised(rescale: f64, mean: [f64; 3], std: [f64; 3]) -> [[f32; 256]; 3] {
    let mut out = [[0f32; 256]; 3];
    for c in 0..3 {
        let m = (mean[c] as f32) * ((1.0 / rescale) as f32);
        let s = (std[c] as f32) * ((1.0 / rescale) as f32);
        for (x, o) in out[c].iter_mut().enumerate() {
            *o = (x as f32 - m) / s;
        }
    }
    out
}

/// The same from the Pillow line of the processors (`Qwen2VLImageProcessorPil`), which rescales first: ((x rescale) - mean) / std.
fn normalised_apart(rescale: f64, mean: f32, std: f32) -> [[f32; 256]; 3] {
    let mut one = [0f32; 256];
    for (x, o) in one.iter_mut().enumerate() {
        *o = ((x as f64 * rescale) as f32 - mean) / std;
    }
    [one; 3]
}

/// Python's `round`: halves to the even neighbour.
pub(crate) fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

impl Processor {
    /// From the architecture (`config.json`: the vision tower's patch sizes,
    /// the placeholder ids, the pixel cap) and the release's
    /// `processor_config.json`. None when the architecture has no vision tower.
    pub fn from_config(arch: &Value, processor: Option<&Value>) -> Result<Option<Processor>> {
        let vc = &arch["vision_config"];
        if !vc.is_object() {
            return Ok(None);
        }
        let Some(pc) = processor else {
            bail!("the release folder has no processor_config.json: the media processor's settings are read from it");
        };
        let (ip, vp) = (&pc["image_processor"], &pc["video_processor"]);
        let patch = uint(&vc["patch_size"], "vision_config.patch_size")?;
        let merge = uint(&vc["spatial_merge_size"], "vision_config.spatial_merge_size")?;
        let temporal = uint(&vc["temporal_patch_size"], "vision_config.temporal_patch_size")?;
        for (p, what) in [(ip, "image_processor"), (vp, "video_processor")] {
            if uint(&p["patch_size"], what)? != patch || uint(&p["merge_size"], what)? != merge || uint(&p["temporal_patch_size"], what)? != temporal {
                bail!("{what}'s patch sizes differ from the vision tower's");
            }
        }
        if vp["cap_pixels_per_frame"].as_bool() == Some(true) {
            bail!("video_processor.cap_pixels_per_frame is set: gds reproduces the uncapped sizing this release was trained with");
        }
        if pc["vision_markers"].as_bool() == Some(false) {
            bail!("processor_config.json turns vision_markers off: gds writes the markup with them");
        }
        let lv = levels(ip, "image_processor")?;
        if levels(vp, "video_processor")? != lv {
            bail!("the video processor normalises differently from the image processor");
        }
        let id = |key: &str| -> Result<u32> { Ok(uint(&arch[key], key)? as u32) };
        Ok(Some(Processor {
            patch,
            merge,
            temporal,
            fit: Fit::Torch,
            cap_pixels: uint(&arch["d1_vision_max_pixels"], "d1_vision_max_pixels").unwrap_or(1280 * 1280),
            image_pixels: (uint(&ip["size"]["shortest_edge"], "image_processor.size")?, uint(&ip["size"]["longest_edge"], "image_processor.size")?),
            video_pixels: (uint(&vp["size"]["shortest_edge"], "video_processor.size")?, uint(&vp["size"]["longest_edge"], "video_processor.size")?),
            video_fps: vp["fps"].as_f64().filter(|f| *f > 0.0).ok_or_else(|| anyhow::anyhow!("video_processor.fps is missing"))?,
            frames: (uint(&vp["min_frames"], "video_processor.min_frames")?, uint(&vp["max_frames"], "video_processor.max_frames")?),
            levels: lv,
            image_token: "<|image|>".into(),
            video_token: "<|video|>".into(),
            vision_start: "<|vision_start|>".into(),
            vision_end: "<|vision_end|>".into(),
            image_token_id: id("image_token_id")?,
            video_token_id: id("video_token_id")?,
            omni_times: arch["model_type"].as_str() == Some("lfm3_omni"),
            clip_marks: true,
            even: false,
            frame_tokens: None,
        }))
    }

    /// The processor of the Qwen3.5 releases (patches of 16 x 16, merged 2 x 2, two frames a time step, values scaled to
    /// -1..1). `image` and `video` are the tokenizer's ids of `<|image_pad|>` and `<|video_pad|>`.
    pub fn qwen35(b: Bounds, image: u32, video: u32) -> Processor {
        Processor {
            patch: 16,
            merge: 2,
            temporal: 2,
            cap_pixels: usize::MAX,
            fit: b.fit,
            image_pixels: b.image_pixels,
            video_pixels: b.video_pixels,
            video_fps: b.video_fps,
            frames: b.frames,
            levels: match b.fit {
                Fit::Pillow { .. } => normalised_apart(1.0 / 255.0, 0.5, 0.5),
                _ => normalised(1.0 / 255.0, [0.5; 3], [0.5; 3]),
            },
            image_token: "<|image_pad|>".into(),
            video_token: "<|video_pad|>".into(),
            vision_start: "<|vision_start|>".into(),
            vision_end: "<|vision_end|>".into(),
            image_token_id: image,
            video_token_id: video,
            omni_times: false,
            clip_marks: b.clip_marks,
            even: b.even,
            frame_tokens: b.frame_tokens,
        }
    }

    fn start(&self) -> Mark {
        Mark::Token(self.vision_start.clone(), 1)
    }
    fn end(&self) -> Mark {
        Mark::Token(self.vision_end.clone(), 1)
    }

    fn factor(&self) -> usize {
        self.patch * self.merge
    }

    /// Values of one patch row: channels x time x patch x patch.
    pub fn patch_dim(&self) -> usize {
        3 * self.temporal * self.patch * self.patch
    }

    /// `media.cap_pixels`: the size a picture is brought down to first.
    pub fn capped(&self, width: usize, height: usize) -> (usize, usize) {
        if width * height <= self.cap_pixels {
            return (width, height);
        }
        let scale = (self.cap_pixels as f64 / (width * height) as f64).sqrt();
        (((width as f64 * scale) as usize).max(1), ((height as f64 * scale) as usize).max(1))
    }

    /// SenseNova's `_image_size`: (height, width).
    fn nearest_size(&self, height: usize, width: usize) -> (usize, usize) {
        let f = self.factor() as f64;
        let snap = |scale: f64, to: fn(f64) -> f64| {
            let side = |s: usize| to(s as f64 * scale / f).max(1.0) as usize * self.factor();
            (side(height), side(width))
        };
        let (lo, hi) = self.image_pixels;
        let (h, w) = snap(1.0, py_round);
        let own = (height * width) as f64;
        match h * w {
            n if n > hi => snap((hi as f64 / own).sqrt(), f64::floor),
            n if n < lo => snap((lo as f64 / own).sqrt(), f64::ceil),
            _ => (h, w),
        }
    }

    /// The image processor's `smart_resize`: (height, width) in multiples of
    /// patch x merge within the pixel bounds, near the picture's own shape.
    pub fn image_size(&self, height: usize, width: usize) -> Result<(usize, usize), String> {
        let (h, w, f) = (height as f64, width as f64, self.factor() as f64);
        let (lo, hi) = (self.image_pixels.0 as f64, self.image_pixels.1 as f64);
        if h.max(w) / h.min(w) > MAX_RATIO {
            return Err(format!("the picture is {width} x {height}: one side is more than {MAX_RATIO} times the other, which this model does not take"));
        }
        let (mut hb, mut wb) = (py_round(h / f) * f, py_round(w / f) * f);
        if hb * wb > hi {
            let beta = ((h * w) / hi).sqrt();
            hb = f.max((h / beta / f).floor() * f);
            wb = f.max((w / beta / f).floor() * f);
        } else if hb * wb < lo {
            let beta = (lo / (h * w)).sqrt();
            hb = (h * beta / f).ceil() * f;
            wb = (w * beta / f).ceil() * f;
        }
        Ok((hb as usize, wb as usize))
    }

    /// The video processor's `smart_resize` for `frames` sampled frames.
    pub fn video_size(&self, frames: usize, height: usize, width: usize) -> Result<(usize, usize), String> {
        let f = self.factor();
        if frames < self.temporal {
            return Err(format!("a video needs at least {} frames", self.temporal));
        }
        let (mut height, mut width) = (height, width);
        if height < f || width < f {
            let scale = (f as f64 / height as f64).max(f as f64 / width as f64);
            height = (height as f64 * scale) as usize;
            width = (width as f64 * scale) as usize;
        }
        let (h, w, ff, n) = (height as f64, width as f64, f as f64, frames as f64);
        let (lo, mut hi) = (self.video_pixels.0 as f64, self.video_pixels.1 as f64);
        if let Some(tokens) = self.frame_tokens {
            let a_frame = (tokens * f * f).min(self.video_pixels.1 / frames).max((lo * 1.05) as usize);
            hi = (a_frame * frames) as f64;
        }
        if h.max(w) / h.min(w) > MAX_RATIO {
            return Err(format!("the video's frames are {width} x {height}: one side is more than {MAX_RATIO} times the other, which this model does not take"));
        }
        let (mut hb, mut wb) = (py_round(h / ff) * ff, py_round(w / ff) * ff);
        let tb = py_round(n / self.temporal as f64) * self.temporal as f64;
        if tb * hb * wb > hi {
            let beta = ((n * h * w) / hi).sqrt();
            hb = ff.max((h / beta / ff).floor() * ff);
            wb = ff.max((w / beta / ff).floor() * ff);
        } else if tb * hb * wb < lo {
            let beta = (lo / (n * h * w)).sqrt();
            hb = (h * beta / ff).ceil() * ff;
            wb = (w * beta / ff).ceil() * ff;
        }
        Ok((hb as usize, wb as usize))
    }

    /// The frames the video processor samples from a clip of `total` frames
    /// at `fps`: `numpy.linspace(0, total - 1, n).round()`.
    pub fn sampled(&self, total: usize, fps: f64) -> Vec<usize> {
        let n = ((total as f64 / fps * self.video_fps) as usize).max(self.frames.0).min(self.frames.1).min(total);
        if n <= 1 {
            return vec![0; if self.even { 2 * n } else { n }];
        }
        let stop = (total - 1) as f64;
        let step = stop / (n - 1) as f64;
        let mut out: Vec<usize> = (0..n).map(|i| if i == n - 1 { stop } else { i as f64 * step }).map(|x| py_round(x) as usize).collect();
        if self.even && n % 2 == 1 {
            out.push(out[n - 1]);
        }
        out
    }

    /// One grid of patches from `self.temporal` pictures of the same size.
    fn patches(&self, pictures: &[&Rgb]) -> Frame {
        let (p, m, t) = (self.patch, self.merge, self.temporal);
        let (w, h) = (pictures[0].width, pictures[0].height);
        let (gh, gw) = (h / p, w / p);
        let dim = self.patch_dim();
        let mut pixels = vec![0f32; gh * gw * dim];
        let mut row = 0;
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mi in 0..m {
                    for mj in 0..m {
                        let (y0, x0) = ((bh * m + mi) * p, (bw * m + mj) * p);
                        let out = &mut pixels[row * dim..(row + 1) * dim];
                        for c in 0..3 {
                            let lv = &self.levels[c];
                            for (k, pic) in pictures.iter().enumerate().take(t) {
                                for y in 0..p {
                                    let src = &pic.px[((y0 + y) * w + x0) * 3..];
                                    let dst = &mut out[((c * t + k) * p + y) * p..][..p];
                                    for (x, d) in dst.iter_mut().enumerate() {
                                        *d = lv[src[x * 3 + c] as usize];
                                    }
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        Frame { grid_h: gh, grid_w: gw, pixels }
    }

    /// A picture as the tower takes it, and its markup.
    pub fn image(&self, picture: &Rgb) -> Result<(Visual, Vec<Mark>), String> {
        let (cw, ch) = self.capped(picture.width, picture.height);
        let capped;
        let pic = if (cw, ch) != (picture.width, picture.height) {
            capped = pillow_bicubic(picture, cw, ch);
            &capped
        } else {
            picture
        };
        let side = pic.width.max(pic.height);
        let fitted;
        let pic = match self.fit {
            Fit::Pillow { long_side } if side > long_side => {
                let s = long_side as f64 / side as f64;
                let to = |n: usize| (py_round(n as f64 * s) as usize).max(1);
                fitted = pillow_bicubic(pic, to(pic.width), to(pic.height));
                &fitted
            }
            _ => pic,
        };
        let (mut h, mut w) = self.image_size(pic.height, pic.width)?;
        if self.fit == Fit::Nearest {
            (h, w) = self.nearest_size(pic.height, pic.width);
        }
        let sized = if self.fit == Fit::Torch { torch_bicubic(pic, w, h) } else { pillow_bicubic(pic, w, h) };
        let frame = self.patches(&vec![&sized; self.temporal]);
        let tokens = frame.grid_h * frame.grid_w / (self.merge * self.merge);
        let markup = vec![self.start(), Mark::Token(self.image_token.clone(), tokens), self.end()];
        Ok((Visual { kind: Kind::Image, frames: vec![frame], mel: None, tokens, question: None }, markup))
    }

    /// A video's frames as the tower takes them, and their markup: each pair
    /// of sampled frames as its time in the clip and its tokens.
    pub fn video(&self, video: &Video) -> Result<(Visual, Vec<Mark>), String> {
        let Some(fps) = video.fps else {
            return Err("a video needs \"fps\", the frame rate of the frames given (this model samples 2 frames a second of the clip and writes each one's time)".into());
        };
        let first = &video.frames[0];
        if video.frames.iter().any(|f| (f.width, f.height) != (first.width, first.height)) {
            return Err("a video's frames must all be the same size".into());
        }
        let picked = self.sampled(video.frames.len(), fps);
        let frames: Vec<&Rgb> = picked.iter().map(|i| &video.frames[*i]).collect();
        self.sampled_video(&picked, &frames, fps)
    }

    /// Frames already chosen and sized (all alike, a multiple of patch x merge), with their times in seconds, as pairs:
    /// the last frame is repeated when they are odd. Marked up as `sampled_video` does.
    pub fn timed(&self, frames: &[Rgb], times: &[f64]) -> (Visual, Vec<Mark>) {
        let last = frames.len() - 1;
        let (mut grids, mut all, mut markup) = (Vec::new(), 0, Vec::new());
        for k in (0..=last).step_by(self.temporal) {
            let of = |j: usize| (k + j).min(last);
            let grid = self.patches(&(0..self.temporal).map(|j| &frames[of(j)]).collect::<Vec<_>>());
            let tokens = grid.grid_h * grid.grid_w / (self.merge * self.merge);
            let time = (times[k] + times[of(self.temporal - 1)]) / 2.0;
            markup.extend([Mark::Text(format!("<{time:.1} seconds>")), self.start(), Mark::Token(self.video_token.clone(), tokens), self.end()]);
            grids.push(grid);
            all += tokens;
        }
        (Visual { kind: Kind::Video, frames: grids, mel: None, tokens: all, question: None }, markup)
    }

    /// A video file: the frames this model samples from it (`sampled`, on the
    /// count and rate its container states, as the release's loader does),
    /// decoded and no others. `most`: the frames a request may sample.
    pub fn clip(&self, clip: &Clip, most: usize) -> Result<(Visual, Vec<Mark>), String> {
        let picked = self.sampled(clip.total, clip.fps);
        let mut distinct = picked.clone();
        distinct.dedup();
        if distinct.len() > most {
            return Err(format!(
                "this model samples {} frames from the video ({} a second of its {:.0} seconds); this server takes at most {most} a video",
                distinct.len(),
                self.video_fps,
                clip.total as f64 / clip.fps
            ));
        }
        self.video_size(picked.len(), clip.height, clip.width)?; // what cannot be sized is refused before it is decoded
        let decoded = clip.frames(&distinct)?;
        let frames: Vec<&Rgb> = picked.iter().map(|i| &decoded[distinct.binary_search(i).expect("a sampled frame")]).collect();
        self.sampled_video(&picked, &frames, clip.fps)
    }

    /// The sampled frames (`picked`: each one's number in the clip) as pairs with their times.
    fn sampled_video(&self, picked: &[usize], frames: &[&Rgb], fps: f64) -> Result<(Visual, Vec<Mark>), String> {
        let mut picked = picked.to_vec();
        let mut chosen = frames.to_vec();
        let (h, w) = self.video_size(picked.len(), chosen[0].height, chosen[0].width)?;
        while picked.len() % self.temporal != 0 {
            picked.push(*picked.last().expect("at least one frame"));
            chosen.push(chosen[chosen.len() - 1]);
        }
        let sized: Vec<Rgb> = chosen.iter().map(|f| torch_bicubic(f, w, h)).collect();
        let mut frames = Vec::with_capacity(sized.len() / self.temporal);
        let mut all = 0;
        let mut markup = if self.clip_marks { vec![self.start()] } else { Vec::new() };
        for (k, pair) in sized.chunks(self.temporal).enumerate() {
            let frame = self.patches(&pair.iter().collect::<Vec<_>>());
            let tokens = frame.grid_h * frame.grid_w / (self.merge * self.merge);
            let (first, last) = (picked[k * self.temporal] as f64, picked[(k + 1) * self.temporal - 1] as f64);
            let time = if self.omni_times { (first + last) / (2.0 * fps) } else { (first / fps + last / fps) / 2.0 };
            markup.extend([Mark::Text(format!("<{time:.1} seconds>")), self.start(), Mark::Token(self.video_token.clone(), tokens), self.end()]);
            frames.push(frame);
            all += tokens;
        }
        if self.clip_marks {
            markup.push(self.end());
        }
        Ok((Visual { kind: Kind::Video, frames, mel: None, tokens: all, question: None }, markup))
    }

    /// A picture or a video as the prompt and the tower take it; a video file is sampled within `most_frames`.
    pub fn item(&self, item: &Item, most_frames: usize) -> Result<(Visual, Vec<Mark>), String> {
        match item {
            Item::Image(p) => self.image(p),
            Item::Video(v) => self.video(v),
            Item::Clip(c) => self.clip(c, most_frames),
            Item::Audio(_) => Err("an audio clip is not a picture".into()),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub fn processor() -> Processor {
        let arch = json!({"vision_config": {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
            "image_token_id": 7, "video_token_id": 8, "d1_vision_max_pixels": 1638400});
        let side = |lo: u64, hi: u64| json!({"do_resize": true, "do_rescale": true, "do_normalize": true, "do_convert_rgb": true, "resample": 3,
            "rescale_factor": 0.00392156862745098, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2, "size": {"shortest_edge": lo, "longest_edge": hi},
            "fps": 2.0, "min_frames": 4, "max_frames": 768});
        let pc = json!({"image_processor": side(65536, 16777216), "video_processor": side(4096, 25165824)});
        Processor::from_config(&arch, Some(&pc)).unwrap().unwrap()
    }

    #[test]
    fn sizes_follow_the_release() {
        let p = processor();
        // (height, width) pairs checked against the release's processor
        assert_eq!(p.image_size(500, 300).unwrap(), (512, 288));
        assert_eq!(p.image_size(1, 1).unwrap(), (256, 256));
        assert_eq!(p.image_size(7, 5).unwrap(), (320, 224));
        assert_eq!(p.image_size(12, 2000).unwrap(), (32, 3328));
        assert_eq!(p.image_size(384, 512).unwrap(), (384, 512));
        assert!(p.image_size(10, 3000).unwrap_err().contains("200 times"));
        assert_eq!(p.capped(4000, 3000), (1478, 1108));
        assert_eq!(p.capped(1280, 1280), (1280, 1280));
        // halves go to the even neighbour: 656 / 32 = 20.5 -> 20, 688 / 32 = 21.5 -> 22
        assert_eq!(p.image_size(656, 688).unwrap(), (640, 704));
        assert_eq!(py_round(1.5), 2.0);
        assert_eq!(py_round(2.5), 2.0);
    }

    #[test]
    fn frames_are_sampled_at_two_a_second() {
        let p = processor();
        assert_eq!(p.sampled(9, 2.0), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(p.sampled(9, 30.0), [0, 3, 5, 8], "never under four frames");
        assert_eq!(p.sampled(2, 1.0), [0, 1], "nor more than the clip has");
        assert_eq!(p.sampled(1, 2.0), [0]);
        assert_eq!(p.sampled(60, 30.0), [0, 20, 39, 59]);
        assert!(p.video_size(1, 180, 320).is_err());
    }

    #[test]
    fn a_picture_becomes_merge_ordered_patches() {
        let p = processor();
        // 64 x 64 of distinct greys per patch: 4 x 4 patches, 2 x 2 blocks
        let mut px = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let v = ((y / 16) * 4 + x / 16) as u8 * 10;
                px[(y * 64 + x) * 3..][..3].copy_from_slice(&[v, v + 1, v + 2]);
            }
        }
        // sized up to the least the processor takes (256 x 256), so use the patch cutter directly
        let pic = Rgb::new(64, 64, px);
        let f = p.patches(&[&pic, &pic]);
        assert_eq!((f.grid_h, f.grid_w, f.pixels.len()), (4, 4, 16 * 1536));
        let patch_of = |row: usize| ((f.pixels[row * 1536] * 127.5 + 127.5).round() as usize) / 10;
        // rows walk each 2 x 2 block before the next
        assert_eq!((0..16).map(patch_of).collect::<Vec<_>>(), [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
        // a row is [channel][time][y][x]: the second channel starts after 2 x 256 values
        assert_eq!(f.pixels[512], (1.0 - 127.5) / 127.5);
        assert_eq!(f.pixels[0], -1.0);
        let (v, markup) = p.image(&pic).unwrap();
        let markup = joined(&markup);
        assert_eq!((v.frames[0].grid_h, v.frames[0].grid_w), (16, 16));
        assert_eq!(markup.matches("<|image|>").count(), 64);
        assert!(markup.starts_with("<|vision_start|><|image|>") && markup.ends_with("<|image|><|vision_end|>"));
    }

    #[test]
    fn a_video_is_pairs_of_frames_with_their_times() {
        let p = processor();
        let frame = |v: u8| Rgb::new(320, 180, vec![v; 320 * 180 * 3]);
        let clip = Video { frames: (0..5).map(|k| frame(k * 40)).collect(), fps: Some(0.5), timestamps: None, duration: None };
        let (v, markup) = p.video(&clip).unwrap();
        let markup = joined(&markup);
        // 5 frames at 0.5 a second: all five sampled, a sixth repeats the last: 3 pairs
        assert_eq!(v.frames.len(), 3);
        assert_eq!(v.kind, Kind::Video);
        assert!(markup.starts_with("<|vision_start|><1.0 seconds><|vision_start|><|video|>"), "{}", &markup[..60]);
        assert!(markup.contains("<|vision_end|><5.0 seconds><|vision_start|>") && markup.contains("<8.0 seconds>"));
        assert!(markup.ends_with("<|video|><|vision_end|><|vision_end|>"));
        // the last pair holds the last frame twice
        let last = &v.frames[2];
        let dim = p.patch_dim();
        assert_eq!(last.pixels[..256], last.pixels[256..512]);
        assert_eq!(last.pixels.len(), last.grid_h * last.grid_w * dim);
        // frames 468 and 483 of a 30 a second clip: 15.85 s, which the two processors' arithmetic rounds apart
        let small = Rgb::new(32, 32, vec![0; 32 * 32 * 3]);
        let time = |p: &Processor| joined(&p.sampled_video(&[468, 483], &[&small, &small], 30.0).unwrap().1)[16..30].to_string();
        assert_eq!(time(&p), "<15.9 seconds>");
        assert_eq!(time(&Processor { omni_times: true, ..p.clone() }), "<15.8 seconds>");
        // SenseNova writes a clip's pairs with nothing around them
        let paired = Processor::qwen35(Bounds { even: true, ..Bounds::QWEN35 }, 1, 2);
        assert_eq!((paired.sampled(1, 2.0), paired.sampled(5, 2.0), paired.sampled(6, 2.0).len()), (vec![0, 0], vec![0, 1, 2, 3, 4, 4], 6));
        let q = Processor::qwen35(Bounds { clip_marks: false, ..Bounds::QWEN35 }, 1, 2);
        let markup = joined(&q.sampled_video(&[468, 483], &[&small, &small], 30.0).unwrap().1);
        assert!(markup.starts_with("<15.9 seconds><|vision_start|><|video_pad|>") && markup.ends_with("<|video_pad|><|vision_end|>") && !markup.contains("<|vision_end|><|vision_end|>"));
        let no_rate = Video { fps: None, ..clip.clone() };
        assert!(p.video(&no_rate).unwrap_err().contains("fps"));
    }

    #[test]
    fn a_frame_s_share_of_the_budget_is_capped() {
        // d3: at most 196 tokens a frame, of up to 32 frames; sizes from transformers' Qwen3VLVideoProcessor
        let d3 = Processor::qwen35(Bounds { image_pixels: (65_536, 1_638_400), video_pixels: (4_096, 200_704 * 32), video_fps: 2.0, frames: (4, 32), frame_tokens: Some(196), ..Bounds::QWEN35 }, 1, 2);
        assert_eq!(d3.video_size(8, 1080, 1920).unwrap(), (320, 576));
        assert_eq!(d3.video_size(32, 1080, 1920).unwrap(), (320, 576));
        assert_eq!(d3.video_size(4, 180, 320).unwrap(), (192, 320));
        let free = Processor { frame_tokens: None, ..d3 };
        assert_eq!(free.video_size(4, 1080, 1920).unwrap(), (928, 1664));
    }
}
