//! Which frames of a video the model sees and at what size
//! (`sensenova_decision/media.py`): the source's own times decide, the first
//! and the last frame are always in, and a longer clip gets more frames.

use crate::family::vision::{Mark, Processor};
use crate::family::Visual;
use crate::media::resample::pillow_bicubic;
use crate::media::{Rgb, Video};
use anyhow::{anyhow, bail, Result};
use serde_json::Value;

/// `head.temporal.video_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub max_frames: usize,
    pub frame_pixels: usize,
    pub max_tokens: usize,
    pub max_seconds: f64,
    pub base_frames: usize,
    pub base_seconds: f64,
}

impl Policy {
    pub fn from_config(c: &Value) -> Result<Policy> {
        let f = |k: &str| c[k].as_f64().filter(|v| *v > 0.0).ok_or_else(|| anyhow!("head.temporal.video_config.{k} is missing"));
        if c["video_frame_policy"].as_str() != Some("duration_tiers") {
            bail!("head.temporal.video_config.video_frame_policy: only \"duration_tiers\" is known");
        }
        let p = Policy {
            max_frames: f("video_max_frames")? as usize,
            frame_pixels: f("video_frame_max_pixels")? as usize,
            max_tokens: f("video_max_tokens")? as usize,
            max_seconds: f("video_max_duration_seconds")?,
            base_frames: f("video_base_frames")? as usize,
            base_seconds: f("video_base_duration_seconds")?,
        };
        if p.base_frames < 2 || p.frame_pixels < 1024 {
            bail!("head.temporal.video_config: a video needs two frames of at least one token");
        }
        Ok(p)
    }

    /// `_frame_size`: (width, height).
    fn frame_size(&self, w: usize, h: usize, factor: usize) -> Result<(usize, usize), String> {
        if w.max(h) > 200 * w.min(h) {
            return Err(format!("unsupported media dimensions {w}x{h}: one side is more than 200 times the other"));
        }
        let ratio = (self.frame_pixels as f64 / (w * h) as f64).sqrt().min(1.0);
        let fit = |d: usize| ((d as f64 * ratio) as usize / factor * factor).max(factor);
        let (mut width, mut height) = (fit(w), fit(h));
        if width * height > self.frame_pixels {
            if width >= height {
                width = self.frame_pixels / height / factor * factor;
            } else {
                height = self.frame_pixels / width / factor * factor;
            }
        }
        Ok((width, height))
    }

    /// `_sample`: the frames shown, by number.
    fn sample(&self, times: &[f64], duration: f64, tokens: usize, patch: usize) -> Result<Vec<usize>, String> {
        if times.iter().any(|t| !(0.0..=duration).contains(t)) || times.windows(2).any(|w| w[0] >= w[1]) {
            return Err("frame timestamps must increase strictly within the full video duration".into());
        }
        let (mut frames, mut seconds) = (self.base_frames, self.base_seconds);
        while duration > seconds && frames < self.max_frames {
            frames *= 2;
            seconds *= 2.0;
        }
        let mut most = self.max_frames.min(frames).min(times.len());
        let floor = self.base_frames.min(most);
        loop {
            let chosen = nearest(times, most);
            let ratio = self.max_tokens as f64 / (chosen.len().div_ceil(patch) * tokens) as f64;
            if ratio >= 1.0 {
                return Ok(chosen);
            }
            if most <= floor {
                return Err(format!("the video exceeds the model's {} tokens even at {floor} frames", self.max_tokens));
            }
            let target = (most as f64 * ratio * 0.99) as usize / patch * patch;
            most = floor.max(target.min(most.saturating_sub(patch)));
        }
    }

    /// `prepare_video` for frames given with their times: what the tower takes, the prompt's words for it with one
    /// placeholder a pair of frames, and the clip's length.
    pub fn read(&self, p: &Processor, video: &Video) -> Result<(Visual, String, f64), String> {
        let n = video.frames.len();
        // the release wants every frame's time and the clip's length; `fps` says the same of frames evenly apart
        let (times, duration) = match (&video.timestamps, video.fps, video.duration) {
            (Some(t), _, Some(d)) => (t.clone(), d),
            (None, Some(fps), d) => ((0..n).map(|i| i as f64 / fps).collect(), d.unwrap_or(n as f64 / fps)),
            _ => return Err("a video needs \"timestamps\", each frame's time in seconds, and \"duration\", the clip's length, or \"fps\", the frame rate of the frames given".into()),
        };
        if duration > self.max_seconds {
            return Err(format!("a video of {duration} seconds; this model takes at most {}", self.max_seconds));
        }
        let factor = p.patch * p.merge;
        let size = |f: &Rgb| self.frame_size(f.width, f.height, factor);
        let (w, h) = size(&video.frames[0])?;
        let chosen = self.sample(&times, duration, w * h / (factor * factor), p.temporal)?;
        let mut frames = Vec::with_capacity(chosen.len());
        for i in &chosen {
            let f = &video.frames[*i];
            if size(f)? != (w, h) {
                return Err("video frames must have consistent dimensions".into());
            }
            frames.push(if (f.width, f.height) == (w, h) { f.clone() } else { pillow_bicubic(f, w, h) });
        }
        let (visual, marks) = p.timed(&frames, &chosen.iter().map(|i| times[*i]).collect::<Vec<_>>());
        let one: String = marks.into_iter().map(|m| match m { Mark::Token(t, _) => t, Mark::Text(t) => t }).collect();
        Ok((visual, format!("Video:\n{one}\nFull video duration: {duration:.6} seconds.\n"), duration))
    }
}

/// `_nearest_indices`: the frames nearest to `most` times evenly spread from the first to the last.
fn nearest(times: &[f64], most: usize) -> Vec<usize> {
    if times.len() <= most {
        return (0..times.len()).collect();
    }
    let (first, last) = (times[0], times[times.len() - 1]);
    let step = (last - first) / (most - 1) as f64;
    let mut out: Vec<usize> = (0..most)
        .map(|k| {
            let target = if k == most - 1 { last } else { k as f64 * step + first };
            let right = times.partition_point(|t| *t < target);
            let left = right.saturating_sub(1);
            if target - times[left] <= times[right] - target { left } else { right }
        })
        .collect();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> Policy {
        Policy { max_frames: 8192, frame_pixels: 131_072, max_tokens: 245_760, max_seconds: 3600.0, base_frames: 64, base_seconds: 180.0 }
    }

    #[test]
    fn frames_and_sizes_are_the_releases() {
        let p = policy();
        // `_frame_size` and `_sample` of the release's media.py
        assert_eq!(p.frame_size(1920, 1080, 32).unwrap(), (480, 256));
        assert_eq!(p.frame_size(10, 1990, 32).unwrap(), (32, 1984));
        assert_eq!(p.frame_size(320, 180, 32).unwrap(), (320, 160));
        assert!(p.frame_size(10, 2001, 32).is_err());
        let times: Vec<f64> = (0..200).map(|i| i as f64 / 2.0).collect();
        let got = p.sample(&times, 100.0, 120, 2).unwrap();
        assert_eq!((got.len(), got[0], got[1], got[2], got[63]), (64, 0, 3, 6, 199));
        // over three minutes: twice the frames
        let slow: Vec<f64> = (0..200).map(|i| i as f64).collect();
        assert_eq!(p.sample(&slow, 200.0, 120, 2).unwrap().len(), 128);
        assert!(p.sample(&[0.0, 0.0], 1.0, 120, 2).is_err());
        assert!(p.sample(&[0.0, 2.0], 1.0, 120, 2).is_err());
        assert!(Policy { max_tokens: 100, ..p }.sample(&times, 100.0, 120, 2).is_err());
    }
}
