//! Media in a request, the same for every model family: where pictures and
//! video frames may come from, the limits, and decoding to 8-bit RGB.
//!
//! A request names its media in `media` (or `images` and `videos`). A picture
//! is inline (a `data:` URL or base64) or, only when the server was started
//! with a media folder, a file under that folder. Nothing is ever fetched:
//! any URL other than `data:` is refused. A video is its frames, or, when
//! the server was started with `--ffmpeg`, a video file (`clip`). An audio
//! clip is a WAV file, or with `--ffmpeg` one of the usual compressed formats
//! (`sound`); a question may be one (`spoken`).
//!
//! What a family does with them (its processor's sizes, patches, spectrogram
//! and placeholder tokens) is the family's; see `family::vision` and
//! `family::d1::mel`.

pub mod clip;
pub mod decode;
pub mod resample;
pub mod sound;

use crate::contract::Refusal;
pub use resample::Rgb;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// What a server takes, set by its options.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Media items a request (a video counts once).
    pub max_items: usize,
    /// Frames of one video.
    pub max_frames: usize,
    /// One picture's encoded bytes.
    pub max_bytes: usize,
    /// One picture's decoded width x height.
    pub max_pixels: usize,
    /// How a picture is made RGB: the family's, not the server's.
    pub look: decode::Look,
    /// The folder `{"path": ...}` items are read from; None: paths are refused.
    pub dir: Option<PathBuf>,
    /// How video files are decoded; None: a video is taken as its frames only.
    pub files: Option<clip::Files>,
    /// One audio clip's encoded bytes.
    pub max_audio_bytes: usize,
    /// One audio clip's length in seconds.
    pub max_audio_seconds: f64,
    /// Whether pictures and videos are taken; else why not.
    pub pictures: Result<(), String>,
    /// Whether audio is taken; else why not.
    pub audio: Result<(), String>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_items: 8, max_frames: 64, max_bytes: 16 << 20, max_pixels: 40_000_000, look: decode::Look::default(), dir: None, files: None,
            max_audio_bytes: 32 << 20, max_audio_seconds: 300.0, pictures: Ok(()), audio: Ok(()) }
    }
}

/// One media item, decoded.
#[derive(Clone, Debug)]
pub enum Item {
    Image(Rgb),
    Video(Video),
    /// A video file, probed; the family decodes the frames it samples.
    Clip(clip::Clip),
    Audio(sound::Sound),
}

#[derive(Clone, Debug)]
pub struct Video {
    pub frames: Vec<Rgb>,
    /// The clip's frame rate, when the caller gave it.
    pub fps: Option<f64>,
    /// Each frame's time in seconds and the clip's length, when given instead.
    pub timestamps: Option<Vec<f64>>,
    pub duration: Option<f64>,
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Invalid(msg.into()))
}

/// The media part of `GET /v1/capabilities` for a model that takes pictures (`most` a request, when its release says),
/// and video if `video`.
pub fn capabilities(l: &Limits, most: Option<usize>, video: bool) -> Value {
    if let Err(why) = &l.pictures {
        return json!({"served": false, "why": why});
    }
    let mut forms = vec!["data URL", "base64"];
    if l.dir.is_some() {
        forms.push("path under the media folder");
    }
    let mut out = json!({
        "served": true, "kinds": ["image"], "forms": forms, "max_items": most.map_or(l.max_items, |n| n.min(l.max_items)),
        "max_bytes": l.max_bytes, "max_pixels": l.max_pixels, "pictures": ["PNG", "JPEG"], "video": false, "audio": false,
    });
    if video {
        out["kinds"] = json!(["image", "video"]);
        out["max_frames"] = l.max_frames.into();
        out["video"] = match &l.files {
            Some(f) => json!({
                "forms": ["frames with fps", "a video file"], "containers": ["MP4 / MOV", "WebM / Matroska"], "codecs": clip::CODECS,
                "max_bytes": f.max_bytes, "max_seconds": f.max_seconds,
            }),
            None => json!({"forms": ["frames with fps"]}),
        };
    }
    out
}

/// Standard base64 (RFC 4648), padded, no line breaks: what Python's
/// `b64decode(validate=True)` takes.
pub fn base64(text: &str) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if b.is_empty() || b.len() % 4 != 0 {
        return None;
    }
    let pad = b.iter().rev().take_while(|c| **c == b'=').count();
    if pad > 2 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (n, quad) in b.chunks_exact(4).enumerate() {
        let last = n + 1 == b.len() / 4;
        let mut acc = 0u32;
        for (i, c) in quad.iter().enumerate() {
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' if last && i >= 4 - pad => 0,
                _ => return None,
            };
            acc = (acc << 6) | v as u32;
        }
        out.extend_from_slice(&acc.to_be_bytes()[1..]);
    }
    out.truncate(out.len() - pad);
    Some(out)
}

/// A kind of file as refusals name it: what one is called and a data URL's type.
type Named = (&'static str, &'static str);
const PICTURE: Named = ("picture", "image/png");
const VIDEO: Named = ("video file", "video/mp4");
const CLIP: Named = ("audio clip", "audio/wav");

/// The bytes of an inline file: a `data:<type>;base64,` URL or bare base64.
fn inline(text: &str, max_bytes: usize, (kind, mime): Named, what: &str) -> Result<Vec<u8>, Refusal> {
    let body = match text.strip_prefix("data:") {
        Some(rest) => {
            let Some((header, body)) = rest.split_once(',') else {
                return invalid(format!("{what}: a data URL is `data:{mime};base64,<data>`"));
            };
            if !header.ends_with(";base64") {
                return invalid(format!("{what}: a data URL must be base64 (`data:{mime};base64,<data>`)"));
            }
            body
        }
        None => text,
    };
    // 4 characters hold 3 bytes: refuse before decoding what cannot fit
    if body.len() / 4 * 3 > max_bytes + 3 {
        return invalid(format!("{what}: larger than the {max_bytes} bytes this server takes for one {kind}"));
    }
    match base64(body) {
        Some(bytes) if bytes.len() <= max_bytes => Ok(bytes),
        Some(_) => invalid(format!("{what}: larger than the {max_bytes} bytes this server takes for one {kind}")),
        None => invalid(format!("{what}: not valid base64 (standard alphabet, padded, no line breaks)")),
    }
}

/// Whether `text` starts with a URL scheme (`http:`, `file:`, ...) or a network path.
fn has_scheme(text: &str) -> bool {
    if text.starts_with("//") || text.starts_with("\\\\") {
        return true;
    }
    let head: &str = text.split([':', '/', '\\']).next().unwrap_or("");
    text[head.len()..].starts_with(':') && head.len() > 1 && head.chars().all(|c| c.is_ascii_alphanumeric() || "+.-".contains(c))
}

/// A file under the media folder, resolved and confined. One message for
/// every failure: it does not say whether a file exists outside the folder.
fn in_dir(path: &str, limits: &Limits, what: &str, kind: &str, max_bytes: usize) -> Result<PathBuf, Refusal> {
    let Some(dir) = &limits.dir else {
        return invalid(format!("{what}: file paths are not taken by this server (it was started without --media-dir); send the {kind} inline as a data URL"));
    };
    let refuse = || invalid(format!("{what}: the path must name a readable {kind} file inside the server's media folder"));
    let rel = Path::new(path);
    if path.is_empty() || path.contains('\0') || rel.is_absolute() || has_scheme(path) {
        return refuse();
    }
    let (Ok(root), Ok(full)) = (dir.canonicalize(), dir.join(rel).canonicalize()) else {
        return refuse();
    };
    if !full.starts_with(&root) || !full.is_file() {
        return refuse();
    }
    match std::fs::metadata(&full) {
        Ok(m) if m.len() as usize <= max_bytes => Ok(full),
        Ok(_) => invalid(format!("{what}: larger than the {max_bytes} bytes this server takes for one {kind}")),
        Err(_) => refuse(),
    }
}

fn from_dir(path: &str, limits: &Limits, what: &str) -> Result<Vec<u8>, Refusal> {
    let full = in_dir(path, limits, what, "picture", limits.max_bytes)?;
    std::fs::read(&full).or_else(|_| invalid(format!("{what}: the path must name a readable picture file inside the server's media folder")))
}

/// A video file from its JSON: `data` (a data URL or base64) or `path`.
fn video_file(o: &Map<String, Value>, limits: &Limits, what: &str) -> Result<clip::Clip, Refusal> {
    let Some(files) = &limits.files else {
        return invalid(format!(
            "{what}: this server takes a video as its frames, {{\"type\": \"video\", \"fps\": 30, \"frames\": [<picture>, ...]}}; it was started without a video decoder (--ffmpeg) and does not decode video files"
        ));
    };
    let given: Vec<&str> = ["data", "data_base64", "base64", "url", "video_url", "video", "path"].into_iter().filter(|k| o.contains_key(*k)).collect();
    let [key] = given.as_slice() else {
        return invalid(format!("{what}: give exactly one of \"frames\", \"data\" (a video file as a data URL or base64) or \"path\""));
    };
    let Some(text) = o[*key].as_str().or_else(|| o[*key].get("url").and_then(Value::as_str)) else {
        return invalid(format!("{what}: {key:?} is text"));
    };
    if !text.starts_with("data:") && has_scheme(text) {
        return invalid(format!("{what}: this server does not fetch URLs; send the video inline as a data URL (`data:video/mp4;base64,<data>`)"));
    }
    let clip = if *key == "path" {
        let full = in_dir(text, limits, what, "video", files.max_bytes)?;
        clip::Clip::from_path(&full, files, limits.max_pixels)
    } else {
        let bytes = inline(text, files.max_bytes, VIDEO, what)?;
        clip::Clip::from_bytes(&bytes, files, limits.max_pixels)
    };
    clip.map_err(|e| Refusal::Invalid(format!("{what}: {e}")))
}

/// One picture from its JSON: a string (a data URL or base64), or an object
/// with `data` / `data_base64` / `base64` / `url` / `image_url` (inline only)
/// or `path`.
fn picture(v: &Value, limits: &Limits, what: &str) -> Result<Rgb, Refusal> {
    let remote = |s: &str| -> Result<(), Refusal> {
        if !s.starts_with("data:") && has_scheme(s) {
            return invalid(format!("{what}: this server does not fetch URLs; send the picture inline as a data URL (`data:image/png;base64,<data>`)"));
        }
        Ok(())
    };
    let bytes = match v {
        Value::String(s) => {
            remote(s)?;
            inline(s, limits.max_bytes, PICTURE, what)?
        }
        Value::Object(o) => {
            let text = |k: &str| o.get(k).and_then(|x| x.as_str().or_else(|| x.get("url").and_then(Value::as_str)));
            let given: Vec<&str> = ["data", "data_base64", "base64", "url", "image_url", "image", "path"].into_iter().filter(|k| o.contains_key(*k)).collect();
            match given.as_slice() {
                ["path"] => match o["path"].as_str() {
                    Some(p) => {
                        remote(p)?;
                        from_dir(p, limits, what)?
                    }
                    None => return invalid(format!("{what}: \"path\" is text")),
                },
                [k] => match text(k) {
                    Some(s) => {
                        remote(s)?;
                        inline(s, limits.max_bytes, PICTURE, what)?
                    }
                    None => return invalid(format!("{what}: {k:?} holds a data URL or base64 text")),
                },
                _ => return invalid(format!("{what}: give exactly one of \"data\" (a data URL or base64) or \"path\"")),
            }
        }
        _ => return invalid(format!("{what}: a picture is a data URL, or an object such as {{\"type\": \"image\", \"data\": \"data:image/png;base64,...\"}}")),
    };
    decode::decode(&bytes, limits.max_pixels, limits.look).map_err(|e| Refusal::Invalid(format!("{what}: {e}")))
}

fn number(o: &Map<String, Value>, key: &str, what: &str) -> Result<Option<f64>, Refusal> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64().filter(|f| f.is_finite() && *f > 0.0) {
            Some(f) if !v.is_boolean() => Ok(Some(f)),
            _ => invalid(format!("{what}: {key:?} is a positive number")),
        },
    }
}

fn video(o: &Map<String, Value>, limits: &Limits, what: &str) -> Result<Video, Refusal> {
    let source = o.get("frames").or_else(|| o.get("video").filter(|v| v.is_array()));
    let Some(frames) = source.and_then(Value::as_array) else {
        return invalid(format!(
            "{what}: this server takes a video as its frames, {{\"type\": \"video\", \"fps\": 30, \"frames\": [<picture>, ...]}}; it does not decode video files"
        ));
    };
    if ["data", "data_base64", "base64", "url", "video_url", "path"].iter().any(|k| o.contains_key(*k)) {
        return invalid(format!("{what}: give exactly one of \"frames\", \"data\" (a video file as a data URL or base64) or \"path\""));
    }
    if frames.is_empty() {
        return invalid(format!("{what}: a video needs at least one frame"));
    }
    if frames.len() > limits.max_frames {
        return invalid(format!("{what}: {} frames; this server takes at most {} a video", frames.len(), limits.max_frames));
    }
    let timestamps = match o.get("timestamps") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let t: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(|x| x.as_f64().filter(|f| f.is_finite() && *f >= 0.0)).collect());
            match t {
                Some(t) if t.len() == frames.len() => Some(t),
                _ => return invalid(format!("{what}: \"timestamps\" holds one time in seconds for every frame")),
            }
        }
    };
    // no release blends or turns a video's frames
    let limits = &Limits { look: decode::Look::default(), ..limits.clone() };
    let decoded = frames.iter().enumerate().map(|(i, f)| picture(f, limits, &format!("{what}, frame {i}"))).collect::<Result<Vec<_>, _>>()?;
    Ok(Video { frames: decoded, fps: number(o, "fps", what)?, timestamps, duration: number(o, "duration", what)? })
}

/// Whether a media item is audio: by its type, by the key that holds it, or
/// by its data URL's label.
fn is_audio(v: &Value) -> bool {
    let labelled = |v: &Value| v.as_str().is_some_and(|s| s.get(..11).is_some_and(|h| h.eq_ignore_ascii_case("data:audio/")));
    match v {
        Value::Object(o) => {
            o.get("type").and_then(Value::as_str).is_some_and(|t| AUDIO.contains(&t))
                || AUDIO.iter().any(|k| o.contains_key(*k))
                || o.values().any(|x| labelled(x) || x.get("url").is_some_and(labelled))
        }
        other => labelled(other),
    }
}

/// The names an audio clip goes by, as an item's type or key and as a list of its own in a request.
const AUDIO: [&str; 5] = ["audio", "audios", "audio_url", "input_audio", "sampling_rate"];

/// Refuses, naming the place, a request that carries audio anywhere media may
/// be when this server takes none: said before anything about pictures, and
/// never left out, since an answer that ignored a clip would look like one
/// that heard it.
fn refuse_audio(body: &Map<String, Value>, why: &str) -> Result<(), Refusal> {
    let refuse = |what: String| invalid(format!("{what}: audio is not served: {why}"));
    if let Some(k) = AUDIO.iter().find(|k| named(body.get(**k))) {
        return refuse(format!("\"{k}\""));
    }
    for key in ["media", "images", "videos"] {
        if let Some(i) = body.get(key).and_then(Value::as_array).and_then(|a| a.iter().position(is_audio)) {
            return refuse(format!("{key}[{i}]"));
        }
    }
    Ok(())
}

/// One audio clip from its JSON: a string (a data URL or base64), an object
/// with `data` / `data_base64` / `base64` / `url` / `audio` / `audio_url`
/// (inline only) or `path`, or `{"input_audio": {"data": ..., "format": ...}}`.
/// The format is told by the file's bytes, not by what the request calls it.
fn audio_clip(v: &Value, limits: &Limits, what: &str) -> Result<sound::Sound, Refusal> {
    if let Err(why) = &limits.audio {
        return invalid(format!("{what}: audio is not served: {why}"));
    }
    const FORM: &str = "{\"type\": \"audio\", \"data\": \"data:audio/wav;base64,...\"}";
    let (key, text) = match v {
        Value::String(s) => ("data", s.as_str()),
        Value::Object(o) => {
            let given: Vec<&str> = ["data", "data_base64", "base64", "url", "audio", "audio_url", "input_audio", "path"].into_iter().filter(|k| o.contains_key(*k)).collect();
            let [key] = given.as_slice() else {
                return invalid(format!("{what}: give exactly one of \"data\" (an audio file as a data URL or base64) or \"path\""));
            };
            let inner = &o[*key];
            if inner.is_array() {
                return invalid(format!("{what}: a waveform's numbers are not taken; send the clip as a WAV file, {FORM}"));
            }
            match inner.as_str().or_else(|| inner.get("url").and_then(Value::as_str)).or_else(|| inner.get("data").and_then(Value::as_str)) {
                Some(s) => (*key, s),
                None => return invalid(format!("{what}: {key:?} holds a data URL or base64 text")),
            }
        }
        _ => return invalid(format!("{what}: an audio clip is a data URL, or an object such as {FORM}")),
    };
    if !text.starts_with("data:") && has_scheme(text) {
        return invalid(format!("{what}: this server does not fetch URLs; send the clip inline as a data URL (`data:audio/wav;base64,<data>`)"));
    }
    let bounds = sound::Bounds { max_seconds: limits.max_audio_seconds };
    let sound = if key == "path" {
        let full = in_dir(text, limits, what, "audio", limits.max_audio_bytes)?;
        sound::Sound::from_path(&full, limits.files.as_ref(), bounds)
    } else {
        sound::Sound::from_bytes(&inline(text, limits.max_audio_bytes, CLIP, what)?, limits.files.as_ref(), bounds)
    };
    sound.map_err(|e| Refusal::Invalid(format!("{what}: {e}")))
}

/// A question asked aloud: its `instructions` as an audio item.
pub fn spoken(v: &Value, limits: &Limits, what: &str) -> Result<sound::Sound, Refusal> {
    if !is_audio(v) {
        return invalid(format!("{what}: a question is text, or an audio clip: {{\"type\": \"audio\", \"data\": \"data:audio/wav;base64,...\"}}"));
    }
    audio_clip(v, limits, what)
}

fn item(v: &Value, kind: Option<&str>, limits: &Limits, what: &str) -> Result<Item, Refusal> {
    let named = v.get("type").and_then(Value::as_str);
    if matches!(named, Some("audio" | "audio_url" | "input_audio")) || (named.is_none() && (kind == Some("audio") || is_audio(v))) {
        return Ok(Item::Audio(audio_clip(v, limits, what)?));
    }
    if let Err(why) = &limits.pictures {
        return invalid(why.clone());
    }
    match named.or(kind) {
        Some("video") => match v.as_object() {
            Some(o) if o.contains_key("frames") || o.get("video").is_some_and(Value::is_array) => Ok(Item::Video(video(o, limits, what)?)),
            Some(o) => Ok(Item::Clip(video_file(o, limits, what)?)),
            // a bare string in `videos` is a video file inline
            None if v.is_string() => {
                let mut o = Map::new();
                o.insert("data".into(), v.clone());
                Ok(Item::Clip(video_file(&o, limits, what)?))
            }
            None => invalid(format!("{what}: a video is an object with its \"frames\", or with a video file as \"data\" or \"path\"")),
        },
        Some("image" | "image_url") | None => Ok(Item::Image(picture(v, limits, what)?)),
        Some(other) => invalid(format!("{what}: \"type\" {other:?} is not a media type (image, video, audio)")),
    }
}

/// A request body's media, decoded, in order: `media`, or the items of
/// `images`, then those of `videos`, then those of `audios`. Empty when the request has none.
pub fn parse(body: &Map<String, Value>, limits: &Limits) -> Result<Vec<Item>, Refusal> {
    if let Err(why) = &limits.audio {
        refuse_audio(body, why)?;
    }
    if let Some(k) = AUDIO.iter().find(|k| **k != "audios" && named(body.get(**k))) {
        return invalid(format!("\"{k}\": audio clips are items of \"media\" ({{\"type\": \"audio\", \"data\": ...}}) or of \"audios\""));
    }
    let list = |key: &str| -> Result<&[Value], Refusal> {
        match body.get(key) {
            None | Some(Value::Null) => Ok(&[]),
            Some(Value::Array(a)) => Ok(a.as_slice()),
            Some(_) => invalid(format!("\"{key}\" is a list")),
        }
    };
    let (media, images, videos, audios) = (list("media")?, list("images")?, list("videos")?, list("audios")?);
    if !media.is_empty() && !(images.is_empty() && videos.is_empty() && audios.is_empty()) {
        return invalid("give \"media\", or \"images\", \"videos\" and \"audios\", not both");
    }
    let count = media.len() + images.len() + videos.len() + audios.len();
    if count > limits.max_items {
        return invalid(format!("{count} media items; this server takes at most {} a request", limits.max_items));
    }
    let mut out = Vec::with_capacity(count);
    for (i, v) in media.iter().enumerate() {
        out.push(item(v, None, limits, &format!("media[{i}]"))?);
    }
    for (i, v) in images.iter().enumerate() {
        out.push(item(v, Some("image"), limits, &format!("images[{i}]"))?);
    }
    for (i, v) in videos.iter().enumerate() {
        out.push(item(v, Some("video"), limits, &format!("videos[{i}]"))?);
    }
    for (i, v) in audios.iter().enumerate() {
        out.push(item(v, Some("audio"), limits, &format!("audios[{i}]"))?);
    }
    Ok(out)
}

/// Whether a request body names any media.
pub fn present(body: &Map<String, Value>) -> bool {
    ["media", "images", "videos"].iter().chain(&AUDIO).any(|k| named(body.get(*k)))
}

fn named(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn message(r: Result<Vec<Item>, Refusal>) -> String {
        match r {
            Err(Refusal::Invalid(m)) => m,
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("accepted"),
        }
    }

    /// A 2 x 1 PNG, 8-bit RGB: a red and a blue pixel.
    pub(crate) fn tiny_png() -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, 2, 1);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Eight);
            let mut w = e.write_header().unwrap();
            w.write_image_data(&[255, 0, 0, 0, 0, 255]).unwrap();
        }
        out
    }

    pub(crate) fn b64(bytes: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in bytes.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for i in 0..4 {
                s.push(if i <= c.len() { T[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
            }
        }
        s
    }

    #[test]
    fn base64_is_strict() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVsbG8h").unwrap(), b"hello!");
        assert_eq!(base64("aA==").unwrap(), b"h");
        for bad in ["", "aGVsbG8", "aGVs\nbG8=", "a===", "aGV=bG8=", "aGVsbG8-"] {
            assert!(base64(bad).is_none(), "{bad:?}");
        }
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(base64(&b64(&all)).unwrap(), all);
    }

    #[test]
    fn pictures_come_inline() {
        let limits = Limits::default();
        let data = b64(&tiny_png());
        for media in [
            json!([format!("data:image/png;base64,{data}")]),
            json!([data]),
            json!([{"type": "image", "data": format!("data:image/png;base64,{data}")}]),
            json!([{"type": "image", "base64": data}]),
            json!([{"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}}]),
        ] {
            let body = json!({"media": media});
            let items = parse(body.as_object().unwrap(), &limits).unwrap();
            let Item::Image(p) = &items[0] else { panic!() };
            assert_eq!((p.width, p.height, p.px.as_slice()), (2, 1, &[255u8, 0, 0, 0, 0, 255][..]));
        }
        let body = json!({"images": [data], "videos": [{"fps": 2, "frames": [data, data]}]});
        let items = parse(body.as_object().unwrap(), &limits).unwrap();
        assert!(matches!(&items[1], Item::Video(v) if v.frames.len() == 2 && v.fps == Some(2.0)));
    }

    #[test]
    fn nothing_is_fetched_and_paths_need_the_option() {
        let limits = Limits::default();
        let refuse = |media: Value| message(parse(json!({"media": media}).as_object().unwrap(), &limits));
        for url in ["http://169.254.169.254/latest/meta-data", "https://example.com/a.png", "file:///etc/passwd", "ftp://h/x", "//host/share/a.png", "gopher://h"] {
            assert!(refuse(json!([url])).contains("does not fetch URLs"), "{url}");
            assert!(refuse(json!([{"type": "image", "url": url}])).contains("does not fetch URLs"), "{url}");
            assert!(refuse(json!([{"type": "image", "path": url}])).contains("does not fetch URLs"), "{url}");
            assert!(refuse(json!([{"type": "image_url", "image_url": {"url": url}}])).contains("does not fetch URLs"), "{url}");
        }
        assert!(refuse(json!([{"type": "image", "path": "a.png"}])).contains("--media-dir"));
        assert!(refuse(json!([{"type": "video", "path": "a.mp4"}])).contains("does not decode video files"));
        assert!(refuse(json!([{"type": "audio", "path": "a.wav"}])).contains("--media-dir"));
        assert!(refuse(json!([{"type": "image", "data": "x", "path": "y"}])).contains("exactly one"));
        assert!(refuse(json!(["not base64!"])).contains("base64"));
        assert!(refuse(json!([b64(b"plain text, not a picture")])).contains("neither PNG nor JPEG"));
    }

    #[test]
    fn paths_stay_inside_the_media_folder() {
        let root = std::env::temp_dir().join(format!("glint-media-test-{}", std::process::id()));
        let inside = root.join("served");
        std::fs::create_dir_all(inside.join("sub")).unwrap();
        std::fs::write(inside.join("sub/a.png"), tiny_png()).unwrap();
        std::fs::write(root.join("secret.png"), tiny_png()).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("secret.png"), inside.join("link.png")).unwrap();
        let limits = Limits { dir: Some(inside.clone()), ..Limits::default() };
        let get = |p: &str| parse(json!({"media": [{"type": "image", "path": p}]}).as_object().unwrap(), &limits);
        assert!(get("sub/a.png").is_ok());
        assert!(get("sub/../sub/a.png").is_ok(), "a path that resolves inside is fine");
        let outside = [
            "../secret.png".to_string(),
            "sub/../../secret.png".to_string(),
            root.join("secret.png").display().to_string(),
            "link.png".to_string(),
            "missing.png".to_string(),
            "sub".to_string(),
            String::new(),
        ];
        let mut messages = std::collections::BTreeSet::new();
        for p in &outside {
            messages.insert(message(get(p)));
        }
        assert_eq!(messages.len(), 1, "one message whatever the reason: {messages:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn video_files_need_the_decoder_and_stay_local() {
        let refuse = |media: Value, limits: &Limits| message(parse(json!({"media": media}).as_object().unwrap(), limits));
        let none = Limits::default();
        assert!(refuse(json!([{"type": "video", "data": b64(b"\0\0\0\x20ftypisom")}]), &none).contains("--ffmpeg"));
        assert!(message(parse(json!({"videos": [b64(b"\0\0\0\x20ftypisom")]}).as_object().unwrap(), &none)).contains("--ffmpeg"));
        // with a decoder named: still nothing fetched, one source an item, and only the two containers, told by the bytes
        let with = Limits { files: Some(clip::Files::new(PathBuf::from("/nonexistent/ffmpeg"))), ..Limits::default() };
        for url in ["http://169.254.169.254/x.mp4", "https://example.com/a.mp4", "file:///etc/passwd", "rtsp://h/x", "concat:a|b"] {
            assert!(refuse(json!([{"type": "video", "data": url}]), &with).contains("does not fetch URLs"), "{url}");
            assert!(refuse(json!([{"type": "video", "path": url}]), &with).contains("does not fetch URLs"), "{url}");
            assert!(refuse(json!([{"type": "video", "video_url": {"url": url}}]), &with).contains("does not fetch URLs"), "{url}");
        }
        assert!(refuse(json!([{"type": "video", "path": "a.mp4"}]), &with).contains("--media-dir"));
        assert!(refuse(json!([{"type": "video", "path": "a.mp4", "data": "x"}]), &with).contains("exactly one"));
        assert!(refuse(json!([{"type": "video", "path": "a.mp4", "frames": ["x"]}]), &with).contains("exactly one"));
        assert!(refuse(json!([{"type": "video"}]), &with).contains("exactly one"));
        for not_video in [&b"#EXTM3U\n#EXTINF:1,\nhttp://h/x.ts\n"[..], b"ffconcat version 1.0\nfile /etc/passwd\n", b"\x89PNG\r\n\x1a\n"] {
            let said = refuse(json!([{"type": "video", "data": b64(not_video)}]), &with);
            assert!(said.contains("MP4 / MOV or WebM / Matroska"), "{said}");
        }
        let small = Limits { files: Some(clip::Files { max_bytes: 16, ..clip::Files::new(PathBuf::from("/nonexistent/ffmpeg")) }), ..Limits::default() };
        assert!(refuse(json!([{"type": "video", "data": b64(&[0u8; 64])}]), &small).contains("one video file"));
    }

    #[test]
    fn audio_is_refused_wherever_it_is_put_when_it_is_not_served() {
        let png = b64(&tiny_png());
        let refuse = |body: Value| {
            let o = body.as_object().unwrap();
            assert!(present(o), "{body}");
            let said = message(parse(o, &Limits { audio: Err("no encoder".into()), ..Limits::default() }));
            assert!(said.contains("audio is not served: no encoder"), "{body}: {said}");
            said
        };
        for clip in [
            json!({"type": "audio", "path": "call.wav"}),
            json!({"type": "audio", "audio": [0.0, 0.1], "sampling_rate": 16000}),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
            json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}),
            json!({"audio": "UklGRg=="}),
            json!({"type": "image", "data": "data:audio/wav;base64,UklGRg=="}),
            json!({"url": {"url": "data:audio/wav;base64,UklGRg=="}}),
            json!("data:audio/wav;base64,UklGRg=="),
            json!("DATA:Audio/mpeg;base64,UklGRg=="),
        ] {
            assert!(refuse(json!({"media": [png, clip]})).starts_with("media[1]"));
            assert!(refuse(json!({"images": [clip]})).starts_with("images[0]"));
            assert!(refuse(json!({"videos": [clip]})).starts_with("videos[0]"));
            assert!(refuse(json!({"audio": clip})).starts_with("\"audio\""));
        }
        assert!(refuse(json!({"media": [png], "audios": ["UklGRg=="]})).starts_with("\"audios\""));
        for none in [json!({}), json!({"audio": null}), json!({"audio": [], "media": []}), json!({"state": {"type": "audio", "audio": "x"}})] {
            assert!(!present(none.as_object().unwrap()) && refuse_audio(none.as_object().unwrap(), "").is_ok(), "{none}");
        }
        // the word in a picture's path or name is not audio, nor is text that is no data URL
        for fine in [json!({"type": "image", "path": "audio/data.png"}), json!("d\u{e9}t\u{e9}audio\u{e9}\u{e9}")] {
            assert!(refuse_audio(json!({"media": [fine]}).as_object().unwrap(), "").is_ok());
        }
    }

    #[test]
    fn audio_clips_come_inline_in_every_form() {
        let limits = Limits::default();
        let wav = b64(&sound::tests::wav_file(1, 1, 8000, 16, &[0, 64, 0, 192]));
        let url = format!("data:audio/wav;base64,{wav}");
        let clips = [
            json!(url),
            json!({"type": "audio", "data": url}),
            json!({"type": "audio", "audio": wav, "sampling_rate": 8000}),
            json!({"audio": wav}),
            json!({"type": "audio_url", "audio_url": {"url": url}}),
            json!({"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}),
        ];
        let is_it = |i: &Item| matches!(i, Item::Audio(s) if s.rate == 8000 && s.samples == [0.5, -0.5]);
        for c in &clips {
            assert!(is_it(&parse(json!({"media": [c]}).as_object().unwrap(), &limits).unwrap()[0]), "{c}");
            assert!(spoken(c, &limits, "q").is_ok(), "{c}");
        }
        // in a list of its own, after the pictures, where bare base64 is a clip
        let items = parse(json!({"audios": [wav], "images": [b64(&tiny_png())]}).as_object().unwrap(), &limits).unwrap();
        assert!(matches!(items[0], Item::Image(_)) && is_it(&items[1]));
        let refuse = |clip: Value, l: &Limits| message(parse(json!({"media": [clip]}).as_object().unwrap(), l));
        for u in ["https://example.com/a.wav", "file:///etc/passwd", "//host/a.wav"] {
            assert!(refuse(json!({"type": "audio", "data": u}), &limits).contains("does not fetch URLs"));
            assert!(refuse(json!({"type": "audio", "path": u}), &limits).contains(if u.starts_with("//") { "fetch" } else { "fetch URLs" }));
            assert!(refuse(json!({"type": "audio_url", "audio_url": {"url": u}}), &limits).contains("does not fetch URLs"));
        }
        assert!(refuse(json!({"type": "audio", "audio": [0.0, 0.1], "sampling_rate": 16000}), &limits).contains("WAV"));
        assert!(refuse(json!({"type": "audio", "data": wav, "path": "a.wav"}), &limits).contains("exactly one"));
        assert!(refuse(json!({"type": "audio"}), &limits).contains("exactly one"));
        assert!(refuse(json!({"type": "audio", "data": wav}), &Limits { max_audio_bytes: 40, ..limits.clone() }).contains("one audio clip"));
        assert!(refuse(json!({"type": "audio", "data": wav}), &Limits { max_audio_seconds: 1e-4, ..limits.clone() }).contains("seconds long"));
        assert!(message(parse(json!({"audio": wav}).as_object().unwrap(), &limits)).contains("\"audios\""));
        assert!(message(parse(json!({"media": [wav], "audios": [wav]}).as_object().unwrap(), &limits)).contains("not both"));
        assert!(matches!(spoken(&json!({"type": "image", "data": wav}), &limits, "q"), Err(Refusal::Invalid(m)) if m.contains("an audio clip")));
        // audio without a vision tower, and the other way round
        let deaf = Limits { pictures: Err("no tower".into()), ..Limits::default() };
        assert!(parse(json!({"media": [clips[1]]}).as_object().unwrap(), &deaf).is_ok());
        assert!(message(parse(json!({"media": [b64(&tiny_png())]}).as_object().unwrap(), &deaf)).contains("no tower"));
    }

    #[test]
    fn limits_are_refusals() {
        let data = b64(&tiny_png());
        let few = Limits { max_items: 1, ..Limits::default() };
        assert!(message(parse(json!({"media": [data, data]}).as_object().unwrap(), &few)).contains("at most 1"));
        let small = Limits { max_bytes: 16, ..Limits::default() };
        assert!(message(parse(json!({"media": [data]}).as_object().unwrap(), &small)).contains("larger than the 16 bytes"));
        let narrow = Limits { max_pixels: 1, ..Limits::default() };
        assert!(message(parse(json!({"media": [data]}).as_object().unwrap(), &narrow)).contains("at most 1 pixels"));
        let short = Limits { max_frames: 1, ..Limits::default() };
        assert!(message(parse(json!({"media": [{"type": "video", "frames": [data, data]}]}).as_object().unwrap(), &short)).contains("at most 1 a video"));
        assert!(message(parse(json!({"media": [data], "images": [data]}).as_object().unwrap(), &Limits::default())).contains("not both"));
        assert!(message(parse(json!({"media": "x"}).as_object().unwrap(), &Limits::default())).contains("is a list"));
    }

    #[test]
    fn a_truncated_picture_is_refused_not_fatal() {
        let png = tiny_png();
        let cut = b64(&png[..png.len() - 20]);
        assert!(message(parse(json!({"media": [cut]}).as_object().unwrap(), &Limits::default())).contains("could not be decoded"));
        let fake_jpeg = b64(&[0xff, 0xd8, 0xff, 0xe0, 0, 16, b'J', b'F', b'I', b'F', 0, 1]);
        assert!(message(parse(json!({"media": [fake_jpeg]}).as_object().unwrap(), &Limits::default())).contains("could not be decoded"));
    }
}
