//! Media in a request, the same for every model family: where pictures and
//! video frames may come from, the limits, and decoding to 8-bit RGB.
//!
//! A request names its media in `media` (or `images` and `videos`). A picture
//! is inline (a `data:` URL or base64) or, only when the server was started
//! with a media folder, a file under that folder. Nothing is ever fetched:
//! any URL other than `data:` is refused. A video is its frames, or, when
//! the server was started with `--ffmpeg`, a video file (`clip`).
//!
//! What a family does with the pictures (its processor's sizes, patches and
//! placeholder tokens) is the family's; see `family::d1::vision`.

pub mod clip;
pub mod decode;
pub mod resample;

use crate::contract::Refusal;
pub use resample::Rgb;
use serde_json::{Map, Value};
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
    /// The folder `{"path": ...}` items are read from; None: paths are refused.
    pub dir: Option<PathBuf>,
    /// How video files are decoded; None: a video is taken as its frames only.
    pub files: Option<clip::Files>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_items: 8, max_frames: 64, max_bytes: 16 << 20, max_pixels: 40_000_000, dir: None, files: None }
    }
}

/// One media item, decoded.
#[derive(Clone, Debug)]
pub enum Item {
    Image(Rgb),
    Video(Video),
    /// A video file, probed; the family decodes the frames it samples.
    Clip(clip::Clip),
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

/// The bytes of an inline picture: a `data:<type>;base64,` URL or bare base64.
fn inline(text: &str, limits: &Limits, what: &str) -> Result<Vec<u8>, Refusal> {
    let body = match text.strip_prefix("data:") {
        Some(rest) => {
            let Some((header, body)) = rest.split_once(',') else {
                return invalid(format!("{what}: a data URL is `data:image/png;base64,<data>`"));
            };
            if !header.ends_with(";base64") {
                return invalid(format!("{what}: a data URL must be base64 (`data:image/png;base64,<data>`)"));
            }
            body
        }
        None => text,
    };
    // 4 characters hold 3 bytes: refuse before decoding what cannot fit
    if body.len() / 4 * 3 > limits.max_bytes + 3 {
        return invalid(format!("{what}: larger than the {} bytes this server takes for one picture", limits.max_bytes));
    }
    match base64(body) {
        Some(bytes) if bytes.len() <= limits.max_bytes => Ok(bytes),
        Some(_) => invalid(format!("{what}: larger than the {} bytes this server takes for one picture", limits.max_bytes)),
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
    let wide = Limits { max_bytes: files.max_bytes, ..limits.clone() };
    let clip = if *key == "path" {
        let full = in_dir(text, limits, what, "video", files.max_bytes)?;
        clip::Clip::from_path(&full, files, limits.max_pixels)
    } else {
        let bytes = inline(text, &wide, what).map_err(|e| match e {
            Refusal::Invalid(m) => Refusal::Invalid(m.replace("one picture", "one video file").replace("data:image/png", "data:video/mp4")),
            other => other,
        })?;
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
            inline(s, limits, what)?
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
                        inline(s, limits, what)?
                    }
                    None => return invalid(format!("{what}: {k:?} holds a data URL or base64 text")),
                },
                _ => return invalid(format!("{what}: give exactly one of \"data\" (a data URL or base64) or \"path\"")),
            }
        }
        _ => return invalid(format!("{what}: a picture is a data URL, or an object such as {{\"type\": \"image\", \"data\": \"data:image/png;base64,...\"}}")),
    };
    decode::decode(&bytes, limits.max_pixels).map_err(|e| Refusal::Invalid(format!("{what}: {e}")))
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

/// Refuses a request that carries audio anywhere media may be, naming the
/// place. No model gds serves reads audio, and an answer that ignored a clip
/// would look like one that heard it.
pub fn refuse_audio(body: &Map<String, Value>) -> Result<(), Refusal> {
    let refuse = |what: String| invalid(format!("{what}: audio is not served by gds; send text, pictures or video"));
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

fn item(v: &Value, kind: Option<&str>, limits: &Limits, what: &str) -> Result<Item, Refusal> {
    let named = v.get("type").and_then(Value::as_str);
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
        Some(other) => invalid(format!("{what}: \"type\" {other:?} is not a media type (image, video)")),
    }
}

/// A request body's media, decoded, in order: `media`, or the items of
/// `images` then those of `videos`. Empty when the request has none.
pub fn parse(body: &Map<String, Value>, limits: &Limits) -> Result<Vec<Item>, Refusal> {
    refuse_audio(body)?;
    let list = |key: &str| -> Result<&[Value], Refusal> {
        match body.get(key) {
            None | Some(Value::Null) => Ok(&[]),
            Some(Value::Array(a)) => Ok(a.as_slice()),
            Some(_) => invalid(format!("\"{key}\" is a list")),
        }
    };
    let (media, images, videos) = (list("media")?, list("images")?, list("videos")?);
    if !media.is_empty() && (!images.is_empty() || !videos.is_empty()) {
        return invalid("give \"media\", or \"images\" and \"videos\", not both");
    }
    let count = media.len() + images.len() + videos.len();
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
    Ok(out)
}

/// Whether a request body names any media, audio (which no model here takes) included.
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
        assert!(refuse(json!([{"type": "audio", "path": "a.wav"}])).contains("audio"));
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
    fn audio_is_refused_wherever_it_is_put() {
        let png = b64(&tiny_png());
        let refuse = |body: Value| {
            let o = body.as_object().unwrap();
            assert!(present(o), "{body}");
            let said = message(parse(o, &Limits::default()));
            assert!(said.contains("audio is not served"), "{body}: {said}");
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
            assert!(!present(none.as_object().unwrap()) && refuse_audio(none.as_object().unwrap()).is_ok(), "{none}");
        }
        // the word in a picture's path or name is not audio, nor is text that is no data URL
        for fine in [json!({"type": "image", "path": "audio/data.png"}), json!("d\u{e9}t\u{e9}audio\u{e9}\u{e9}")] {
            assert!(refuse_audio(json!({"media": [fine]}).as_object().unwrap()).is_ok());
        }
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
