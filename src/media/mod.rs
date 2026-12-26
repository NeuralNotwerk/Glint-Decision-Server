//! Media in a request, the same for every model family: where pictures and
//! video frames may come from, the limits, and decoding to 8-bit RGB.
//!
//! A request names its media in `media` (or `images` and `videos`). A picture
//! is inline (a `data:` URL or base64) or, only when the server was started
//! with a media folder, a file under that folder. Nothing is ever fetched:
//! any URL other than `data:` is refused. A video is its frames.
//!
//! What a family does with the pictures (its processor's sizes, patches and
//! placeholder tokens) is the family's; see `family::d1::vision`.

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
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_items: 8, max_frames: 64, max_bytes: 16 << 20, max_pixels: 40_000_000, dir: None }
    }
}

/// One media item, decoded.
#[derive(Clone, Debug)]
pub enum Item {
    Image(Rgb),
    Video(Video),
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

/// A file under the media folder. One message for every failure: it does not
/// say whether a file exists outside the folder.
fn from_dir(path: &str, limits: &Limits, what: &str) -> Result<Vec<u8>, Refusal> {
    let Some(dir) = &limits.dir else {
        return invalid(format!("{what}: file paths are not taken by this server (it was started without --media-dir); send the picture inline as a data URL"));
    };
    let refuse = || invalid(format!("{what}: the path must name a readable picture file inside the server's media folder"));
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
        Ok(m) if m.len() as usize <= limits.max_bytes => {}
        Ok(_) => return invalid(format!("{what}: larger than the {} bytes this server takes for one picture", limits.max_bytes)),
        Err(_) => return refuse(),
    }
    std::fs::read(&full).or_else(|_| refuse())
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

fn item(v: &Value, kind: Option<&str>, limits: &Limits, what: &str) -> Result<Item, Refusal> {
    let named = v.get("type").and_then(Value::as_str);
    match named.or(kind) {
        Some("video") => match v.as_object() {
            Some(o) => Ok(Item::Video(video(o, limits, what)?)),
            None => invalid(format!("{what}: a video is an object with its \"frames\"")),
        },
        Some("audio") => invalid(format!("{what}: audio is not served")),
        Some("image" | "image_url") | None => Ok(Item::Image(picture(v, limits, what)?)),
        Some(other) => invalid(format!("{what}: \"type\" {other:?} is not a media type (image, video)")),
    }
}

/// A request body's media, decoded, in order: `media`, or the items of
/// `images` then those of `videos`. Empty when the request has none.
pub fn parse(body: &Map<String, Value>, limits: &Limits) -> Result<Vec<Item>, Refusal> {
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

/// Whether a request body names any media.
pub fn present(body: &Map<String, Value>) -> bool {
    ["media", "images", "videos"].iter().any(|k| matches!(body.get(*k), Some(Value::Array(a)) if !a.is_empty()) || matches!(body.get(*k), Some(v) if !v.is_null() && !v.is_array()))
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
