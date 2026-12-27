//! A video file: probed and decoded by FFmpeg run as a separate, short-lived
//! process, only when the server was started with `--ffmpeg`.
//!
//! gds does not link a video decoder. A video file is untrusted bytes for
//! some of the largest parsers there are, so they are parsed in a process
//! that is not the server: it gets an empty environment, no standard input,
//! one input file it may open and nothing else (`-protocol_whitelist file`),
//! a demuxer chosen here from the file's first bytes (never FFmpeg's
//! guess, which would take playlists and scripts that name other files and
//! URLs), a wall-clock limit, and a bound on what it may write back. A
//! crash or a hang there is an HTTP 400 here.
//!
//! What is decoded is what the model family's sampler asks for and no more:
//! the file is probed first (frame count, rate, size, codec), the family
//! picks its frame numbers from that, and only those frames are converted
//! and returned. Frame numbers count decoded frames from the start of the
//! stream, as the model releases' own loaders count them.

use super::Rgb;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The video codecs taken; anything else in a file is refused.
pub const CODECS: [&str; 6] = ["h264", "hevc", "vp8", "vp9", "av1", "mpeg4"];

/// How video files are decoded, set by the server's options.
#[derive(Clone, Debug)]
pub struct Files {
    /// The `ffmpeg` program; `ffprobe` is the file beside it.
    pub ffmpeg: PathBuf,
    /// One video file's bytes.
    pub max_bytes: usize,
    /// One video's length in seconds, as its container states it.
    pub max_seconds: f64,
    /// How long one FFmpeg run may take, in seconds, before it is killed.
    pub timeout: f64,
}

impl Files {
    pub fn new(ffmpeg: PathBuf) -> Files {
        Files { ffmpeg, max_bytes: 32 << 20, max_seconds: 300.0, timeout: 60.0 }
    }
    pub(super) fn ffprobe(&self) -> PathBuf {
        self.ffmpeg.with_file_name("ffprobe")
    }
    /// Whether both programs are there to run; said once at startup.
    pub fn check(&self) -> Result<(), String> {
        for p in [self.ffmpeg.clone(), self.ffprobe()] {
            if !p.is_file() {
                return Err(format!("{} is not a file (video files need `ffmpeg` and, beside it, `ffprobe`)", p.display()));
            }
        }
        Ok(())
    }
}

/// The file FFmpeg reads: the caller's bytes in a private folder that goes
/// with the clip, or a file under the server's media folder.
#[derive(Debug)]
pub(super) enum Source {
    Temp(PathBuf),
    Path(PathBuf),
}

impl Source {
    pub(super) fn path(&self) -> PathBuf {
        match self {
            Source::Temp(dir) => dir.join("clip"),
            Source::Path(p) => p.clone(),
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Source::Temp(dir) = self {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// A video file, probed and not yet decoded.
#[derive(Clone, Debug)]
pub struct Clip {
    /// Frames in the stream.
    pub total: usize,
    /// Its average frame rate.
    pub fps: f64,
    pub width: usize,
    pub height: usize,
    pub codec: String,
    demuxer: &'static str,
    source: Arc<Source>,
    files: Files,
}

/// The demuxer for a file, from its first bytes: ISO media (MP4, MOV) or
/// Matroska (MKV, WebM). None for anything else.
pub fn container(head: &[u8]) -> Option<&'static str> {
    if head.len() >= 12 && &head[4..8] == b"ftyp" {
        Some("mov")
    } else if head.len() >= 4 && head[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        Some("matroska")
    } else {
        None
    }
}

/// Run a program to its end within `timeout`, with nothing inherited:
/// its standard output, at most `cap` bytes. None when it failed, ran over
/// the time, or wrote more than `cap`.
pub(super) fn run(program: &Path, args: &[String], cwd: &Path, timeout: f64, cap: usize) -> Option<Vec<u8>> {
    let mut child = Command::new(program)
        .args(args)
        .env_clear()
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut out = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        // one byte past the cap tells an overrun from a full answer
        let _ = out.by_ref().take(cap as u64 + 1).read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + Duration::from_secs_f64(timeout);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline && !reader.is_finished() => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) if reader.is_finished() => {
                // it closed its output, or wrote past the cap: give it a moment to exit, then end it
                std::thread::sleep(Duration::from_millis(200));
                if let Ok(Some(status)) = child.try_wait() {
                    break Some(status);
                }
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let buf = reader.join().ok()?;
    match status {
        Some(s) if s.success() && buf.len() <= cap => Some(buf),
        _ => None,
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A new folder only this user can enter, for one clip.
pub(super) fn private_dir() -> std::io::Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let name = format!("gds-clip-{}-{}-{nanos:09}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed));
    let dir = std::env::temp_dir().join(name);
    // fails if the name exists: nothing another user put there is ever used
    std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
    Ok(dir)
}

impl Clip {
    /// A caller's video bytes.
    pub fn from_bytes(bytes: &[u8], files: &Files, max_pixels: usize) -> Result<Clip, String> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let Some(demuxer) = container(bytes) else {
            return Err("a video file is MP4 / MOV or WebM / Matroska".into());
        };
        let failed = |_| "the server could not store the video to decode it".to_string();
        let dir = private_dir().map_err(failed)?;
        let source = Arc::new(Source::Temp(dir));
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(source.path()).map_err(failed)?;
        f.write_all(bytes).map_err(failed)?;
        drop(f);
        Clip::probe(source, demuxer, files, max_pixels)
    }

    /// A file under the server's media folder (already resolved and confined by the caller).
    pub fn from_path(path: &Path, files: &Files, max_pixels: usize) -> Result<Clip, String> {
        let mut head = [0u8; 12];
        let n = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).map_err(|_| "the path must name a readable video file inside the server's media folder".to_string())?;
        let Some(demuxer) = container(&head[..n]) else {
            return Err("a video file is MP4 / MOV or WebM / Matroska".into());
        };
        Clip::probe(Arc::new(Source::Path(path.to_path_buf())), demuxer, files, max_pixels)
    }

    fn input(&self) -> Vec<String> {
        Self::input_of(self.demuxer, &self.source)
    }

    /// The arguments that name the one input and bar every other: the file
    /// protocol only, the demuxer fixed, no rotation applied.
    fn input_of(demuxer: &str, source: &Source) -> Vec<String> {
        let path = source.path();
        ["-v", "error", "-protocol_whitelist", "file", "-f", demuxer, "-i"].iter().map(|s| s.to_string()).chain([format!("file:{}", path.display())]).collect()
    }

    fn probe(source: Arc<Source>, demuxer: &'static str, files: &Files, max_pixels: usize) -> Result<Clip, String> {
        let unreadable = || "the video could not be read (a damaged file, or no video stream in it)".to_string();
        let mut args = Self::input_of(demuxer, &source);
        args.extend(
            ["-select_streams", "v:0", "-count_packets", "-show_entries", "stream=codec_name,width,height,nb_frames,nb_read_packets,avg_frame_rate", "-of", "json"]
                .iter()
                .map(|s| s.to_string()),
        );
        let cwd = source.path().parent().map_or_else(|| PathBuf::from("/"), Path::to_path_buf);
        let out = run(&files.ffprobe(), &args, &cwd, files.timeout, 1 << 16).ok_or_else(unreadable)?;
        let v: serde_json::Value = serde_json::from_slice(&out).map_err(|_| unreadable())?;
        let s = &v["streams"][0];
        let int = |key: &str| s[key].as_u64().or_else(|| s[key].as_str().and_then(|t| t.parse().ok())).map(|n| n as usize);
        let codec = s["codec_name"].as_str().ok_or_else(unreadable)?.to_string();
        if !CODECS.contains(&codec.as_str()) {
            return Err(format!("video codec `{codec}` is not taken; this server decodes: {}", CODECS.join(", ")));
        }
        let (width, height) = (int("width").ok_or_else(unreadable)?, int("height").ok_or_else(unreadable)?);
        if width == 0 || height == 0 || width.saturating_mul(height) > max_pixels {
            return Err(format!("{width} x {height} frames; this server takes at most {max_pixels} pixels a frame"));
        }
        // the count its container records, as the releases' loaders read it; a container that records none: its packets
        let total = int("nb_frames").filter(|n| *n > 0).or_else(|| int("nb_read_packets")).filter(|n| *n > 0).ok_or_else(unreadable)?;
        let fps = s["avg_frame_rate"]
            .as_str()
            .and_then(|t| t.split_once('/'))
            .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?))
            .filter(|f| f.is_finite() && *f > 0.0)
            .ok_or_else(|| "the video does not state its frame rate".to_string())?;
        if total as f64 / fps > files.max_seconds {
            return Err(format!("the video is {:.0} seconds long; this server takes at most {:.0}", total as f64 / fps, files.max_seconds));
        }
        Ok(Clip { total, fps, width, height, codec, demuxer, source, files: files.clone() })
    }

    /// The frames with these numbers (ascending, distinct), as 8-bit RGB.
    pub fn frames(&self, indices: &[usize]) -> Result<Vec<Rgb>, String> {
        if indices.is_empty() || indices.windows(2).any(|w| w[0] >= w[1]) || indices[indices.len() - 1] >= self.total {
            return Err("frame numbers must be ascending and inside the video".into());
        }
        let picked: Vec<String> = indices.iter().map(|i| format!("eq(n,{i})")).collect();
        let mut args = vec!["-nostdin".to_string(), "-noautorotate".to_string(), "-threads".to_string(), "2".to_string()];
        args.extend(self.input());
        args.extend(
            [
                "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", &format!("select='{}',format=rgb24", picked.join("+")),
                "-sws_flags", "bilinear",
                "-fps_mode", "passthrough",
                "-frames:v", &indices.len().to_string(),
                "-f", "rawvideo", "pipe:1",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        let size = self.width * self.height * 3;
        let cwd = self.source.path().parent().map_or_else(|| PathBuf::from("/"), Path::to_path_buf);
        let out = run(&self.files.ffmpeg, &args, &cwd, self.files.timeout, size * indices.len())
            .ok_or_else(|| "the video could not be decoded (a damaged file, a size that changes mid-stream, or it took too long)".to_string())?;
        if out.len() != size * indices.len() {
            return Err("the video holds fewer frames than its container says".into());
        }
        Ok(out.chunks_exact(size).map(|px| Rgb { width: self.width, height: self.height, px: px.to_vec() }).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_container_is_read_from_the_first_bytes() {
        assert_eq!(container(b"\0\0\0\x20ftypisom\0\0"), Some("mov"));
        assert_eq!(container(&[0x1a, 0x45, 0xdf, 0xa3, 1, 2]), Some("matroska"));
        // what FFmpeg would follow to other files and URLs is never a video here
        assert_eq!(container(b"#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:0\n"), None);
        assert_eq!(container(b"ffconcat version 1.0\nfile /etc/passwd\n"), None);
        assert_eq!(container(b"RIFF\0\0\0\0AVI LIST"), None);
        assert_eq!(container(b""), None);
    }

    #[test]
    fn a_private_folder_is_new_and_closed() {
        use std::os::unix::fs::PermissionsExt;
        let (a, b) = (private_dir().unwrap(), private_dir().unwrap());
        assert_ne!(a, b);
        assert_eq!(std::fs::metadata(&a).unwrap().permissions().mode() & 0o777, 0o700);
        let s = Source::Temp(a.clone());
        std::fs::write(s.path(), b"x").unwrap();
        drop(s);
        assert!(!a.exists(), "the folder goes with the clip");
        std::fs::remove_dir_all(b).unwrap();
    }

    #[test]
    fn a_missing_decoder_is_said_at_startup() {
        let f = Files::new(PathBuf::from("/nonexistent/ffmpeg"));
        assert!(f.check().unwrap_err().contains("ffprobe"));
        assert!(Clip::from_bytes(b"\0\0\0\x20ftypisom\0\0\0\0", &f, 1 << 20).is_err());
    }
}
