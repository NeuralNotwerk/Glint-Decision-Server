//! Audio clips: a WAV file read here, or another format decoded by FFmpeg in
//! a process of its own (`clip`), to one channel of float32 samples at the
//! clip's own rate; and the resampler.
//!
//! WAV is read by hand: a header of a few chunks around plain samples. A
//! codec (MP3, FLAC, AAC, Opus, Vorbis) is only ever decoded outside the
//! server, under the rules of `clip`: the demuxer comes from the file's
//! first bytes and never from a guess, one input file, no network, an empty
//! environment, a time limit and a bound on the output.
//!
//! What a family makes of the samples (its rate, its spectrogram) is the
//! family's; see `family::d1::mel`.

use super::clip::{private_dir, run, Files, Source};
use std::io::Read;
use std::path::{Path, PathBuf};

/// The audio codecs FFmpeg is asked for; anything else in a file is refused.
pub const CODECS: [&str; 12] =
    ["mp3", "aac", "flac", "opus", "vorbis", "alac", "pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be", "pcm_s32le", "pcm_f32le"];

/// Sampling rates taken, in Hz.
pub const RATES: std::ops::RangeInclusive<u32> = 1_000..=192_000;
const MAX_CHANNELS: usize = 8;
/// Most bytes one clip may decode to, whatever its length says.
const MAX_DECODED: usize = 1 << 29;

/// One clip, mixed to one channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    pub samples: Vec<f32>,
    pub rate: u32,
}

/// What is taken of one clip.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub max_seconds: f64,
}

impl Sound {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }

    /// Interleaved float samples to one channel: the channels' mean, in
    /// float32, as the model releases mix them.
    fn mixed(interleaved: impl ExactSizeIterator<Item = f32>, channels: usize, rate: u32, bounds: Bounds) -> Result<Sound, String> {
        let frames = interleaved.len() / channels;
        if frames == 0 {
            return Err("the clip holds no samples".into());
        }
        check_length(frames as f64 / rate as f64, bounds)?;
        let mut samples = vec![0f32; frames];
        for (i, v) in interleaved.take(frames * channels).enumerate() {
            if !v.is_finite() {
                return Err("the clip holds a sample that is not a number".into());
            }
            samples[i / channels] += v;
        }
        if channels > 1 {
            samples.iter_mut().for_each(|s| *s /= channels as f32);
        }
        Ok(Sound { samples, rate })
    }

    /// A clip's file bytes.
    pub fn from_bytes(bytes: &[u8], files: Option<&Files>, bounds: Bounds) -> Result<Sound, String> {
        if is_wav(bytes) {
            return wav(bytes, bounds);
        }
        let demuxer = container(bytes).ok_or_else(unknown)?;
        let files = files.ok_or_else(no_decoder)?;
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let failed = |_| "the server could not store the clip to decode it".to_string();
        let source = Source::Temp(private_dir().map_err(failed)?);
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(source.path()).map_err(failed)?;
        f.write_all(bytes).map_err(failed)?;
        drop(f);
        decoded(&source, demuxer, files, bounds)
    }

    /// A file under the server's media folder (already resolved, confined and its size checked by the caller).
    pub fn from_path(path: &Path, files: Option<&Files>, bounds: Bounds) -> Result<Sound, String> {
        let unreadable = |_| "the path must name a readable audio file inside the server's media folder".to_string();
        let mut head = [0u8; 12];
        let n = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).map_err(unreadable)?;
        if is_wav(&head[..n]) {
            return wav(&std::fs::read(path).map_err(unreadable)?, bounds);
        }
        let demuxer = container(&head[..n]).ok_or_else(unknown)?;
        decoded(&Source::Path(path.to_path_buf()), demuxer, files.ok_or_else(no_decoder)?, bounds)
    }

    /// The samples at `target` Hz (`resampled`).
    pub fn at(&self, target: u32) -> Vec<f32> {
        resampled(&self.samples, self.rate, target)
    }
}

fn unknown() -> String {
    "an audio clip is WAV, or MP3, FLAC, Ogg, AAC, MP4 / M4A or WebM / Matroska".into()
}

fn no_decoder() -> String {
    "this server reads audio as WAV; it was started without a decoder for other formats (--ffmpeg)".into()
}

fn check_length(seconds: f64, bounds: Bounds) -> Result<(), String> {
    if seconds > bounds.max_seconds {
        return Err(format!("the clip is {seconds:.1} seconds long; this server takes at most {:.0}", bounds.max_seconds));
    }
    Ok(())
}

fn check_shape(rate: usize, channels: usize) -> Result<(), String> {
    if !u32::try_from(rate).is_ok_and(|r| RATES.contains(&r)) {
        return Err(format!("a sampling rate of {rate} Hz; this server takes {} to {}", RATES.start(), RATES.end()));
    }
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(format!("{channels} channels; this server takes 1 to {MAX_CHANNELS}"));
    }
    Ok(())
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// The demuxer for a compressed clip, from its first bytes. None for
/// anything else: playlists and scripts, which name other files, included.
pub fn container(head: &[u8]) -> Option<&'static str> {
    match head {
        [b'I', b'D', b'3', ..] => Some("mp3"),
        [b'f', b'L', b'a', b'C', ..] => Some("flac"),
        [b'O', b'g', b'g', b'S', ..] => Some("ogg"),
        // a frame's sync word: 12 set bits, then its layer, 0 in AAC's
        [0xff, b, ..] if b & 0xf6 == 0xf0 => Some("aac"),
        [0xff, b, ..] if b & 0xe0 == 0xe0 && b & 0x06 != 0 => Some("mp3"),
        _ => super::clip::container(head),
    }
}

/// A WAV file: PCM of 8, 16, 24 or 32 bits, or 32-bit float.
fn wav(bytes: &[u8], bounds: Bounds) -> Result<Sound, String> {
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]) as usize;
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
    let mut form: Option<(usize, usize, usize, usize)> = None; // format, channels, rate, bits
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let (id, size) = (&bytes[at..at + 4], u32_at(bytes, at + 4));
        let body = &bytes[at + 8..];
        // a chunk that says it is longer than the file (a recording cut short, a stream's unknown length) ends with it
        let body = &body[..size.min(body.len())];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("a WAV file whose format is cut short".into());
                }
                let mut format = u16_at(body, 0);
                if format == 0xfffe && body.len() >= 26 {
                    format = u16_at(body, 24); // the extensible form: the format is its sub-format's first field
                }
                form = Some((format, u16_at(body, 2), u32_at(body, 4), u16_at(body, 14)));
            }
            b"data" => {
                let Some((format, channels, rate, bits)) = form else {
                    return Err("a WAV file with its samples before their format".into());
                };
                check_shape(rate, channels)?;
                let mix = |it: &mut dyn ExactSizeIterator<Item = f32>| Sound::mixed(it, channels, rate as u32, bounds);
                return match (format, bits) {
                    (1, 8) => mix(&mut body.iter().map(|b| (*b as f32 - 128.0) / 128.0)),
                    (1, 16) => mix(&mut body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)),
                    (1, 24) => mix(&mut body.chunks_exact(3).map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0)),
                    (1, 32) => mix(&mut body.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)),
                    (3, 32) => mix(&mut body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
                    _ => Err(format!("a WAV file of format {format} with {bits} bits a sample; this server reads PCM of 8, 16, 24 or 32 bits and 32-bit float")),
                };
            }
            _ => {}
        }
        // chunks sit on even bytes
        at = at.saturating_add(8).saturating_add(size).saturating_add(size & 1);
    }
    Err("a WAV file without samples".into())
}

/// Decode a clip's first audio stream with FFmpeg, at its own rate and channels.
fn decoded(source: &Source, demuxer: &str, files: &Files, bounds: Bounds) -> Result<Sound, String> {
    let unreadable = || "the clip could not be read (a damaged file, or no audio stream in it)".to_string();
    let path = source.path();
    let cwd = path.parent().map_or_else(|| PathBuf::from("/"), Path::to_path_buf);
    let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let mut input = words(&["-v", "error", "-protocol_whitelist", "file", "-f", demuxer, "-i"]);
    input.push(format!("file:{}", path.display()));
    let mut args = input.clone();
    args.extend(words(&["-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels:format=duration", "-of", "json"]));
    let out = run(&files.ffprobe(), &args, &cwd, files.timeout, 1 << 16).ok_or_else(unreadable)?;
    let v: serde_json::Value = serde_json::from_slice(&out).map_err(|_| unreadable())?;
    let s = &v["streams"][0];
    let codec = s["codec_name"].as_str().ok_or_else(unreadable)?;
    if !CODECS.contains(&codec) {
        return Err(format!("audio codec `{codec}` is not taken; this server decodes: {}", CODECS.join(", ")));
    }
    let int = |v: &serde_json::Value| v.as_u64().or_else(|| v.as_str().and_then(|t| t.parse().ok())).map(|n| n as usize);
    let (rate, channels) = (int(&s["sample_rate"]).ok_or_else(unreadable)?, int(&s["channels"]).ok_or_else(unreadable)?);
    check_shape(rate, channels)?;
    if let Some(d) = v["format"]["duration"].as_str().and_then(|t| t.parse::<f64>().ok()) {
        // what the container states; what comes out is checked again below
        check_length(d - 1.0, bounds)?;
    }
    // decoded no further than just past the limit, so that a longer clip is told from a full one
    let seconds = bounds.max_seconds + 1.0;
    let cap = ((seconds + 1.0) * rate as f64) as usize * channels * 4;
    let mut args = vec!["-nostdin".to_string(), "-threads".to_string(), "1".to_string()];
    args.extend(input);
    args.extend(words(&["-map", "0:a:0", "-vn", "-sn", "-dn", "-t", &format!("{seconds}"), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"]));
    let out = run(&files.ffmpeg, &args, &cwd, files.timeout, cap.min(MAX_DECODED))
        .ok_or_else(|| "the clip could not be decoded (a damaged file, too much audio in it, or it took too long)".to_string())?;
    Sound::mixed(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])), channels, rate as u32, bounds)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `wave` at `target` Hz: a Hann-windowed sinc over 6 zero crossings, cut at
/// 0.99 of the lower Nyquist rate, one filter an output phase. What
/// torchaudio's `functional.resample` does by default and d1's release
/// writes out (`media.resampled`); the filters are computed in float32 as
/// theirs are, because their values are the reference.
pub fn resampled(wave: &[f32], rate: u32, target: u32) -> Vec<f32> {
    if rate == target || wave.is_empty() {
        return wave.to_vec();
    }
    const ZEROS: f64 = 6.0;
    let g = gcd(rate, target);
    let (old, new) = ((rate / g) as i64, (target / g) as i64);
    let cut = old.min(new) as f64 * 0.99;
    let width = (ZEROS * old as f64 / cut).ceil() as i64;
    let pi = std::f64::consts::PI as f32;
    // each phase's taps inside the window: the first one's place, and their values
    let filters: Vec<(i64, Vec<f32>)> = (0..new)
        .map(|phase| {
            let shift = -(phase as f32) / new as f32;
            let mut first = None;
            let mut taps = Vec::new();
            for k in -width..width + old {
                let t = (shift + k as f32 / old as f32) * cut as f32;
                if t.abs() >= ZEROS as f32 {
                    if first.is_some() {
                        break;
                    }
                    continue; // the window is zero from here outwards
                }
                first.get_or_insert(k);
                let window = (t * pi / ZEROS as f32 / 2.0).cos();
                let window = window * window;
                let u = t * pi;
                let sinc = if u == 0.0 { 1.0 } else { u.sin() / u };
                taps.push(sinc * (window * (cut / old as f64) as f32));
            }
            (first.unwrap_or(0), taps)
        })
        .collect();
    let n = (new as u64 * wave.len() as u64).div_ceil(old as u64) as usize;
    (0..n)
        .map(|i| {
            let (first, taps) = &filters[i % new as usize];
            let start = (i / new as usize) as i64 * old + first;
            let skip = (-start).max(0) as usize;
            let from = (start + skip as i64) as usize;
            let sum: f64 = taps.iter().skip(skip).zip(wave.iter().skip(from)).map(|(a, b)| *a as f64 * *b as f64).sum();
            sum as f32
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const LIMIT: Bounds = Bounds { max_seconds: 10.0 };

    /// A WAV file around `data`.
    pub(crate) fn wav_file(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        out.extend(format.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend((rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        out.extend((channels * bits / 8).to_le_bytes());
        out.extend(bits.to_le_bytes());
        out.extend(b"LIST\x03\0\0\0abc\0"); // another chunk, of odd length
        out.extend(b"data");
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    fn pcm16(v: &[i16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn wav_samples_are_read_at_every_width() {
        let read = |b: &[u8]| Sound::from_bytes(b, None, LIMIT).unwrap();
        let s = read(&wav_file(1, 1, 8000, 16, &pcm16(&[0, 16384, -32768, 32767])));
        assert_eq!((s.rate, s.samples.as_slice()), (8000, &[0.0, 0.5, -1.0, 32767.0 / 32768.0][..]));
        // stereo is the channels' mean; a last frame cut short is dropped
        assert_eq!(read(&wav_file(1, 2, 8000, 16, &pcm16(&[16384, -16384, 16384, 0, 7]))).samples, [0.0, 0.25]);
        assert_eq!(read(&wav_file(1, 1, 8000, 8, &[128, 0, 192])).samples, [0.0, -1.0, 0.5]);
        assert_eq!(read(&wav_file(1, 1, 8000, 24, &[0, 0, 0x40, 0, 0, 0x80])).samples, [0.5, -1.0]);
        assert_eq!(read(&wav_file(1, 1, 8000, 32, &(1i32 << 30).to_le_bytes())).samples, [0.5]);
        assert_eq!(read(&wav_file(3, 1, 8000, 32, &0.125f32.to_le_bytes())).samples, [0.125]);
        // a stream's header states no length
        let mut open = wav_file(1, 1, 8000, 16, &pcm16(&[16384, 0]));
        let at = open.len() - 8;
        open[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(read(&open).samples, [0.5, 0.0]);
    }

    #[test]
    fn what_is_no_clip_is_refused() {
        let say = |b: &[u8]| Sound::from_bytes(b, None, LIMIT).unwrap_err();
        assert!(say(&wav_file(1, 1, 8000, 16, &[])).contains("no samples"));
        assert!(say(&wav_file(1, 1, 8000, 16, &vec![0; 160_002])).contains("at most 10"));
        assert!(say(&wav_file(2, 1, 8000, 4, &[0; 8])).contains("format 2"));
        assert!(say(&wav_file(1, 0, 8000, 16, &[0; 8])).contains("channels"));
        assert!(say(&wav_file(1, 1, 0, 16, &[0; 8])).contains("rate"));
        assert!(say(&wav_file(3, 1, 8000, 32, &f32::NAN.to_le_bytes())).contains("not a number"));
        assert!(say(b"RIFF\0\0\0\0WAVEfmt ").contains("without samples"));
        assert!(say(b"RIFF\0\0\0\0WAVEfmt \x04\0\0\0\x01\0\x01\0").contains("cut short"));
        assert!(say(b"RIFF\0\0\0\0WAVEdata\x02\0\0\0\0\0").contains("before their format"));
        for other in [&b"#EXTM3U\nhttp://h/a.mp3\n"[..], b"ffconcat version 1.0\nfile /etc/passwd\n", b"RIFF\0\0\0\0AVI LIST", b"", b"\xff"] {
            assert!(say(other).contains("an audio clip is WAV"), "{other:?}");
        }
        for (head, demuxer) in
            [(&b"ID3\x04"[..], "mp3"), (b"\xff\xfb\x90\x00", "mp3"), (b"\xff\xf1\x50\x80", "aac"), (b"fLaC", "flac"), (b"OggS", "ogg"), (b"\0\0\0\x20ftypM4A ", "mov"), (b"\x1a\x45\xdf\xa3", "matroska")]
        {
            assert_eq!(container(head), Some(demuxer));
            assert!(say(head).contains("--ffmpeg"), "a compressed clip needs the decoder");
        }
    }

    #[test]
    fn resampling_keeps_a_tone_and_the_length() {
        for rate in [8_000u32, 11_025, 22_050, 44_100, 48_000] {
            let n = rate as usize / 2 + 3;
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin()).collect();
            let y = resampled(&x, rate, 16_000);
            assert_eq!(y.len(), (n * 16_000).div_ceil(rate as usize));
            for i in 200..y.len() - 200 {
                let want = (i as f64 * 2.0 * std::f64::consts::PI * 440.0 / 16_000.0).sin() as f32;
                assert!((y[i] - want).abs() < 5e-3, "{rate} Hz, sample {i}: {} for {want}", y[i]);
            }
        }
        assert_eq!(resampled(&[0.1, 0.2], 16_000, 16_000), [0.1, 0.2]);
    }
}
