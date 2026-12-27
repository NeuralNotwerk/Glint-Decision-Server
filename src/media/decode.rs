//! Picture bytes to 8-bit RGB, as Pillow's `Image.open(...).convert("RGB")`
//! gives it: PNG and JPEG, told apart by their first bytes.
//!
//! PNG (lossless) comes out value for value as Pillow's: grey replicated,
//! palettes looked up, alpha dropped without blending unless the release
//! blends it (`Look`), 16-bit colour cut to
//! its high byte, 16-bit grey clipped at 255 (Pillow's `I;16` to `RGB` does
//! that; a 16-bit grey picture is mostly white to these models).
//! JPEG goes through `zune-jpeg`; Pillow uses libjpeg-turbo, and two correct
//! JPEG decoders may differ by a level in some pixels (the inverse transform
//! and the chroma upsampling are not specified bit for bit).
//!
//! The size is read from the header and checked before any pixel is decoded.
//! A decoder that panics on a malformed file is caught: the request is
//! refused, the server keeps running.

use super::resample::Rgb;
use std::io::Cursor;

/// What a release does to a picture it has opened, before it is RGB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    /// Turned as its EXIF orientation says (`ImageOps.exif_transpose`).
    pub upright: bool,
    pub alpha: Alpha,
}

/// What becomes of transparency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Alpha {
    /// The colours as stored: `convert("RGB")`.
    #[default]
    Dropped,
    /// On white, for a colour picture with an alpha channel only.
    Rgba,
    /// On white, for any alpha channel or a palette with transparent entries.
    Channel,
    /// On white, whatever way the file says transparency.
    Any,
}

/// An 8-bit value over white. Pillow's `paste` with a mask and its `alpha_composite` give this same number.
fn over_white(v: u8, a: u8) -> u8 {
    let t = 255 * (255 - a as u32) + v as u32 * a as u32 + 128;
    (((t >> 8) + t) >> 8) as u8
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
}

pub fn sniff(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(Format::Jpeg)
    } else {
        None
    }
}

fn check_size(width: usize, height: usize, max_pixels: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("the picture has no pixels".into());
    }
    match width.checked_mul(height) {
        Some(n) if n <= max_pixels => Ok(()),
        _ => Err(format!("the picture is {width} x {height} pixels; this server takes at most {max_pixels} pixels a picture")),
    }
}

/// Decode a picture. The error says what the caller has to change.
pub fn decode(bytes: &[u8], max_pixels: usize, look: Look) -> Result<Rgb, String> {
    let format = sniff(bytes).ok_or("the picture is neither PNG nor JPEG (the formats this server decodes)")?;
    let owned = bytes.to_vec();
    let work = move || match format {
        Format::Png => png(&owned, max_pixels, look),
        Format::Jpeg => jpeg(&owned, max_pixels, look),
    };
    match std::panic::catch_unwind(work) {
        Ok(r) => r,
        Err(_) => Err("the picture could not be decoded".into()),
    }
}

/// The orientation (1 to 8) an EXIF block states; None when it states none.
fn orientation(exif: &[u8]) -> Option<u16> {
    let little = match exif.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |i: usize| exif.get(i..i + 2).map(|b| if little { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let start = exif.get(4..8).map(|b| b.try_into().unwrap()).map(|b| if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })? as usize;
    let n = u16_at(start)? as usize;
    // an entry: tag, type, count, value; the orientation is one 16-bit number
    let entry = (0..n).map(|k| start + 2 + 12 * k).find(|e| u16_at(*e) == Some(0x0112))?;
    u16_at(entry + 8).filter(|_| u16_at(entry + 2) == Some(3))
}

/// The orientation of a JPEG: its EXIF block, else what its XMP block says, as Pillow looks for it.
fn jpeg_orientation(bytes: &[u8]) -> u16 {
    let (mut exif, mut xmp) = (None, None);
    let mut i = 2;
    while let Some([0xff, marker, hi, lo]) = bytes.get(i..i + 4).map(|b| [b[0], b[1], b[2], b[3]]) {
        if marker == 0xda {
            break;
        }
        let end = i + 2 + u16::from_be_bytes([hi, lo]) as usize;
        let Some(segment) = bytes.get(i + 4..end) else { break };
        if marker == 0xe1 {
            if let Some(e) = segment.strip_prefix(b"Exif\0\0") {
                exif = exif.or(Some(e));
            } else if segment.starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
                xmp = xmp.or(Some(segment));
            }
        }
        i = end;
    }
    let said = |x: &[u8]| {
        let key = b"tiff:Orientation";
        let at = x.windows(key.len()).position(|w| w == key)? + key.len();
        let rest = x[at..].strip_prefix(b"=\"").or(x[at..].strip_prefix(b">"))?;
        rest.first().filter(|c| c.is_ascii_digit()).map(|c| (c - b'0') as u16)
    };
    exif.and_then(orientation).or_else(|| xmp.and_then(said)).unwrap_or(1)
}

/// `ImageOps.exif_transpose`
fn turned(pic: Rgb, orientation: u16) -> Rgb {
    let (w, h) = (pic.width, pic.height);
    // where the new picture's (x, y) is in the old one
    let from: fn(usize, usize, usize, usize) -> (usize, usize) = match orientation {
        2 => |x, y, w, _| (w - 1 - x, y),
        3 => |x, y, w, h| (w - 1 - x, h - 1 - y),
        4 => |x, y, _, h| (x, h - 1 - y),
        5 => |x, y, _, _| (y, x),
        6 => |x, y, _, h| (y, h - 1 - x),
        7 => |x, y, w, h| (w - 1 - y, h - 1 - x),
        8 => |x, y, w, _| (w - 1 - y, x),
        _ => return pic,
    };
    let (nw, nh) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut px = Vec::with_capacity(pic.px.len());
    for y in 0..nh {
        for x in 0..nw {
            let (ox, oy) = from(x, y, w, h);
            px.extend_from_slice(&pic.px[(oy * w + ox) * 3..][..3]);
        }
    }
    Rgb::new(nw, nh, px)
}

fn png(bytes: &[u8], max_pixels: usize, look: Look) -> Result<Rgb, String> {
    use png::{BitDepth, ColorType, Transformations};
    let bad = |e: png::DecodingError| format!("the PNG could not be decoded: {e}");
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(bad)?;
    let (w, h) = {
        let info = reader.info();
        (info.width as usize, info.height as usize)
    };
    check_size(w, h, max_pixels)?;
    let size = reader.output_buffer_size().ok_or("the PNG is too large to decode")?;
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).map_err(bad)?;
    let (color, depth) = (frame.color_type, frame.bit_depth);
    let line = frame.line_size;
    let palette: Vec<u8> = reader.info().palette.as_ref().map(|p| p.to_vec()).unwrap_or_default();
    // transparency outside an alpha channel: a value (grey or colour) that is clear, or an alpha an entry of the palette
    let clear: Vec<u8> = reader.info().trns.as_ref().map(|t| t.to_vec()).unwrap_or_default();
    let turn = if look.upright { reader.info().exif_metadata.as_ref().and_then(|e| orientation(e)).unwrap_or(1) } else { 1 };
    let alpha = look.alpha;
    let bits = match depth {
        BitDepth::One => 1,
        BitDepth::Two => 2,
        BitDepth::Four => 4,
        BitDepth::Eight => 8,
        BitDepth::Sixteen => 16,
    };
    let channels = match color {
        ColorType::Grayscale | ColorType::Indexed => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
    };
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &buf[y * line..(y + 1) * line];
        // sample `c` of pixel `x`, as the file stores it (packed samples are most significant bit first)
        let sample = |x: usize, c: usize| -> u16 {
            let i = x * channels + c;
            match bits {
                8 => row[i] as u16,
                16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
                b => {
                    let per = 8 / b;
                    let shift = (per - 1 - i % per) * b;
                    ((row[i / per] >> shift) & ((1u8 << b) - 1)) as u16
                }
            }
        };
        for x in 0..w {
            let alpha_channel = |c: usize| if bits == 16 { (sample(x, c) >> 8) as u8 } else { sample(x, c) as u8 };
            let a: u8 = match (alpha, color) {
                (Alpha::Dropped, _) => 255,
                (_, ColorType::Rgba) => alpha_channel(3),
                (Alpha::Rgba, _) => 255,
                (_, ColorType::GrayscaleAlpha) => alpha_channel(1),
                (_, ColorType::Indexed) => clear.get(sample(x, 0) as usize).copied().unwrap_or(255),
                (Alpha::Channel, _) => 255,
                // Pillow compares the 8-bit value it holds with the number the file gives
                (_, ColorType::Grayscale) if bits < 16 && clear.len() == 2 => {
                    let v = sample(x, 0) * [255, 85, 0, 17, 0, 0, 0, 1][bits - 1];
                    if v == u16::from_be_bytes([clear[0], clear[1]]) { 0 } else { 255 }
                }
                (_, ColorType::Rgb) if bits == 8 && clear.len() == 6 => {
                    if (0..3).all(|c| sample(x, c) == u16::from_be_bytes([clear[2 * c], clear[2 * c + 1]])) { 0 } else { 255 }
                }
                _ => 255,
            };
            match color {
                ColorType::Grayscale => {
                    let v = sample(x, 0);
                    let g = match bits {
                        1 => (v * 255) as u8,
                        2 => (v * 85) as u8,
                        4 => (v * 17) as u8,
                        8 => v as u8,
                        _ => v.min(255) as u8, // Pillow: I;16 to RGB clips
                    };
                    px.extend_from_slice(&[g, g, g]);
                }
                ColorType::GrayscaleAlpha => {
                    let v = sample(x, 0);
                    let g = if bits == 16 { (v >> 8) as u8 } else { v as u8 };
                    px.extend_from_slice(&[g, g, g]);
                }
                ColorType::Rgb | ColorType::Rgba => {
                    for c in 0..3 {
                        let v = sample(x, c);
                        px.push(if bits == 16 { (v >> 8) as u8 } else { v as u8 });
                    }
                }
                ColorType::Indexed => {
                    let i = sample(x, 0) as usize * 3;
                    match palette.get(i..i + 3) {
                        Some(rgb) => px.extend_from_slice(rgb),
                        None => px.extend_from_slice(&[0, 0, 0]),
                    }
                }
            }
            if a < 255 {
                let at = px.len() - 3;
                px[at..].iter_mut().for_each(|v| *v = over_white(*v, a));
            }
        }
    }
    Ok(turned(Rgb::new(w, h, px), turn))
}

fn jpeg(bytes: &[u8], max_pixels: usize, look: Look) -> Result<Rgb, String> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;
    let bad = |e: zune_jpeg::errors::DecodeErrors| format!("the JPEG could not be decoded: {e}");
    let options = DecoderOptions::new_safe().jpeg_set_out_colorspace(ColorSpace::RGB).set_max_width(1 << 16).set_max_height(1 << 16);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(bad)?;
    let info = decoder.info().ok_or("the JPEG has no header")?;
    let (w, h) = (info.width as usize, info.height as usize);
    check_size(w, h, max_pixels)?;
    match decoder.input_colorspace() {
        Some(ColorSpace::YCbCr | ColorSpace::Luma | ColorSpace::RGB) => {}
        other => return Err(format!("JPEG colour space {other:?} is not decoded by this server; send RGB, YCbCr or grey")),
    }
    let px = decoder.decode().map_err(bad)?;
    if px.len() != w * h * 3 {
        return Err("the JPEG decoded to an unexpected size".into());
    }
    Ok(turned(Rgb::new(w, h, px), if look.upright { jpeg_orientation(bytes) } else { 1 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_turned_as_pillow_turns_it() {
        // 3 wide, 2 high, numbered 0..5
        let pic = Rgb::new(3, 2, (0..6).flat_map(|i| [i, i, i]).collect());
        let of = |o| {
            let t = turned(pic.clone(), o);
            (t.width, t.px.chunks(3).map(|p| p[0]).collect::<Vec<_>>())
        };
        // `ImageOps.exif_transpose` of the same picture
        assert_eq!(of(1), (3, vec![0, 1, 2, 3, 4, 5]));
        assert_eq!(of(2), (3, vec![2, 1, 0, 5, 4, 3]));
        assert_eq!(of(3), (3, vec![5, 4, 3, 2, 1, 0]));
        assert_eq!(of(4), (3, vec![3, 4, 5, 0, 1, 2]));
        assert_eq!(of(5), (2, vec![0, 3, 1, 4, 2, 5]));
        assert_eq!(of(6), (2, vec![3, 0, 4, 1, 5, 2]));
        assert_eq!(of(7), (2, vec![5, 2, 4, 1, 3, 0]));
        assert_eq!(of(8), (2, vec![2, 5, 1, 4, 0, 3]));
    }

    #[test]
    fn an_orientation_is_read_in_either_byte_order_and_a_broken_block_is_none() {
        let little = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        let big = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x08\0\0";
        assert_eq!((orientation(little), orientation(big)), (Some(6), Some(8)));
        for n in 0..little.len() - 2 {
            assert!(orientation(&little[..n]).is_none_or(|o| o == 6), "{n}");
        }
        assert_eq!(orientation(b"II*\0\xff\xff\xff\xff"), None);
        let mut jpeg = b"\xff\xd8\xff\xe1\0\x1e".to_vec();
        jpeg.extend(b"Exif\0\0");
        jpeg.extend(little);
        jpeg.extend(b"\xff\xda");
        assert_eq!(jpeg_orientation(&jpeg), 6);
        assert_eq!(jpeg_orientation(&jpeg[..12]), 1);
        let xmp = b"http://ns.adobe.com/xap/1.0/\0<x tiff:Orientation=\"3\"/>";
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1, 0, xmp.len() as u8 + 2];
        jpeg.extend(xmp);
        assert_eq!(jpeg_orientation(&jpeg), 3);
    }
}
