//! Picture bytes to 8-bit RGB, as Pillow's `Image.open(...).convert("RGB")`
//! gives it: PNG and JPEG, told apart by their first bytes.
//!
//! PNG (lossless) comes out value for value as Pillow's: grey replicated,
//! palettes looked up, alpha dropped without blending, 16-bit colour cut to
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
pub fn decode(bytes: &[u8], max_pixels: usize) -> Result<Rgb, String> {
    let format = sniff(bytes).ok_or("the picture is neither PNG nor JPEG (the formats this server decodes)")?;
    let owned = bytes.to_vec();
    let work = move || match format {
        Format::Png => png(&owned, max_pixels),
        Format::Jpeg => jpeg(&owned, max_pixels),
    };
    match std::panic::catch_unwind(work) {
        Ok(r) => r,
        Err(_) => Err("the picture could not be decoded".into()),
    }
}

fn png(bytes: &[u8], max_pixels: usize) -> Result<Rgb, String> {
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
        }
    }
    Ok(Rgb::new(w, h, px))
}

fn jpeg(bytes: &[u8], max_pixels: usize) -> Result<Rgb, String> {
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
    Ok(Rgb::new(w, h, px))
}
