//! What d1-3B's processor (`Lfm2VlImageProcessor`, `Lfm2VlProcessor`) makes
//! of a picture, value for value: the tiles and the thumbnail its tower
//! takes, and the markup that stands for them in the prompt.
//!
//! The release first brings a picture down to 1024 x 1024 pixels (`runner.py`,
//! Pillow's bicubic). What is then larger than twice 256 tokens' worth of
//! pixels is resized to the grid of 512 x 512 tiles nearest its shape and cut
//! up, with the whole picture once more at 64 to 256 tokens (the thumbnail)
//! after the tiles; a smaller one is that thumbnail alone. Every resize is
//! torch's antialiased bicubic on 8-bit values.
//!
//! A frame holds one tile. Its rows are in 2 x 2 block order, so that the
//! four patches the projector joins are consecutive; the release's are row by
//! row and it reorders them behind the tower. A row is a patch as
//! `[y][x][channel]`, the release's own order.

use crate::family::vision::{levels, py_round};
use crate::family::{Frame, Kind, Visual};
use crate::media::resample::{pillow_bicubic, torch_bicubic, Rgb};
use anyhow::{bail, Result};
use serde_json::Value;

pub const IMAGE: &str = "<image>";
/// `runner.VISION_MAX_PIXELS`.
const CAP_PIXELS: usize = 1024 * 1024;
const PATCH: usize = 16;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;

#[derive(Clone, Debug)]
pub struct Tiler {
    levels: [[f32; 256]; 3],
    /// A tile's side in pixels, and how many a picture is cut into.
    tile: usize,
    tiles: (usize, usize),
    /// A picture's tokens when it is not cut up, and the thumbnail's.
    tokens: (usize, usize),
    /// How far over the most tokens a picture may be before it is cut up.
    tolerance: f64,
    /// Most patches the tower takes in one tile.
    patches: usize,
}

impl Tiler {
    /// From the release's `processor_config.json`.
    pub fn from_config(processor: &Value) -> Result<Tiler> {
        let p = &processor["image_processor"];
        let n = |key: &str| -> Result<usize> { p[key].as_u64().filter(|v| *v > 0).map(|v| v as usize).ok_or_else(|| anyhow::anyhow!("image_processor.{key} is missing or not a positive whole number")) };
        if p["image_processor_type"].as_str() != Some("Lfm2VlImageProcessor") {
            bail!("image_processor is {}, not the Lfm2VlImageProcessor gds reproduces", p["image_processor_type"]);
        }
        for key in ["do_image_splitting", "use_thumbnail"] {
            if p[key].as_bool() != Some(true) {
                bail!("image_processor.{key} is not true: this processor is not the one gds reproduces");
            }
        }
        if (n("encoder_patch_size")?, n("downsample_factor")?) != (PATCH, MERGE) {
            bail!("image_processor: patches of {}, joined {} a side: gds reproduces {PATCH} and {MERGE}", p["encoder_patch_size"], p["downsample_factor"]);
        }
        let (tile, tiles, tokens) = (n("tile_size")?, (n("min_tiles")?, n("max_tiles")?), (n("min_image_tokens")?, n("max_image_tokens")?));
        if tile % FACTOR != 0 || tiles.0 < 2 || tiles.0 > tiles.1 || tokens.0 > tokens.1 {
            bail!("image_processor: {} to {} tiles of {tile} and {} to {} tokens are not supported", tiles.0, tiles.1, tokens.0, tokens.1);
        }
        let patches = (tokens.1 * MERGE * MERGE).max((tile / PATCH).pow(2));
        // the release's runner makes every picture RGB before its processor, whose settings do not mention it
        let mut converted = p.clone();
        converted["do_convert_rgb"] = true.into();
        Ok(Tiler { levels: levels(&converted, "image_processor")?, tile, tiles, tokens, tolerance: p["max_pixels_tolerance"].as_f64().unwrap_or(2.0), patches })
    }

    /// `smart_resize`: (height, width) of the picture in one piece.
    fn whole(&self, height: usize, width: usize) -> (usize, usize) {
        let (h, w, f) = (height as f64, width as f64, FACTOR as f64);
        let area = |tokens: usize| (tokens * FACTOR * FACTOR) as f64;
        let (hb, wb) = (f.max(py_round(h / f) * f), f.max(py_round(w / f) * f));
        let (hb, wb) = if hb * wb > area(self.tokens.1) {
            let beta = (h * w / area(self.tokens.1)).sqrt();
            let side = |s: f64| f.max((s / beta / f).floor() * f);
            (side(h), side(w))
        } else if hb * wb < area(self.tokens.0) {
            let beta = (area(self.tokens.0) / (h * w)).sqrt();
            let side = |s: f64| (s * beta / f).ceil() * f;
            (side(h), side(w))
        } else {
            (hb, wb)
        };
        (hb as usize, wb as usize)
    }

    /// `_is_image_too_large`: whether the picture is cut up.
    fn cut(&self, height: usize, width: usize) -> bool {
        let side = |s: usize| (PATCH as f64).max(py_round(s as f64 / FACTOR as f64) * FACTOR as f64);
        side(height) * side(width) > (self.tokens.1 * FACTOR * FACTOR) as f64 * self.tolerance
    }

    /// `_get_grid_layout`: (columns, rows) of tiles, the shape nearest the picture's; of two as near, the larger when
    /// the picture has more than half its pixels.
    fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let aspect = width as f64 / height as f64;
        let mut shapes: Vec<(usize, usize)> = (1..=self.tiles.1).flat_map(|w| (1..=self.tiles.1).map(move |h| (w, h))).filter(|(w, h)| (self.tiles.0..=self.tiles.1).contains(&(w * h))).collect();
        shapes.sort_by_key(|(w, h)| w * h);
        let (mut best, mut nearest) = ((1, 1), f64::INFINITY);
        for (w, h) in shapes {
            let off = (aspect - w as f64 / h as f64).abs();
            if off < nearest || (off == nearest && (width * height) as f64 > 0.5 * (self.tile * self.tile * w * h) as f64) {
                (best, nearest) = ((w, h), off);
            }
        }
        best
    }

    /// The patches of the part of a picture that starts at (x0, y0).
    fn frame(&self, pic: &Rgb, x0: usize, y0: usize, width: usize, height: usize) -> Frame {
        let (gh, gw) = (height / PATCH, width / PATCH);
        let mut pixels = Vec::with_capacity(width * height * 3);
        for block in 0..gh * gw / (MERGE * MERGE) {
            let (by, bx) = (block / (gw / MERGE) * MERGE, block % (gw / MERGE) * MERGE);
            for k in 0..MERGE * MERGE {
                let (py, px) = (y0 + (by + k / MERGE) * PATCH, x0 + (bx + k % MERGE) * PATCH);
                for y in py..py + PATCH {
                    let row = &pic.px[(y * pic.width + px) * 3..][..PATCH * 3];
                    pixels.extend(row.iter().enumerate().map(|(i, v)| self.levels[i % 3][*v as usize]));
                }
            }
        }
        Frame { grid_h: gh, grid_w: gw, pixels }
    }

    /// A picture as the tower takes it, and its markup.
    pub fn image(&self, picture: &Rgb) -> Result<(Visual, String), String> {
        let (w, h) = (picture.width, picture.height);
        let capped;
        let pic = if w * h > CAP_PIXELS {
            let scale = (CAP_PIXELS as f64 / (w * h) as f64).sqrt();
            let side = |s: usize| ((s as f64 * scale) as usize).max(1);
            capped = pillow_bicubic(picture, side(w), side(h));
            &capped
        } else {
            picture
        };
        let (h, w) = self.whole(pic.height, pic.width);
        if h / PATCH * (w / PATCH) > self.patches {
            return Err(format!("the picture is {} x {}: so long a shape is more than the {} patches this model takes in one piece", picture.width, picture.height, self.patches));
        }
        let (mut frames, mut markup) = (Vec::new(), String::from("<|image_start|>"));
        let tokens = |f: &Frame| f.grid_h * f.grid_w / (MERGE * MERGE);
        if self.cut(pic.height, pic.width) {
            let (cols, rows) = self.grid(pic.height, pic.width);
            let sized = torch_bicubic(pic, cols * self.tile, rows * self.tile);
            for (r, c) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
                let f = self.frame(&sized, c * self.tile, r * self.tile, self.tile, self.tile);
                markup += &format!("<|img_row_{}_col_{}|>{}", r + 1, c + 1, IMAGE.repeat(tokens(&f)));
                frames.push(f);
            }
            markup += "<|img_thumbnail|>";
        }
        let f = self.frame(&torch_bicubic(pic, w, h), 0, 0, w, h);
        markup += &format!("{}<|image_end|>", IMAGE.repeat(tokens(&f)));
        frames.push(f);
        let tokens = frames.iter().map(tokens).sum();
        Ok((Visual { kind: Kind::Image, frames, mel: None, tokens, question: None }, markup))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub fn config() -> Value {
        json!({"image_processor": {"image_processor_type": "Lfm2VlImageProcessor", "do_image_splitting": true, "use_thumbnail": true, "do_resize": true, "do_rescale": true,
            "do_normalize": true, "resample": 3, "rescale_factor": 0.00392156862745098, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "encoder_patch_size": 16,
            "downsample_factor": 2, "tile_size": 512, "min_tiles": 2, "max_tiles": 10, "min_image_tokens": 64, "max_image_tokens": 256, "max_pixels_tolerance": 2.0}})
    }

    #[test]
    fn sizes_and_grids_follow_the_release() {
        let t = Tiler::from_config(&config()).unwrap();
        assert_eq!((t.whole(480, 640), t.whole(1, 1), t.whole(12, 2000)), ((416, 576), (256, 256), (32, 3328)));
        assert!(!t.cut(480, 640) && !t.cut(512, 1024) && t.cut(1024, 1024));
        // two by two and three by three are as near to a square: the picture is too small for the second
        assert_eq!((t.grid(1000, 1000), t.grid(886, 1182), t.grid(300, 3000)), ((2, 2), (3, 2), (10, 1)));
    }

    #[test]
    fn a_large_picture_is_tiles_and_a_thumbnail() {
        let t = Tiler::from_config(&config()).unwrap();
        let (v, markup) = t.image(&Rgb::new(1400, 700, vec![9; 1400 * 700 * 3])).unwrap();
        assert_eq!(v.frames.len(), 3);
        assert_eq!((v.frames[0].grid_h, v.frames[0].grid_w, v.frames[0].pixels.len()), (32, 32, 1024 * 768));
        assert!(markup.starts_with("<|image_start|><|img_row_1_col_1|><image>") && markup.contains("<|img_row_1_col_2|>") && markup.ends_with("<image><|image_end|>"));
        assert_eq!(markup.matches(IMAGE).count(), v.tokens);
        let (v, markup) = t.image(&Rgb::new(64, 48, vec![9; 64 * 48 * 3])).unwrap();
        assert_eq!((v.frames.len(), markup.contains("thumbnail")), (1, false));
        assert!(t.image(&Rgb::new(20_000, 1, vec![9; 60_000])).err().unwrap().contains("so long a shape"));
    }

    #[test]
    fn rows_walk_each_block_before_the_next() {
        let t = Tiler::from_config(&config()).unwrap();
        let px = (0..64 * 64).flat_map(|i| { let v = (i / 64 / 16 * 4 + i % 64 / 16) as u8; [v, v + 100, v + 200] }).collect();
        let f = t.frame(&Rgb::new(64, 64, px), 0, 0, 64, 64);
        let level = |v: f32| (v * 127.5 + 127.5).round() as usize;
        assert_eq!((0..16).map(|r| level(f.pixels[r * 768])).collect::<Vec<_>>(), [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
        assert_eq!([level(f.pixels[1]), level(f.pixels[2]), level(f.pixels[3])], [100, 200, 0]);
    }

    #[test]
    fn another_processor_is_refused() {
        for (k, v) in [("image_processor_type", json!("Other")), ("do_image_splitting", json!(false)), ("encoder_patch_size", json!(14)), ("resample", json!(2)), ("min_tiles", json!(1))] {
            let mut c = config();
            c["image_processor"][k] = v;
            assert!(Tiler::from_config(&c).is_err(), "{k}");
        }
    }
}
