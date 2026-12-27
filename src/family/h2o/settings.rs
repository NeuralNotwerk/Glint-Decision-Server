//! What an H2O-Lightning release sets beside its weights: the prompt's fixed
//! text, the option labels, the temperatures, the reading modes. From the
//! release's `serve_config.json`, which a model file carries whole in its
//! manifest (`arch.h2o.serve_config`).

use anyhow::{anyhow, bail, Result};
use serde_json::Value;

/// `HEADER_READ_AGAIN`: between the two copies of the user turn in a second read.
pub const READ_AGAIN: &str = "\n\nRead the same input again before answering:\n";
/// `STATE_HEADROOM`: tokens of the context kept free of the state.
pub const HEADROOM: usize = 4096;
/// Options the calibration head applies to: beyond them the release's engine
/// returns no residual stream, and the answer keeps its type's temperature.
pub const HEAD_OPTIONS: usize = 26;

/// How a request is read (`"mode"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The default: as `DecisionIndex`, with the yes/no floor and the "I don't know" rule.
    Aa,
    DecisionIndex,
    /// One read, and the state cut at 16,000 tokens.
    Jevbench,
}

/// In the order `prompt::pack` numbers them for `gds tokens`.
pub const MODES: [Mode; 3] = [Mode::Aa, Mode::DecisionIndex, Mode::Jevbench];

/// What a mode does (`PROFILES["decision-index"]`, `mode_env`, and
/// `serve_config.json` for the release server's own settings).
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    /// State tokens; a longer state is cut (`truncate_state`).
    pub state_cap: usize,
    /// A choice or yes/no answer less sure than this is read a second time; 0 = never.
    pub reread_below: f64,
    /// ... when the whole request, read once, has at most this many tokens.
    pub reread_max_tokens: usize,
    /// Whether a yes/no probability is moved out to the floor (`Settings::noul_floor`).
    pub floor: bool,
    /// Whether an "I don't know" option takes the answer when no other is sure (`Settings::idk_below`).
    pub idk: bool,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Aa => "aa",
            Mode::DecisionIndex => "decision_index",
            Mode::Jevbench => "jevbench",
        }
    }
    pub fn rules(self) -> Rules {
        let twice = Rules { state_cap: 126_976, reread_below: 0.9, reread_max_tokens: 2000, floor: true, idk: true };
        match self {
            Mode::Aa => twice,
            Mode::DecisionIndex => Rules { floor: false, idk: false, ..twice },
            Mode::Jevbench => Rules { state_cap: 16_000, reread_below: 0.0, reread_max_tokens: 0, floor: true, idk: false },
        }
    }
    pub fn index(self) -> u32 {
        MODES.iter().position(|m| *m == self).unwrap_or(0) as u32
    }
    pub fn from_index(i: u32) -> Option<Mode> {
        MODES.get(i as usize).copied()
    }
}

/// A question type's temperature: one number, or one per range of option counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Temperature(Vec<(usize, usize, f64)>);

impl Temperature {
    /// `option_buckets`: "N", "N-M", "N+" or ">=N", and "default". A single count wins over a range that holds it.
    fn parse(v: &Value, what: &str) -> Result<Temperature> {
        let number = |v: &Value| v.as_f64().filter(|t| t.is_finite() && *t > 0.0).ok_or_else(|| anyhow!("temperature of {what}: a number above 0, not {v}"));
        let Some(map) = v.as_object() else {
            return Ok(Temperature(vec![(0, usize::MAX, number(v)?)]));
        };
        let mut out = Vec::new();
        let mut default = None;
        for (key, t) in map {
            let (k, t) = (key.trim(), number(t)?);
            let n = |s: &str| s.trim().parse::<usize>().map_err(|_| anyhow!("temperature bucket {key:?} of {what}"));
            if k == "default" {
                default = Some((0, usize::MAX, t));
            } else if let Some(lo) = k.strip_prefix(">=").or(k.strip_suffix('+')) {
                out.push((n(lo)?, usize::MAX, t));
            } else if let Some((lo, hi)) = k.split_once('-') {
                out.push((n(lo)?, n(hi)?, t));
            } else {
                out.push((n(k)?, n(k)?, t));
            }
        }
        out.sort_by_key(|(lo, hi, _)| (hi - lo, *lo)); // the narrowest that holds a count is found first
        out.extend(default);
        if out.is_empty() {
            bail!("temperature of {what}: no bucket");
        }
        Ok(Temperature(out))
    }
    /// The temperature for `n` options; a count under every bucket takes the lowest one.
    pub fn at(&self, n: usize) -> f64 {
        let lowest = || self.0.iter().min_by_key(|b| b.0);
        self.0.iter().find(|(lo, hi, _)| (*lo..=*hi).contains(&n)).or_else(lowest).map_or(1.0, |b| b.2)
    }
}

/// How requests with pictures are read (`serve_config.json`, "image").
#[derive(Clone, Debug, PartialEq)]
pub struct Pictures {
    pub most: usize,
    /// A picture's pixels, in the first read and in the second one of an unsure answer.
    pub pixels: usize,
    pub reread_pixels: usize,
    pub reread_below: f64,
    pub temperature: Temperature,
}

impl Pictures {
    fn from_config(c: &Value) -> Result<Pictures> {
        let n = |k: &str| c[k].as_u64().filter(|n| *n > 0).map(|n| n as usize).ok_or_else(|| anyhow!("serve_config.json: image.{k}"));
        if !matches!(c["orders"], Value::Null) && c["orders"] != "inherit" {
            bail!("serve_config.json: image.orders is not served");
        }
        Ok(Pictures {
            most: n("max_images")?,
            pixels: n("max_pixels")?,
            reread_pixels: n("reread_budget")?,
            reread_below: c["reread_below"].as_f64().filter(|f| *f > 0.0 && *f <= 1.0).ok_or_else(|| anyhow!("serve_config.json: image.reread_below"))?,
            temperature: Temperature::parse(&c["temperature"], "image")?,
        })
    }
    /// `image_state_tokens`: the most tokens a picture takes in either read.
    pub fn tokens(&self) -> usize {
        self.pixels.max(self.reread_pixels).div_ceil(32 * 32) + 2
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub system: String,
    /// The user turn's last line.
    pub ask: String,
    /// The options' labels and the token each is read by.
    pub labels: Vec<(String, u32)>,
    pub choice: Temperature,
    pub score: Temperature,
    pub noul: Temperature,
    pub noul_floor: f64,
    pub idk_below: f64,
    /// None: the release is served for text only.
    pub pictures: Option<Pictures>,
    /// The context the release serves; a state is cut to it less `HEADROOM`.
    pub context: usize,
}

impl Settings {
    /// Refuses a configuration whose prompt or reading this family does not build.
    pub fn from_serve_config(c: &Value) -> Result<Settings> {
        let p = &c["prompt"];
        let want = |ok: bool, what: &str| if ok { Ok(()) } else { Err(anyhow!("serve_config.json: {what}")) };
        want(p["contract"] == "cygnet" && p["chat_template"] == true && p["trim"] == true && p["enable_thinking"] == false, "only the trimmed cygnet chat prompt, thinking off, is served")?;
        want(p["prefill"].as_str().unwrap_or("").is_empty(), "a prefilled answer is not served")?;
        want(c["noul_fallback"] == true && p["noul_fallback_own_texts"] == true, "only the release's own yes/no fallback is served")?;
        want(c["attention_mode"] == "bidirectional", "only two-way reading is served")?;
        want(c["noul_floor_stage"] == "after_calibrator", "the yes/no floor must come after the calibration head")?;
        let text = |v: &Value, what: &str| v.as_str().map(str::to_string).ok_or_else(|| anyhow!("serve_config.json: {what} missing"));
        let labels = c["wide_labels"]
            .as_array()
            .ok_or_else(|| anyhow!("serve_config.json: wide_labels missing"))?
            .iter()
            .map(|l| match (l[0].as_str(), l[1].as_array().map(Vec::as_slice)) {
                (Some(name), Some([id])) => Ok((name.to_string(), id.as_u64().ok_or_else(|| anyhow!("label {name}: token id"))? as u32)),
                _ => bail!("serve_config.json: label {l} is not a name with one token"),
            })
            .collect::<Result<Vec<_>>>()?;
        want(labels.len() >= HEAD_OPTIONS && labels.iter().take(HEAD_OPTIONS).map(|l| l.0.as_str()).eq((b'A'..=b'Z').map(|b| [b]).collect::<Vec<_>>().iter().map(|b| std::str::from_utf8(b).unwrap())), "the first 26 labels must be A to Z")?;
        let t = &c["temperature"];
        Ok(Settings {
            system: text(p.get("system_override").unwrap_or(&p["system"]), "prompt.system")?,
            ask: text(&p["ask"], "prompt.ask")?,
            labels,
            choice: Temperature::parse(&t["choice"], "choice")?,
            score: Temperature::parse(&t["score"], "score")?,
            noul: Temperature::parse(&t["noul"], "noul")?,
            noul_floor: c["noul_floor"].as_f64().filter(|f| (0.0..1.0).contains(f)).ok_or_else(|| anyhow!("serve_config.json: noul_floor"))?,
            idk_below: c["idk"]["cutoff"].as_f64().filter(|f| (0.0..=1.0).contains(f)).ok_or_else(|| anyhow!("serve_config.json: idk.cutoff"))?,
            pictures: c["image"].is_object().then(|| Pictures::from_config(&c["image"])).transpose()?,
            context: 131_072,
        })
    }

    #[cfg(test)]
    pub fn for_tests() -> Settings {
        let labels = (0..255).map(|i| (if i < 26 { ((b'A' + i as u8) as char).to_string() } else { format!("w{i}") }, 32 + i as u32)).collect();
        let t = |v| Temperature::parse(&v, "test").unwrap();
        Settings {
            system: "SYS".into(),
            ask: "ASK".into(),
            labels,
            choice: t(serde_json::json!({"2": 0.79, "3": 0.97, "4": 0.97, "5": 0.97, ">=6": 1.04})),
            score: t(serde_json::json!(0.97)),
            noul: t(serde_json::json!(0.97)),
            noul_floor: 0.801,
            idk_below: 0.8,
            pictures: Some(Pictures { most: 8, pixels: 1_638_400, reread_pixels: 3_276_800, reread_below: 0.8, temperature: t(serde_json::json!({"2": 1.08, "3": 0.81, "4": 0.81, "5": 0.97, ">=6": 1.13})) }),
            context: 131_072,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn temperature_by_option_count() {
        let t = Settings::for_tests().choice;
        assert_eq!([1, 2, 3, 5, 6, 255].map(|n| t.at(n)), [0.79, 0.79, 0.97, 0.97, 1.04, 1.04]);
        let t = Temperature::parse(&json!({"2-9": 1.0, "4": 2.0, "default": 3.0}), "x").unwrap();
        assert_eq!([1, 2, 4, 10].map(|n| t.at(n)), [3.0, 1.0, 2.0, 3.0]);
        assert!(Temperature::parse(&json!({"x": 1.0}), "x").is_err() && Temperature::parse(&json!(0.0), "x").is_err());
    }

    #[test]
    fn a_configuration_read_another_way_is_refused() {
        let labels: Vec<Value> = (b'A'..=b'Z').enumerate().map(|(i, b)| json!([(b as char).to_string(), [32 + i]])).collect();
        let good = json!({"prompt": {"contract": "cygnet", "chat_template": true, "trim": true, "enable_thinking": false, "system": "long", "system_override": "S", "ask": "A", "noul_fallback_own_texts": true},
            "noul_fallback": true, "attention_mode": "bidirectional", "noul_floor_stage": "after_calibrator", "noul_floor": 0.801, "idk": {"cutoff": 0.8},
            "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0}, "wide_labels": labels});
        assert_eq!(Settings::from_serve_config(&good).unwrap().system, "S");
        for (path, v) in [("/attention_mode", json!("causal")), ("/prompt/trim", json!(false)), ("/noul_fallback", json!(false)), ("/wide_labels/3/1", json!([1, 2])), ("/wide_labels/0/0", json!("a")), ("/temperature/noul", json!(-1))] {
            let mut bad = good.clone();
            *bad.pointer_mut(path).unwrap() = v;
            assert!(Settings::from_serve_config(&bad).is_err(), "{path}");
        }
    }
}
