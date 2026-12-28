//! The laya family: convaiinnovations/laya (Apache-2.0), a decision model on
//! the ModernBERT-large encoder.
//!
//! - prompt: `prompt.rs`, token for token the release's. One sequence per
//!   question: the question, a mask token before each option, the state.
//! - graph: `graph.rs`. A bidirectional trunk of pre-norm layers, one in
//!   three seeing the whole sequence and the others 64 tokens each way, then
//!   two transformer layers with biases and ReLU as the decision head.
//! - read-out: a small scorer at each option's mask token; its logits, over a
//!   temperature by question type and number of options, through a softmax.
//!
//! An encoder has no prefix to share: a state costs its full length again in
//! every question. Several questions run in one pass, blind to each other, on
//! a backend that takes branched sequences, and one at a time on one that
//! does not. `GLINT_LAYA_ROWS=1` forces the second.
//!
//! The release folder holds `tokenizer/`, `encoder/config.json` and
//! `rl_agent_config.json`. A model file carries the architecture, the
//! temperatures and the limits in its manifest (`arch`, `arch.laya`), so only
//! the tokenizer is read from the folder then.

pub mod graph;
pub mod prompt;

use super::{Family, Loaded, Prepared, Sequence, Source, Text};
use crate::backend::{Device, Quant, Weight};
use crate::contract::{Question, Refusal};
use crate::d1q::SafeTensors;
use crate::model::{Level, LinearRef, Trace};
use anyhow::{anyhow, bail, Context, Result};
use graph::{Model, Spec};
use prompt::{Encode, Limits, Prompt, Specials};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

pub struct Laya;

/// (the encoder's config, the release's own settings): the manifest's `arch`
/// and `arch.laya`, else `encoder/config.json` and `rl_agent_config.json`.
fn arch(src: &Source) -> Result<(Value, Value)> {
    if let Some(a) = src.manifest.and_then(|m| m.arch.clone()).filter(Value::is_object) {
        let own = a["laya"].clone();
        if !own.is_object() {
            bail!("the file's manifest has no `arch.laya` (limits, temperatures, head layers)");
        }
        return Ok((a, own));
    }
    Ok((src.read("encoder/config.json")?, src.read("rl_agent_config.json")?))
}

/// The release's temperatures: by question type and number of options, else by type.
#[derive(Clone, Debug)]
pub struct Temperatures {
    by_type: [f64; 3],
    by_options: HashMap<String, f64>,
}

impl Temperatures {
    pub fn from_config(own: &Value) -> Result<Temperatures> {
        let good = |v: &Value, what: &str| match v.as_f64() {
            Some(t) if t.is_finite() && t > 0.0 => Ok(t),
            _ => Err(anyhow!("temperature {what}: {v} is not a number above zero")),
        };
        let mut by_type = [1.0; 3];
        if let Some(a) = own["temperature"].as_array() {
            if a.len() != 3 {
                bail!("`temperature` lists {} values, not one for each of choice, score, noul", a.len());
            }
            for (t, v) in by_type.iter_mut().zip(a) {
                *t = good(v, "by type")?;
            }
        }
        let mut by_options = HashMap::new();
        for (k, v) in own["temperature_by_options"].as_object().into_iter().flatten() {
            by_options.insert(k.clone(), good(v, k)?);
        }
        Ok(Temperatures { by_type, by_options })
    }

    /// `temp_bucket` and its fallback.
    pub fn of(&self, q: &Question) -> Result<f64> {
        let (name, id) = prompt::kind(q)?;
        let size = match q.cardinality() {
            0..=2 => "2",
            3..=5 => "3-5",
            6..=10 => "6-10",
            _ => "11+",
        };
        Ok(self.by_options.get(&format!("{name}:{size}")).copied().unwrap_or(self.by_type[id as usize]))
    }
}

fn limits(own: &Value) -> Result<Limits> {
    let n = |k: &str| own[k].as_u64().filter(|v| *v > 0).map(|v| v as usize).ok_or_else(|| anyhow!("the model's settings have no `{k}`"));
    Ok(Limits { sequence: n("max_len")?, head: n("head_max_len")? })
}

impl Family for Laya {
    fn name(&self) -> &'static str {
        "laya"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["modernbert"]
    }
    fn text(&self, src: &Source, max_tokens: usize) -> Result<Box<dyn Text>> {
        Ok(Box::new(LayaText::load(src, max_tokens)?))
    }
    fn load(&self, dev: &Device, file: &SafeTensors, src: &Source, level: Option<Level>) -> Result<Box<dyn Loaded>> {
        let (arch, own) = arch(src)?;
        let rows = std::env::var_os("GLINT_LAYA_ROWS").is_some_and(|v| v != "0" && !v.is_empty());
        Ok(Box::new(LayaModel { model: Model::load(dev, file, Spec::from_config(&arch, &own)?, level, !rows)? }))
    }

    /// Provisional, from the CPU backend against the exact simulation of the 8-bit file: 132 held-out answers at mean
    /// 0.0088, 99th percentile 0.038, 1.5% of decisions changed; the holds are about twice that. The largest is twice the
    /// largest seen on the 545 answers against float32 (0.138), a longer tail than the sample has. To be checked against
    /// the distances between cards (docs/laya.md).
    fn answer_holds(&self, _float_bits: u32) -> crate::check::Tolerance {
        crate::check::Tolerance { mean: 0.018, p99: 0.08, max: 0.28, flips: 0.04 }
    }
}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl Encode for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

pub struct LayaText {
    pub prompt: Prompt<HfTokenizer>,
    pub temperatures: Temperatures,
    pub max_tokens: usize,
}

impl LayaText {
    pub fn load(src: &Source, max_tokens: usize) -> Result<LayaText> {
        let (_, own) = arch(src)?;
        let folder = if src.release.join("tokenizer/tokenizer.json").is_file() { "tokenizer/" } else { "" };
        let path = src.release.join(format!("{folder}tokenizer.json"));
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let cfg = src.read(&format!("{folder}tokenizer_config.json"))?;
        let name = |k: &str| -> Result<String> {
            let v = &cfg[k];
            v.as_str().or(v["content"].as_str()).map(str::to_string).with_context(|| format!("tokenizer_config.json: no `{k}`"))
        };
        let names = Specials { cls: name("cls_token")?, sep: name("sep_token")?, mask: name("mask_token")? };
        Ok(LayaText { prompt: Prompt::new(HfTokenizer(tok), &names, limits(&own)?)?, temperatures: Temperatures::from_config(&own)?, max_tokens })
    }
}

/// Several requests as one: their passes joined while `limit` rows hold them.
fn join(requests: &[&Prepared], limit: usize) -> Prepared {
    let mut all = Prepared {
        questions: Vec::new(),
        sequences: Vec::new(),
        readouts: Vec::new(),
        slot_readouts: Vec::new(),
        temperatures: Vec::new(),
        input_tokens: 0,
        visuals: Vec::new(),
    };
    for r in requests {
        for s in &r.sequences {
            if all.sequences.last().is_none_or(|l| l.ids.len() + s.ids.len() > limit) {
                all.sequences.push(Sequence { first: all.readouts.len(), ids: Vec::new(), state_len: 0, group: Vec::new(), ends: Vec::new(), slots: Vec::new() });
            }
            let into = all.sequences.last_mut().expect("just pushed");
            let (at, questions) = (into.ids.len(), into.ends.len() as i32);
            into.ids.extend(&s.ids);
            into.group.extend(s.group.iter().map(|g| g + questions));
            into.ends.extend(s.ends.iter().map(|e| e + at));
            into.slots.extend(s.slots.iter().map(|q| q.iter().map(|e| e + at).collect::<Vec<_>>()));
            all.readouts.extend(r.readouts[s.first..s.first + s.ends.len()].iter().map(|q| q.iter().map(|o| vec![o[0] + at as u32]).collect::<Vec<_>>()));
        }
        all.questions.extend(r.questions.iter().cloned());
        all.temperatures.extend(&r.temperatures);
        all.input_tokens += r.input_tokens;
    }
    all
}

impl Text for LayaText {
    fn prepare(&self, body: &Value) -> Result<Prepared, Refusal> {
        let (state, questions) = prompt::parse(body)?;
        let packed = self.prompt.pack(&state, &questions, self.max_tokens)?;
        let temperatures = questions.iter().map(|(_, q)| self.temperatures.of(q)).collect::<Result<_>>().map_err(Refusal::Failed)?;
        Ok(Prepared {
            slot_readouts: Vec::new(),
            temperatures,
            questions,
            readouts: packed.options.iter().map(|o| o.iter().map(|p| vec![*p]).collect()).collect(),
            input_tokens: packed.sequences.iter().map(|s| s.ids.len()).sum(),
            sequences: packed.sequences,
            visuals: Vec::new(),
        })
    }
    fn join(&self, requests: &[&Prepared]) -> Option<Prepared> {
        Some(join(requests, self.max_tokens.min(prompt::PACK)))
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn limit_tokens(&mut self, n: usize) {
        self.max_tokens = self.max_tokens.min(n);
    }
}

pub struct LayaModel {
    pub model: Model,
}

impl Loaded for LayaModel {
    fn level(&self) -> Level {
        self.model.level
    }
    fn device(&self) -> &Device {
        &self.model.dev
    }
    fn linear(&self, name: &str) -> Option<(&Weight, LinearRef, &Quant)> {
        self.model.linear(name)
    }
    fn linear_names(&self) -> Vec<String> {
        self.model.linear_names()
    }

    fn probabilities(&self, prep: &Prepared, cancel: Option<&AtomicBool>, mut trace: Option<Trace>) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(prep.questions.len());
        for seq in &prep.sequences {
            let n = seq.ends.len();
            let ids: Vec<i32> = seq.ids.iter().map(|i| *i as i32).collect();
            // each question's first row, and each row's question type
            let first: Vec<usize> = (0..n).map(|k| if k == 0 { 0 } else { seq.ends[k - 1] + 1 }).collect();
            let mut types = vec![0i32; ids.len()];
            for k in 0..n {
                types[first[k]..=seq.ends[k]].fill(prompt::kind(&prep.questions[seq.first + k].1)?.1);
            }
            let passes: Vec<std::ops::Range<usize>> = if self.model.packed { std::iter::once(0..n).collect() } else { (0..n).map(|k| k..k + 1).collect() };
            for pass in passes {
                let (from, to) = (first[pass.start], seq.ends[pass.end - 1] + 1);
                let rows: Vec<i32> = pass.clone().flat_map(|k| prep.readouts[seq.first + k].iter().map(|o| (o[0] as usize - from) as i32)).collect();
                let group = (pass.len() > 1).then(|| &seq.group[from..to]);
                let reborrow: Option<Trace> = match trace.as_mut() {
                    Some(t) => Some(&mut **t),
                    None => None,
                };
                let logits = self.model.forward(&ids[from..to], &types[from..to], group, &rows, cancel, reborrow)?;
                if let Some(bad) = logits.iter().find(|v| !v.is_finite()) {
                    bail!("the model gave a logit of {bad}");
                }
                let mut at = 0;
                for k in pass {
                    let i = seq.first + k;
                    let scores: Vec<f64> = logits[at..at + prep.readouts[i].len()].iter().map(|v| *v as f64 / prep.temperatures[i]).collect();
                    at += scores.len();
                    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                    let total: f64 = e.iter().sum();
                    let mut p: Vec<f64> = e.iter().map(|v| v / total).collect();
                    if matches!(prep.questions[i].1, Question::Noul { .. }) {
                        p.swap(0, 1); // the model's options are "false" then "true"; the answer reads the first as yes
                    }
                    out.push(p);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn joined_requests_keep_their_questions_apart_and_in_order() {
        let noul = |n: &str| (n.to_string(), Question::Noul { instructions: String::new(), criteria: None });
        // questions of 3 and 2 rows in one pass, its markers at rows 1 and 4
        let request = |first: u32| Prepared {
            questions: vec![noul("a"), noul("b")],
            sequences: vec![Sequence { first: 0, ids: (first..first + 5).collect(), state_len: 0, group: vec![1, 1, 1, 2, 2], ends: vec![2, 4], slots: vec![vec![2], vec![4]] }],
            readouts: vec![vec![vec![1]], vec![vec![4]]],
            slot_readouts: Vec::new(),
            temperatures: vec![first as f64, 1.0],
            input_tokens: 5,
            visuals: Vec::new(),
        };
        let (a, b, c) = (request(10), request(20), request(30));
        let all = join(&[&a, &b, &c], 12);
        assert_eq!((all.questions.len(), all.input_tokens, all.sequences.len()), (6, 15, 2));
        let s = &all.sequences[0];
        assert_eq!((s.first, s.ids.len(), s.ids[5]), (0, 10, 20));
        assert_eq!(s.group, [1, 1, 1, 2, 2, 3, 3, 3, 4, 4]);
        assert_eq!((s.ends.as_slice(), &s.slots[2]), (&[2usize, 4, 7, 9][..], &vec![7]));
        // the third did not fit the first pass: its rows count from its own
        assert_eq!((all.sequences[1].first, all.sequences[1].ids[0], &all.sequences[1].group), (4, 30, &vec![1, 1, 1, 2, 2]));
        assert_eq!(all.readouts.iter().map(|r| r[0][0]).collect::<Vec<_>>(), [1, 4, 6, 9, 1, 4]);
        assert_eq!(all.temperatures, [10.0, 1.0, 20.0, 1.0, 30.0, 1.0]);
    }

    #[test]
    fn temperatures_by_type_and_size() {
        let t = Temperatures::from_config(&json!({"temperature": [1.5, 1.25, 2.0], "temperature_by_options": {"choice:3-5": 1.75, "choice:11+": 0.1}})).unwrap();
        let choice = |n: usize| Question::Choice { instructions: String::new(), criteria: (0..n).map(|i| (i.to_string(), None)).collect() };
        assert_eq!([1, 2, 3, 5, 6, 10, 11].map(|n| t.of(&choice(n)).unwrap()), [1.5, 1.5, 1.75, 1.75, 1.5, 1.5, 0.1]);
        assert_eq!(t.of(&Question::Noul { instructions: String::new(), criteria: None }).unwrap(), 2.0);
        assert!(Temperatures::from_config(&json!({"temperature": [1.0, 0.0, 1.0]})).is_err());
        assert!(Temperatures::from_config(&json!({"temperature_by_options": {"noul:2": "x"}})).is_err());
    }
}
