//! The prompt, the packed question set and the answer tokens, token for token
//! as the model's release builds them (`prompt.py`, `attention.pack_set`,
//! `runner.SlotReader._sequences`).
//!
//! Served question types: `noul`, `choice`, `score`, and the typed answers
//! read at vocabulary slots: multiple choice, a number estimated on a range,
//! `box` and `boxes`. The reads from the state (text / number / date) need
//! the release's pointer head and are refused.

use crate::pyjson;
use aho_corasick::{AhoCorasick, MatchKind};
use crate::contract::{is_close, round_half_even, Question, SPOKEN};
use crate::readout::{Grid, INSTANCES, THOUSANDTHS};
use crate::family::Sequence;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
/// A zero-width space after a special token's first character: it reads the
/// same and is no longer the token.
pub const BREAK: char = '\u{200b}';
const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

/// Text to token ids, with no special tokens added.
pub trait Encode: Send + Sync {
    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>>;
    /// Each token with the bytes of `text` it covers, [start, stop).
    fn spans(&self, _text: &str) -> anyhow::Result<Vec<(u32, usize, usize)>> {
        anyhow::bail!("this tokenizer gives no offsets")
    }
}

/// What is read at one answer position: per option, the tokens that stand for it.
pub type Groups = std::sync::Arc<Vec<Vec<u32>>>;

/// A box edge's values as the prompt writes them: thousandths, 0 to 999.
const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];

/// Python's `format(x, "g")`.
pub fn py_g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let strip = |t: &str| if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t.to_string() };
    if (-4..6).contains(&exp) {
        strip(&format!("{x:.*}", (5 - exp) as usize))
    } else {
        format!("{}e{}{:02}", strip(mantissa), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// How an estimate's grid is read: the tokenizer's own numbers, or codes.
enum GridSlot {
    Number(Vec<Vec<u32>>),
    /// The bins as a score's digits or a choice's option codes.
    Coded(Question),
}

pub struct Prompt<E: Encode> {
    pub enc: E,
    specials: Option<AhoCorasick>,
    pub bos: String,
    pub lead: String,
    pub codes_scheme: u32,
    pub set_size: usize,
    /// Whether the checkpoint reads grids as the tokenizer's numbers (`d1_numbers`).
    pub numbers: bool,
    number_cache: Mutex<HashMap<(u64, u64, usize, i64), Option<Groups>>>,
    #[allow(clippy::type_complexity)]
    alias_cache: Mutex<HashMap<Vec<String>, Vec<(String, u32)>>>,
    ids_cache: Mutex<HashMap<String, Option<u32>>>,
}

/// Option codes: the labels when they already are single letters, else A..Z,
/// else the scheme's codes: 00.. (1) or A..Z, AA, AB.. (2).
pub fn option_codes(labels: &[&str], scheme: u32) -> Vec<String> {
    let labs: Vec<&str> = labels.iter().map(|l| l.trim()).collect();
    let letter = |s: &str| {
        let mut c = s.chars();
        matches!((c.next(), c.next()), (Some(ch), None) if ch.is_alphabetic())
    };
    if !labs.is_empty() && labs.iter().all(|l| letter(l)) {
        return labs.iter().map(|s| s.to_string()).collect();
    }
    let letters: Vec<String> = ('A'..='Z').map(String::from).collect();
    if labs.len() <= 26 {
        return letters[..labs.len()].to_vec();
    }
    if scheme == 2 {
        let mut all = letters.clone();
        for a in 'A'..='Z' {
            for b in 'A'..='Z' {
                all.push(format!("{a}{b}"));
            }
        }
        all.truncate(labs.len());
        return all;
    }
    (0..labs.len()).map(|i| format!("{i:02}")).collect()
}

fn fallback_pool() -> Vec<String> {
    let mut pool: Vec<String> = ('A'..='Z').map(String::from).collect();
    pool.extend((0..100).map(|i| format!("{i:02}")));
    pool.extend(('a'..='z').map(String::from));
    pool.extend((0..200).map(|i| format!("#{i}")));
    for a in 'A'..='Z' {
        for b in 'A'..='Z' {
            pool.push(format!("{a}{b}"));
        }
    }
    pool
}

fn option_line(code: &str, label: &str, desc: Option<&str>) -> String {
    // option style "desc": the description, else the name with its underscores as spaces
    let text = match desc {
        Some(d) if !d.is_empty() => d.to_string(),
        _ => label.replace('_', " "),
    };
    format!("{code} {text}")
}

impl<E: Encode> Prompt<E> {
    /// `special_tokens`: every special token's text; the caller's text never
    /// encodes to one (`plain`).
    pub fn new(enc: E, special_tokens: &[String], bos: &str, lead: &str, codes_scheme: u32, set_size: usize) -> anyhow::Result<Self> {
        let names: Vec<&String> = special_tokens.iter().filter(|n| n.chars().count() > 1 && !n.contains(BREAK)).collect();
        let specials = if names.is_empty() {
            None
        } else {
            Some(AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(names)?)
        };
        Ok(Prompt {
            enc,
            specials,
            bos: bos.to_string(),
            lead: lead.to_string(),
            codes_scheme,
            set_size: set_size.max(1),
            numbers: false,
            number_cache: Mutex::new(HashMap::new()),
            alias_cache: Mutex::new(HashMap::new()),
            ids_cache: Mutex::new(HashMap::new()),
        })
    }

    /// `text` as the caller's text: every special token in it broken by a
    /// zero-width space after its first character, again until none is left.
    pub fn plain(&self, text: &str) -> String {
        let Some(ac) = &self.specials else { return text.to_string() };
        let mut text = text.to_string();
        loop {
            let mut out = String::with_capacity(text.len() + 8);
            let mut last = 0;
            let mut n = 0;
            for m in ac.find_iter(&text) {
                let first = text[m.start()..].chars().next().map_or(0, char::len_utf8);
                out.push_str(&text[last..m.start() + first]);
                out.push(BREAK);
                out.push_str(&text[m.start() + first..m.end()]);
                last = m.end();
                n += 1;
            }
            if n == 0 {
                return text;
            }
            out.push_str(&text[last..]);
            text = out;
        }
    }

    /// The token of `text` when it is exactly one.
    fn single(&self, text: &str) -> anyhow::Result<Option<u32>> {
        if let Some(hit) = self.ids_cache.lock().unwrap().get(text) {
            return Ok(*hit);
        }
        let ids = self.enc.encode(text)?;
        let one = if ids.len() == 1 { Some(ids[0]) } else { None };
        self.ids_cache.lock().unwrap().insert(text.to_string(), one);
        Ok(one)
    }

    /// The distinct single tokens among `texts`, in order.
    fn single_ids(&self, texts: &[&str]) -> anyhow::Result<Vec<u32>> {
        let mut out = Vec::new();
        for t in texts {
            if let Some(id) = self.single(t)? {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Every label's distinct single-token code: (code, token).
    pub fn aliases(&self, labels: &[&str]) -> anyhow::Result<Vec<(String, u32)>> {
        let codes = option_codes(labels, self.codes_scheme);
        if let Some(hit) = self.alias_cache.lock().unwrap().get(&codes) {
            return Ok(hit.clone());
        }
        let mut used: Vec<u32> = Vec::new();
        let mut out: Vec<(String, u32)> = Vec::new();
        let pool = fallback_pool();
        for code in &codes {
            let take = |raw: &str, used: &mut Vec<u32>, out: &mut Vec<(String, u32)>| -> anyhow::Result<bool> {
                match self.single(raw)? {
                    Some(id) if !used.contains(&id) => {
                        used.push(id);
                        out.push((raw.to_string(), id));
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            };
            if take(code, &mut used, &mut out)? {
                continue;
            }
            let mut found = false;
            for raw in &pool {
                if take(raw, &mut used, &mut out)? {
                    found = true;
                    break;
                }
            }
            if !found {
                anyhow::bail!("no single-token alias left for {} options", codes.len());
            }
        }
        self.alias_cache.lock().unwrap().insert(codes, out.clone());
        Ok(out)
    }

    /// Each grid value times `scale` as the tokenizer writes it, plain and
    /// after a space, one token a form: None when a value is no integer or
    /// takes more than one token (`prompt.number_ids`).
    fn number_ids(&self, grid: Grid, scale: i64) -> anyhow::Result<Option<Groups>> {
        let key = (grid.low.to_bits(), grid.high.to_bits(), grid.size, scale);
        if let Some(hit) = self.number_cache.lock().unwrap().get(&key) {
            return Ok(hit.clone());
        }
        let mut groups = Vec::with_capacity(grid.size);
        let mut all = true;
        for i in 0..grid.size {
            let v = grid.value(i) * scale as f64;
            let n = round_half_even(v);
            if !is_close(n, v, 1e-6) {
                all = false;
                break;
            }
            let text = format!("{}", n as i64);
            let group = self.single_ids(&[&text, &format!(" {text}")])?;
            if group.is_empty() || self.single(&text)?.is_none() {
                all = false;
                break;
            }
            groups.push(group);
        }
        let out = if all { Some(Groups::new(groups)) } else { None };
        self.number_cache.lock().unwrap().insert(key, out.clone());
        Ok(out)
    }

    /// A grid's slot: the tokenizer's numbers where the checkpoint reads them
    /// so and every value is one token, else the grid's codes (`prompt.grid_slot`).
    fn grid_slot(&self, instructions: &str, grid: Grid, scale: i64) -> anyhow::Result<GridSlot> {
        if self.numbers {
            if let Some(groups) = self.number_ids(grid, scale)? {
                return Ok(GridSlot::Number((*groups).clone()));
            }
        }
        let labels: Vec<String> = (0..grid.size).map(|i| py_g(grid.value(i))).collect();
        Ok(GridSlot::Coded(if grid.size <= 10 {
            Question::Score { instructions: instructions.to_string(), criteria: labels }
        } else {
            Question::Choice { instructions: instructions.to_string(), criteria: labels.into_iter().enumerate().map(|(i, v)| (i.to_string(), Some(v))).collect() }
        }))
    }

    /// A box edge's readout: the thousandths as number tokens. A checkpoint
    /// that reads its edges as codes is not served.
    fn edge_groups(&self) -> anyhow::Result<Groups> {
        if !self.numbers {
            anyhow::bail!("this checkpoint reads box edges as codes, which gds does not serve");
        }
        self.number_ids(THOUSANDTHS, 1000)?.ok_or_else(|| anyhow::anyhow!("the tokenizer does not write every number from 0 to 999 as one token"))
    }

    /// Whether `box` and `boxes` can be read with this tokenizer.
    pub fn reads_boxes(&self) -> bool {
        self.edge_groups().is_ok()
    }

    /// The question as the prompt writes it, before `plain`.
    pub fn question_block(&self, q: &Question) -> anyhow::Result<String> {
        const EDGE_LEGEND: &str = "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge.";
        Ok(match q {
            Question::Box { instructions } => format!(
                "{instructions}\n\nPresence is yes or no. {EDGE_LEGEND} Reply with yes or no at present, then one number at top, bottom, left and right."
            ),
            Question::Bbox { .. } | Question::Span { .. } => anyhow::bail!("d1 has no such question"),
            Question::Boxes { instructions, .. } => format!(
                "{instructions}\n\nEvery one of them, {INSTANCES} at most, in reading order (left edge, then top). Present k is yes when there are at least k. {EDGE_LEGEND} Reply with yes or no at each present, then its top, bottom, left and right."
            ),
            Question::Estimate { instructions, unit, .. } => {
                let (low, high, size) = q.grid().expect("an estimate has a grid");
                let grid = Grid { low, high, size };
                let unit = unit.as_ref().map_or(String::new(), |u| format!(" {u}"));
                match self.grid_slot(instructions, grid, 1)? {
                    GridSlot::Number(_) => format!(
                        "{instructions}\n\nEstimate from {} to {}{unit}, in steps of {}. Reply with the number only.",
                        py_g(low),
                        py_g(high),
                        py_g(grid.step())
                    ),
                    GridSlot::Coded(bins) => {
                        let (first, last) = match &bins {
                            Question::Choice { criteria, .. } => {
                                let labels: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                                let codes = self.aliases(&labels)?;
                                (codes[0].0.clone(), codes[codes.len() - 1].0.clone())
                            }
                            _ => ("0".to_string(), (size - 1).to_string()),
                        };
                        format!(
                            "{instructions}\n\nEstimate from {} to {}{unit} on {size} equally spaced values, step {}: {first} is {}, {last} is {}. Reply with the code only.",
                            py_g(low),
                            py_g(high),
                            py_g(grid.step()),
                            py_g(low),
                            py_g(high)
                        )
                    }
                }
            }
            Question::Multiple { instructions, criteria } => {
                let lines: Vec<String> = criteria
                    .iter()
                    .map(|(name, desc)| {
                        let said = desc.as_deref().filter(|d| !d.is_empty()).unwrap_or(name);
                        format!("{}: {said}", serde_json::to_string(name).expect("a string"))
                    })
                    .collect();
                format!("{instructions}\n\nOptions:\n{}\n\nReply with yes or no for each option.", lines.join("\n"))
            }
            Question::Noul { instructions, criteria } => {
                let extra = match criteria {
                    Some(c) if !c.is_empty() => {
                        let side = |k: &str| c.get(k).map_or("None".to_string(), crate::pyrepr::py_str);
                        format!("\nYes: {}\nNo: {}", side("true"), side("false"))
                    }
                    _ => String::new(),
                };
                format!("{instructions}{extra}\n\nReply with yes or no only.")
            }
            Question::Choice { instructions, criteria } => {
                let labels: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                let lines: Vec<String> = self
                    .aliases(&labels)?
                    .iter()
                    .zip(criteria)
                    .map(|((code, _), (label, desc))| option_line(code, label, desc.as_deref()))
                    .collect();
                format!("{instructions}\n\nOptions:\n{}\n\nReply with the option code only.", lines.join("\n"))
            }
            Question::Score { instructions, criteria } => {
                let legend: Vec<String> = criteria.iter().enumerate().map(|(i, name)| format!("{i} {name}")).collect();
                format!("{instructions}\n\n{}\n\nReply with a single digit 0-{} only.", legend.join("\n"), criteria.len() - 1)
            }
        })
    }

    /// What is read at each of a question's answer positions, in order
    /// (`prompt.question_slots`): one for a noul, a choice, a score or an
    /// estimate; a yes or no an option for a multiple choice; a presence and
    /// four edges a block for a box or boxes.
    pub fn slot_groups(&self, q: &Question) -> anyhow::Result<Vec<Groups>> {
        let yes_no = || -> anyhow::Result<Groups> { Ok(Groups::new(self.readout_groups(&Question::Noul { instructions: String::new(), criteria: None })?)) };
        Ok(match q {
            Question::Multiple { criteria, .. } => vec![yes_no()?; criteria.len()],
            Question::Box { .. } | Question::Boxes { .. } => {
                let blocks = match q {
                    Question::Boxes { max, .. } => max.unwrap_or(INSTANCES),
                    _ => 1,
                };
                let (presence, edge) = (yes_no()?, self.edge_groups()?);
                let mut out = Vec::with_capacity(5 * blocks);
                for _ in 0..blocks {
                    out.push(presence.clone());
                    out.extend(std::iter::repeat_n(edge.clone(), EDGES.len()));
                }
                out
            }
            _ => vec![Groups::new(self.readout_groups(q)?)],
        })
    }

    /// Token ids to score, one group per option; an option scores its best form.
    pub fn readout_groups(&self, q: &Question) -> anyhow::Result<Vec<Vec<u32>>> {
        match q {
            Question::Estimate { instructions, .. } => {
                let (low, high, size) = q.grid().expect("an estimate has a grid");
                match self.grid_slot(instructions, Grid { low, high, size }, 1)? {
                    GridSlot::Number(groups) => Ok(groups),
                    GridSlot::Coded(bins) => self.readout_groups(&bins),
                }
            }
            Question::Multiple { .. } | Question::Box { .. } | Question::Boxes { .. } | Question::Bbox { .. } | Question::Span { .. } => {
                anyhow::bail!("a question with several answer positions has no single readout")
            }
            Question::Noul { .. } => {
                let (yes, no) = (self.single_ids(&YES_FORMS)?, self.single_ids(&NO_FORMS)?);
                if yes.is_empty() || no.is_empty() {
                    anyhow::bail!("tokenizer has no single-token yes/no");
                }
                Ok(vec![yes, no])
            }
            Question::Score { criteria, .. } => (0..criteria.len())
                .map(|i| {
                    let g = self.single_ids(&[&i.to_string()])?;
                    if g.is_empty() {
                        anyhow::bail!("score with {} levels needs single-token digits", criteria.len());
                    }
                    Ok(g)
                })
                .collect(),
            Question::Choice { criteria, .. } => {
                let labels: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                let mut groups = Vec::new();
                for (code, tid) in self.aliases(&labels)? {
                    let mut g = vec![tid];
                    if let Some(extra) = self.single(&format!(" {code}"))? {
                        if extra != tid {
                            g.push(extra);
                        }
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
        }
    }

    /// The state as the block before `QUESTION:` (style `json_only`): text as
    /// it is, anything else as `json.dumps(state, ensure_ascii=False, indent=2)`.
    pub fn state_block(state: &Value) -> String {
        match state {
            Value::String(s) => format!("{s}\n\n"),
            other => format!("{}\n\n", pyjson::dumps_indent2(other)),
        }
    }

    /// What opens each question after a state.
    fn header(state: &Value) -> &'static str {
        if state.is_null() {
            ""
        } else {
            "QUESTION:\n"
        }
    }

    /// Everything before the first question (no system turn): the media's
    /// markup at the head of the user turn (`media`, written by the family's
    /// processor, not caller text), then the state. With no state (null) the
    /// question follows the media directly.
    pub fn prefix_text(&self, state: &Value, media: &str) -> String {
        let body = if state.is_null() {
            String::new()
        } else {
            format!("{}\n{}", self.plain(&Self::state_block(state)), Self::header(state))
        };
        format!("{}{IM_START}user\n{media}{body}", self.bos)
    }

    /// A question and the assistant header, up to the answer slot.
    pub fn suffix_text(&self, q: &Question) -> anyhow::Result<String> {
        Ok(self.suffix_layout(q)?.0)
    }

    /// The suffix, and each answer position's token offset from its last
    /// token (`prompt.suffix_layout`): one position, at zero, for a noul, a
    /// choice, a score and an estimate; a named marker each for the others
    /// (`marked_suffix`), the position being the token of its colon.
    pub fn suffix_layout(&self, q: &Question) -> anyhow::Result<(String, Vec<usize>)> {
        let head = format!("{}{IM_END}\n{IM_START}assistant\n{}", self.plain(&self.question_block(q)?), self.lead);
        let (names, after): (Vec<String>, &str) = match q {
            Question::Box { .. } => (std::iter::once("present").chain(EDGES).map(str::to_string).collect(), ""),
            Question::Boxes { max, .. } => {
                let blocks = max.unwrap_or(INSTANCES);
                let names = (1..=blocks).flat_map(|k| std::iter::once("present").chain(EDGES).map(move |name| format!("{name} {k}"))).collect();
                // the last block ends on the newline a next block would follow, where the colon and it are one token
                (names, if blocks < INSTANCES { "\n" } else { "" })
            }
            Question::Multiple { criteria, .. } => (criteria.iter().map(|(name, _)| serde_json::to_string(name).expect("a string")).collect(), ""),
            _ => return Ok((head, vec![0])),
        };
        let mut text = head;
        let mut ends = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            text.push_str(&self.plain(name));
            text.push(':');
            ends.push(text.len());
        }
        if !after.is_empty() {
            let with = format!("{text}{after}");
            let spans = self.enc.spans(&with)?;
            if spans.last().is_some_and(|(_, start, stop)| with[*start..*stop].trim_end().ends_with(':')) {
                text = with;
            }
        }
        let spans = self.enc.spans(&text)?;
        let mut back = Vec::with_capacity(ends.len());
        for end in ends {
            let mut hit = spans.iter().enumerate().filter(|(_, (_, start, stop))| *start < end && end <= *stop);
            let (Some((at, (_, start, stop))), None) = (hit.next(), hit.next()) else {
                anyhow::bail!("a slot marker must have an exact colon token position");
            };
            // The colon may share its token with following whitespace, never with the next marker's text.
            if !text[end..*stop].trim().is_empty() || !text[*start..*stop].trim_end().ends_with(':') {
                anyhow::bail!("a slot marker token must end with its colon and optional whitespace");
            }
            back.push(spans.len() - 1 - at);
        }
        if back.last() != Some(&0) || back.windows(2).any(|w| w[0] <= w[1]) {
            anyhow::bail!("slots must be increasing positions inside their question, ending at its last token");
        }
        Ok((text, back))
    }

    /// A request's sequences: up to `set_size` questions packed after their
    /// state, `[state][q1]..[qN]`, each ending at its own answer slot. The
    /// first question is tokenized with the state, as its lone prompt is;
    /// each further one on its own, behind the question header. `spoken`:
    /// the questions asked aloud, by index, each with its clip's markup,
    /// which takes the place of its text (the answer positions count from
    /// the question's end, so it does not move them).
    pub fn sequences(&self, state: &Value, media: &str, questions: &[Question], spoken: &[(usize, String)]) -> anyhow::Result<Vec<Sequence>> {
        let prefix = self.prefix_text(state, media);
        let header = Self::header(state);
        let mut layouts: Vec<(String, Vec<usize>)> = questions.iter().map(|q| self.suffix_layout(q)).collect::<anyhow::Result<_>>()?;
        for (i, markup) in spoken {
            // the instructions open every question's text, so the first mark is theirs
            layouts[*i].0 = layouts[*i].0.replacen(SPOKEN, markup, 1);
        }
        let mut out = Vec::new();
        for (chunk, first) in layouts.chunks(self.set_size).zip((0..).step_by(self.set_size)) {
            let mut ids = self.enc.encode(&format!("{prefix}{}", chunk[0].0))?;
            let state_len = ids.len().saturating_sub(self.enc.encode(&chunk[0].0)?.len());
            let mut group = vec![-1i32; state_len];
            group.resize(ids.len(), 1);
            let positions = |end: usize, back: &[usize], own: usize| -> anyhow::Result<Vec<usize>> {
                if back.iter().any(|b| *b >= own) {
                    anyhow::bail!("an answer position falls outside its question");
                }
                Ok(back.iter().map(|b| end - b).collect())
            };
            let mut slots = vec![positions(ids.len() - 1, &chunk[0].1, ids.len() - state_len)?];
            for (k, (suffix, back)) in chunk[1..].iter().enumerate() {
                let own = self.enc.encode(&format!("{header}{suffix}"))?;
                group.extend(std::iter::repeat_n(k as i32 + 2, own.len()));
                ids.extend(&own);
                slots.push(positions(ids.len() - 1, back, own.len())?);
            }
            let ends = slots.iter().map(|s| *s.last().expect("a slot")).collect();
            out.push(Sequence { first, ids, state_len, group, ends, slots });
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::contract::{parse_question, parse_question_of, parse_questions, Types};
    use serde_json::json;

    /// A toy tokenizer: a few known multi-character tokens, else one token per character.
    pub struct Toy;
    const WORDS: [&str; 12] = ["<|im_start|>", "<|im_end|>", "<s>", "<think></think>", "yes", "Yes", "YES", "no", "No", "NO", "QUESTION:", " A"];
    impl Encode for Toy {
        fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
            let mut out = Vec::new();
            let mut rest = text;
            'outer: while !rest.is_empty() {
                for (i, w) in WORDS.iter().enumerate() {
                    if rest.starts_with(w) {
                        out.push(1_000_000 + i as u32);
                        rest = &rest[w.len()..];
                        continue 'outer;
                    }
                }
                let c = rest.chars().next().unwrap();
                out.push(c as u32);
                rest = &rest[c.len_utf8()..];
            }
            Ok(out)
        }
        fn spans(&self, text: &str) -> anyhow::Result<Vec<(u32, usize, usize)>> {
            let mut out = Vec::new();
            let mut at = 0;
            'outer: while at < text.len() {
                for (i, w) in WORDS.iter().enumerate() {
                    if text[at..].starts_with(w) {
                        out.push((1_000_000 + i as u32, at, at + w.len()));
                        at += w.len();
                        continue 'outer;
                    }
                }
                let c = text[at..].chars().next().unwrap();
                out.push((c as u32, at, at + c.len_utf8()));
                at += c.len_utf8();
            }
            Ok(out)
        }
    }

    pub fn toy(set_size: usize) -> Prompt<Toy> {
        let specials = vec!["<|im_start|>".to_string(), "<|im_end|>".to_string(), "<s>".to_string(), "<image>".to_string()];
        Prompt::new(Toy, &specials, "<s>", "<think></think>", 2, set_size).unwrap()
    }

    fn noul(text: &str) -> Question {
        Question::Noul { instructions: text.into(), criteria: None }
    }

    #[test]
    fn option_codes_follow_the_release() {
        assert_eq!(option_codes(&["billing", "shipping"], 2), ["A", "B"]);
        assert_eq!(option_codes(&["x", "y", "z"], 2), ["x", "y", "z"], "single letters are their own codes");
        assert_eq!(option_codes(&[" Q ", "R"], 2), ["Q", "R"], "labels are stripped first");
        assert_eq!(option_codes(&["x", "yy"], 2), ["A", "B"]);
        let many: Vec<String> = (0..30).map(|i| format!("opt{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        let two = option_codes(&many, 2);
        assert_eq!((two[25].as_str(), two[26].as_str(), two[29].as_str()), ("Z", "AA", "AD"));
        let one = option_codes(&many, 1);
        assert_eq!((one[0].as_str(), one[29].as_str()), ("00", "29"));
    }

    #[test]
    fn question_blocks() {
        let p = toy(16);
        assert_eq!(p.question_block(&noul("Is it urgent?")).unwrap(), "Is it urgent?\n\nReply with yes or no only.");
        let with = parse_question(&json!({"type": "noul", "instructions": "Refund?", "criteria": {"true": "asks for money back", "false": null}})).unwrap();
        assert_eq!(p.question_block(&with).unwrap(), "Refund?\nYes: asks for money back\nNo: None\n\nReply with yes or no only.");
        let empty = parse_question(&json!({"type": "noul", "instructions": "Refund?", "criteria": {}})).unwrap();
        assert_eq!(p.question_block(&empty).unwrap(), "Refund?\n\nReply with yes or no only.");
        let choice = parse_question(&json!({"type": "choice", "instructions": "Which?", "criteria": {"off_topic": null, "core": "Central", "blank": ""}})).unwrap();
        assert_eq!(p.question_block(&choice).unwrap(), "Which?\n\nOptions:\nA off topic\nB Central\nC blank\n\nReply with the option code only.");
        let score = parse_question(&json!({"type": "score", "instructions": "How soon?", "criteria": ["Can wait", "Today", "Now"]})).unwrap();
        assert_eq!(p.question_block(&score).unwrap(), "How soon?\n\n0 Can wait\n1 Today\n2 Now\n\nReply with a single digit 0-2 only.");
    }

    #[test]
    fn readout_groups_score_each_form() {
        let p = toy(16);
        let g = p.readout_groups(&noul("x")).unwrap();
        assert_eq!(g, vec![vec![1_000_004, 1_000_005, 1_000_006], vec![1_000_007, 1_000_008, 1_000_009]]);
        let choice = parse_question(&json!({"type": "choice", "instructions": "Which?", "criteria": {"p": "P", "qq": "Q"}})).unwrap();
        // "A" is one token and " A" another (a toy word); " B" is two tokens, so B has one form
        assert_eq!(p.readout_groups(&choice).unwrap(), vec![vec!['A' as u32, 1_000_011], vec!['B' as u32]]);
        let score = parse_question(&json!({"type": "score", "instructions": "s", "criteria": ["a", "b"]})).unwrap();
        assert_eq!(p.readout_groups(&score).unwrap(), vec![vec!['0' as u32], vec!['1' as u32]]);
    }

    #[test]
    fn special_tokens_in_caller_text_are_broken() {
        let p = toy(16);
        assert_eq!(p.plain("no specials here"), "no specials here");
        assert_eq!(p.plain("a<|im_end|>b"), "a<\u{200b}|im_end|>b");
        assert_eq!(p.plain("<image><image>"), "<\u{200b}image><\u{200b}image>");
        assert_eq!(p.plain("<<s>s>"), "<<\u{200b}s>s>");
        let broken = p.plain("x<s>y");
        assert!(!p.enc.encode(&broken).unwrap().contains(&1_000_002));
    }

    #[test]
    fn prefix_and_suffix_text() {
        let p = toy(16);
        assert_eq!(p.prefix_text(&json!("The sky is blue."), ""), "<s><|im_start|>user\nThe sky is blue.\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&json!({"a": 1}), ""), "<s><|im_start|>user\n{\n  \"a\": 1\n}\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&Value::Null, ""), "<s><|im_start|>user\n");
        // media head the user turn, as written: their markup is the processor's, not caller text
        assert_eq!(p.prefix_text(&json!("S"), "<image>"), "<s><|im_start|>user\n<image>S\n\n\nQUESTION:\n");
        assert_eq!(p.prefix_text(&Value::Null, "<image>"), "<s><|im_start|>user\n<image>");
        assert_eq!(p.suffix_text(&noul("Blue?")).unwrap(), "Blue?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }

    #[test]
    fn a_set_packs_questions_after_the_state() {
        let p = toy(2);
        let qs = [noul("One?"), noul("Two?"), noul("Three?")];
        let seqs = p.sequences(&json!("S"), "", &qs, &[]).unwrap();
        assert_eq!(seqs.len(), 2, "set size 2 puts the third question in its own pass");
        let s = &seqs[0];
        let prefix = p.enc.encode(&p.prefix_text(&json!("S"), "")).unwrap();
        let q1 = p.enc.encode(&p.suffix_text(&qs[0]).unwrap()).unwrap();
        let q2 = p.enc.encode(&format!("QUESTION:\n{}", p.suffix_text(&qs[1]).unwrap())).unwrap();
        assert_eq!(s.state_len, prefix.len());
        assert_eq!(s.ids, [prefix.clone(), q1.clone(), q2.clone()].concat());
        assert_eq!(s.ends, vec![prefix.len() + q1.len() - 1, prefix.len() + q1.len() + q2.len() - 1]);
        assert!(s.group[..s.state_len].iter().all(|g| *g == -1));
        assert!(s.group[s.state_len..s.state_len + q1.len()].iter().all(|g| *g == 1));
        assert!(s.group[s.state_len + q1.len()..].iter().all(|g| *g == 2));
        assert_eq!((seqs[1].first, seqs[1].ends.len()), (2, 1));
        assert_eq!(seqs[1].group.iter().filter(|g| **g == 1).count(), seqs[1].ids.len() - seqs[1].state_len);
    }

    #[test]
    fn requests_are_refused_with_what_to_change() {
        let bad = |v: Value| parse_questions(Some(&v)).unwrap_err().0;
        assert_eq!(bad(json!({})), "\"questions\" must be a non-empty object");
        assert_eq!(parse_questions(None).unwrap_err().0, "\"questions\" must be a non-empty object");
        assert!(bad(json!({"a": {"type": "bogus", "instructions": "q"}})).starts_with("questions.a: \"type\" must be one of"));
        assert!(bad(json!({"a": {"type": "text", "instructions": "q"}})).contains("not served"));
        assert!(bad(json!({"a": {"type": "noul", "instructions": "  "}})).contains("instructions"));
        assert!(bad(json!({"a": {"type": "choice", "instructions": "q", "criteria": ["x"]}})).contains("names the options"));
        assert!(bad(json!({"a": {"type": "choice", "instructions": "q", "criteria": {"x": "X"}, "multiple": true}})).contains("multiple"));
        assert!(bad(json!({"a": {"type": "score", "instructions": "q", "criteria": ["only"]}})).contains("2 to 10"));
        assert!(bad(json!({"a": {"type": "noul", "instructions": "q", "criteria": ["x"]}})).contains("criteria"));
        assert!(bad(json!({"a": {"instructions": "c", "criteria": {"k": null}}})).contains("\"type\" must be one of"), "the release refuses a question without a type");
        let ok = parse_questions(Some(&json!({"z": {"type": "noul", "instructions": "q"}, "a": {"type": "choice", "instructions": "c", "criteria": {"k": null}}}))).unwrap();
        assert_eq!((ok[0].0.as_str(), ok[1].0.as_str()), ("z", "a"), "questions keep the request's order");
    }

    #[test]
    fn numbers_print_as_python_g() {
        let data: Value = serde_json::from_str(include_str!("../../../tests/data/typed_answers.json")).unwrap();
        let values = [0.0, 1.0, 0.5, 100000.0, 1000000.0, 1234567.0, 0.0001, 0.00001, 5e-06, 0.1 + 0.2, 123456.5, 2.5e-05, -20.0, 0.007874015748031496, 1e22];
        for (v, want) in values.iter().zip(data["expected"]["g"].as_array().unwrap()) {
            assert_eq!(py_g(*v), want.as_str().unwrap(), "{v}");
        }
    }

    #[test]
    fn typed_questions_mark_their_answer_positions() {
        let p = toy(4);
        let multi = parse_question_of(&json!({"type": "choice", "multiple": true, "instructions": "Which?", "criteria": {"a": "first", "b": null}}), &Types { slots: true, ..Types::default() }).unwrap();
        let (text, back) = p.suffix_layout(&multi).unwrap();
        assert!(text.ends_with("<think></think>\"a\":\n\"b\":"), "{text}");
        assert!(text.contains("\"a\": first\n\"b\": b\n\nReply with yes or no for each option."));
        assert_eq!(back, [5, 0], "each marker's colon, counted back from the last token");
        let seqs = p.sequences(&json!("s"), "", &[noul("one?"), multi.clone(), noul("two?")], &[]).unwrap();
        assert_eq!(seqs[0].slots.iter().map(Vec::len).collect::<Vec<_>>(), [1, 2, 1]);
        assert_eq!(seqs[0].ends, seqs[0].slots.iter().map(|s| *s.last().unwrap()).collect::<Vec<_>>());
        for (k, slots) in seqs[0].slots.iter().enumerate() {
            for at in slots {
                assert_eq!(seqs[0].group[*at], k as i32 + 1, "a position lies inside its own question");
            }
        }
        assert_eq!(p.slot_groups(&multi).unwrap().len(), 2);
        // the toy tokenizer writes numbers digit by digit: no boxes, and an estimate falls back to codes
        assert!(!p.reads_boxes());
        let est = parse_question_of(&json!({"type": "number", "instructions": "How many?", "range": [0, 4], "step": 0.5}), &Types { slots: true, ..Types::default() }).unwrap();
        assert!(p.question_block(&est).unwrap().ends_with("Estimate from 0 to 4 on 9 equally spaced values, step 0.5: 0 is 0, 8 is 4. Reply with the code only."));
        assert_eq!(p.readout_groups(&est).unwrap().len(), 9);
    }
}
