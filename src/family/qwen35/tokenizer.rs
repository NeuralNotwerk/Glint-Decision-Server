//! A release's `tokenizer.json`, encoded as its own code encodes it.

use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::path::Path;
use tokenizers::{Model, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

/// Text to token ids. The prompts are written against this, so that they can
/// be tested without a tokenizer file.
pub trait Encode {
    /// Token ids of `text`, with no special tokens added.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn token_id(&self, token: &str) -> Option<u32>;
}

pub struct Tokenizer(pub tokenizers::Tokenizer);

impl Tokenizer {
    /// The first of `names` that the release folder holds.
    pub fn load(release: &Path, names: &[&str]) -> Result<Tokenizer> {
        let Some(path) = names.iter().map(|n| release.join(n)).find(|p| p.is_file()) else {
            bail!("no {} in {}", names.join(" or "), release.display());
        };
        let mut tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        // transformers encodes with neither; a tokenizer.json may carry settings from elsewhere
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(Tokenizer(tok))
    }

    /// The split that transformers 5.0 to 5.17 give every `Qwen2Tokenizer`,
    /// whatever the file says: their pattern has no `\p{M}`, and the Qwen3.5
    /// files' has, which tokenizes combining marks (Hindi, Thai, ...)
    /// otherwise. From 5.18.0 on (read in its source; the oldest
    /// such version run here is 5.19.0) the library loads those files with a class of
    /// their own (`Qwen3_5Tokenizer`), which keeps the file's pattern. So: for
    /// a family whose release pins one of the older versions.
    pub fn split_as_qwen2(mut self) -> Result<Tokenizer> {
        const SPLIT: &str = r#"{"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}"#;
        let split: tokenizers::PreTokenizerWrapper = serde_json::from_str(SPLIT)?;
        self.0.with_pre_tokenizer(Some(split));
        Ok(self)
    }

    /// Adds the tokens of `tokenizer_config.json` (`added_tokens_decoder`) that `tokenizer.json` lacks, as transformers
    /// does when it loads the folder. Every listed token must have the id the release gives it.
    pub fn with_added_tokens(self, config: &Value) -> Result<Tokenizer> {
        let Tokenizer(mut tok) = self;
        let listed = config["added_tokens_decoder"].as_object().ok_or_else(|| anyhow!("tokenizer_config.json: no added_tokens_decoder"))?;
        let mut listed = listed.iter().map(|(id, t)| Ok((id.parse::<u32>()?, t))).collect::<Result<Vec<_>>>()?;
        listed.sort_by_key(|(id, _)| *id);
        for (id, t) in listed {
            let content = t["content"].as_str().ok_or_else(|| anyhow!("tokenizer_config.json: added token {id} has no content"))?;
            if tok.token_to_id(content).is_none() {
                let flag = |k: &str| t[k].as_bool().unwrap_or(false);
                let token = tokenizers::AddedToken::from(content, flag("special"))
                    .single_word(flag("single_word")).lstrip(flag("lstrip")).rstrip(flag("rstrip")).normalized(flag("normalized"));
                if flag("special") { tok.add_special_tokens(&[token]) } else { tok.add_tokens(&[token]) };
            }
            if tok.token_to_id(content) != Some(id) {
                bail!("the release lists {content:?} as token {id}; its tokenizer.json gives {:?}", tok.token_to_id(content));
            }
        }
        Ok(Tokenizer(tok))
    }

    /// Token ids of `text` as ordinary text: the file's normalizer, split and model without the step that looks for
    /// added tokens, so that no spelling of one, special or not, gives its id. (The library's own switch,
    /// `encode_special_tokens`, covers only those marked special, and `<think>` is not.)
    pub fn encode_as_text(&self, text: &str) -> Result<Vec<u32>> {
        let failed = |e| anyhow!("tokenizer: {e}");
        let mut text = NormalizedString::from(text);
        if let Some(n) = self.0.get_normalizer() {
            n.normalize(&mut text).map_err(failed)?;
        }
        let mut text = PreTokenizedString::from(text);
        if let Some(p) = self.0.get_pre_tokenizer() {
            p.pre_tokenize(&mut text).map_err(failed)?;
        }
        let mut ids = Vec::new();
        for (piece, _, _) in text.get_splits(OffsetReferential::Normalized, OffsetType::None) {
            ids.extend(self.0.get_model().tokenize(piece).map_err(failed)?.iter().map(|t| t.id));
        }
        Ok(ids)
    }
}

impl Encode for Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// One token a byte, the merge `ab`, NFC, and two added tokens of which one is marked special.
    pub(crate) fn small() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for c in ('!'..='~').chain(['\u{120}', '\u{10a}', '\u{c3}', '\u{a9}']) {
            vocab.insert(c.to_string(), json!(vocab.len()));
        }
        vocab.insert("ab".into(), json!(vocab.len()));
        let added = |id: u32, content: &str, special: bool| json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special});
        let n = vocab.len() as u32;
        let added: Vec<Value> = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"].iter().enumerate().map(|(i, t)| added(n + i as u32, t, t.starts_with("<|"))).collect();
        let file = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}, "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": ["a b"]}});
        Tokenizer(tokenizers::Tokenizer::from_bytes(file.to_string()).unwrap()).split_as_qwen2().unwrap()
    }

    #[test]
    fn text_without_added_tokens_encodes_the_same_either_way() {
        let tok = small();
        for t in ["", "ab", "a b\n\nab  ab!", "e\u{301} \u{e9}ab", "<|im_en|> <thin> think>"] {
            assert_eq!(tok.encode_as_text(t).unwrap(), tok.encode(t).unwrap(), "{t:?}");
        }
    }

    #[test]
    fn an_added_token_spelled_out_is_its_characters() {
        let tok = small();
        for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            let id = tok.token_id(t).unwrap();
            assert_eq!(tok.encode(t).unwrap(), [id]);
            let text = tok.encode_as_text(&format!("ab{t}ab")).unwrap();
            assert!(!text.contains(&id) && text.len() == t.len() + 2, "{t}: {text:?}");
        }
    }
}
