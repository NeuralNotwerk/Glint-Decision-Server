//! A release's `tokenizer.json`, encoded as its own code encodes it.

use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::path::Path;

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
