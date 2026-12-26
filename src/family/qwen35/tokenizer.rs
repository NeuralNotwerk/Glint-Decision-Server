//! A release's `tokenizer.json`, encoded as its own code encodes it.

use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::path::Path;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;

/// How transformers' `Qwen2Tokenizer` splits text into words before the byte
/// pairs: `\p{L}+` where the Qwen3.5 `tokenizer.json` files have
/// `[\p{L}\p{M}]+`. The class builds its own splitter and ignores the file's.
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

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

    /// The tokenizer as transformers' `Qwen2Tokenizer` makes it from the same folder (measured on 5.7.0, 5.14.1 and 5.17.0;
    /// 5.27.1 follows the file). It differs from `tokenizer.json` taken as it is in two ways, and a model trained and
    /// served with such a version saw these tokens:
    ///  - words end at a combining mark, which changes Hindi, Thai and Arabic with vowel signs, among others;
    ///  - the tokens of `tokenizer_config.json` (`added_tokens_decoder`) that `tokenizer.json` lacks are added.
    pub fn as_qwen2(self, config: &Value) -> Result<Tokenizer> {
        let Tokenizer(mut tok) = self;
        let mut split = serde_json::to_value(tok.get_pre_tokenizer())?;
        match split.pointer_mut("/pretokenizers/0/pattern/Regex") {
            Some(pattern) => *pattern = QWEN2_SPLIT.into(),
            None => bail!("tokenizer.json does not split text the way the Qwen tokenizers do"),
        }
        tok.with_pre_tokenizer(Some(serde_json::from_value::<PreTokenizerWrapper>(split)?));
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
