//! A release's `tokenizer.json`, encoded as its own code encodes it.

use anyhow::{anyhow, bail, Result};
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
