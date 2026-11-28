use anyhow::{Context, Result};
use tokenizers::Tokenizer;

pub struct LlMTokenizer {
    inner: Tokenizer,
}

impl LlMTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path)
            .map_err(|error| anyhow::anyhow!(error))
            .with_context(|| format!("failed to load tokenizer {}", path.display()))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, true)
            .map_err(|error| anyhow::anyhow!(error))
            .context("failed to encode text")?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String> {
        self.inner
            .decode(token_ids, true)
            .map_err(|error| anyhow::anyhow!(error))
            .context("failed to decode token ids")
    }
}
