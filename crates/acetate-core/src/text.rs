//! Prompt tokenisation for the T5 encoder (`tokenizer.json` from
//! Hugging Face `t5-base`), padded to `max_length` as stable-audio-tools'
//! `T5Conditioner` does (`padding="max_length", truncation=True`).

use std::path::Path;

use anyhow::{anyhow, Context, Result};

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    max_length: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    /// `[max_length]` token ids, 0 (`<pad>`) after the text.
    pub ids: Vec<u32>,
    /// `[max_length]` 1 for real tokens (including `</s>`), 0 for padding.
    pub mask: Vec<u32>,
}

impl Encoded {
    pub fn real_tokens(&self) -> usize {
        self.mask.iter().filter(|m| **m == 1).count()
    }
}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>, max_length: usize) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref())
            .map_err(|e| anyhow!("{}: {e}", path.as_ref().display()))?;
        Ok(Self { inner, max_length })
    }

    pub fn encode(&self, prompt: &str) -> Result<Encoded> {
        let enc = self
            .inner
            .encode(prompt, true)
            .map_err(|e| anyhow!("tokenise {prompt:?}: {e}"))
            .context("T5 tokenizer")?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        ids.truncate(self.max_length);
        let real = ids.len();
        ids.resize(self.max_length, 0);
        let mut mask = vec![1u32; real];
        mask.resize(self.max_length, 0);
        Ok(Encoded { ids, mask })
    }
}
