//! The small conditioning networks, on the host in f32.
//!
//! These are a few hundred multiply-adds per generation, so they run on the
//! CPU. They are *not* bit-identical to PyTorch-MPS (Metal's `sin`/`cos` and
//! the GPU matmul round differently); if that matters for a parity run, move
//! them onto the graph with `resident::build::{sin, cos, linear}`.

use std::f32::consts::PI;

/// stable-audio-tools `NumberConditioner` → `NumberEmbedder` →
/// `TimePositionalEmbedding` → `LearnedPositionalEmbedding(dim=256)` +
/// `Linear(257, features)`.
///
/// Forward for one value `x` already normalised to `[0, 1]`:
/// `f = x · w · 2π` (w: 128 learned frequencies),
/// `fourier = [x, sin(f), cos(f)]` (257), `out = fourier @ Wᵀ + b` (768).
#[derive(Debug, Clone)]
pub struct NumberEmbedder {
    pub min_val: f32,
    pub max_val: f32,
    /// `embedding.0.weights` — `[128]`.
    pub frequencies: Vec<f32>,
    /// `embedding.1.weight` — `[features, 257]`, row-major.
    pub weight: Vec<f32>,
    /// `embedding.1.bias` — `[features]`.
    pub bias: Vec<f32>,
}

impl NumberEmbedder {
    pub fn features(&self) -> usize {
        self.bias.len()
    }

    /// Clamp to `[min, max]`, then `(value − min) / (max − min)`, in
    /// `NumberConditioner.forward`'s order.
    pub fn normalise(&self, value: f32) -> f32 {
        (value.clamp(self.min_val, self.max_val) - self.min_val) / (self.max_val - self.min_val)
    }

    pub fn fourier(&self, x: f32) -> Vec<f32> {
        let half = self.frequencies.len();
        let mut out = Vec::with_capacity(1 + 2 * half);
        out.push(x);
        for w in &self.frequencies {
            out.push((x * w * 2.0 * PI).sin());
        }
        for w in &self.frequencies {
            out.push((x * w * 2.0 * PI).cos());
        }
        out
    }

    /// Embed a raw value (seconds). Returns `[features]`.
    pub fn embed(&self, value: f32) -> Vec<f32> {
        let x = self.fourier(self.normalise(value));
        let inner = x.len();
        assert_eq!(
            self.weight.len(),
            self.features() * inner,
            "to_out weight shape"
        );
        (0..self.features())
            .map(|o| {
                let row = &self.weight[o * inner..(o + 1) * inner];
                row.iter().zip(&x).map(|(w, x)| w * x).sum::<f32>() + self.bias[o]
            })
            .collect()
    }
}

/// `FourierFeatures(1, 256)` in the DiT: `f = 2π · t · w` with `w: [128, 1]`,
/// output `[cos(f), sin(f)]` — cosine first, unlike the number embedder.
pub fn timestep_features(t: f32, weight: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * weight.len());
    for w in weight {
        out.push((2.0 * PI * t * w).cos());
    }
    for w in weight {
        out.push((2.0 * PI * t * w).sin());
    }
    out
}

/// Everything the DiT needs from the conditioners for one generation, in the
/// layouts the transformer consumes.
#[derive(Debug, Clone)]
pub struct Conditioning {
    /// `[tokens, 768]` text embeddings from T5 (padded to `max_length`).
    pub prompt: Vec<f32>,
    pub prompt_tokens: usize,
    /// `[tokens]` 1 for real tokens, 0 for padding.
    pub prompt_mask: Vec<f32>,
    /// `[768]` each.
    pub seconds_start: Vec<f32>,
    pub seconds_total: Vec<f32>,
}

impl Conditioning {
    /// Cross-attention context: `concat([prompt, seconds_start, seconds_total])`
    /// along the token axis → `[tokens + 2, 768]`, with mask extended by two 1s.
    pub fn cross_attention_context(&self) -> (Vec<f32>, Vec<f32>, usize) {
        let width = self.seconds_start.len();
        let mut ctx = self.prompt.clone();
        ctx.extend_from_slice(&self.seconds_start);
        ctx.extend_from_slice(&self.seconds_total);
        let mut mask = self.prompt_mask.clone();
        mask.extend_from_slice(&[1.0, 1.0]);
        debug_assert_eq!(ctx.len(), (self.prompt_tokens + 2) * width);
        (ctx, mask, self.prompt_tokens + 2)
    }

    /// Global conditioning: `concat([seconds_start, seconds_total])` → `[1536]`.
    pub fn global(&self) -> Vec<f32> {
        let mut g = self.seconds_start.clone();
        g.extend_from_slice(&self.seconds_total);
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedder(features: usize) -> NumberEmbedder {
        let freqs: Vec<f32> = (0..128).map(|i| i as f32 * 0.01).collect();
        let inner = 257;
        // Identity-ish weight: output o copies fourier[o % 257].
        let mut weight = vec![0.0; features * inner];
        for o in 0..features {
            weight[o * inner + (o % inner)] = 1.0;
        }
        NumberEmbedder {
            min_val: 0.0,
            max_val: 512.0,
            frequencies: freqs,
            weight,
            bias: vec![0.0; features],
        }
    }

    #[test]
    fn fourier_layout() {
        let e = embedder(768);
        let f = e.fourier(0.0);
        assert_eq!(f.len(), 257);
        assert_eq!(f[0], 0.0);
        assert!(f[1..129].iter().all(|v| *v == 0.0)); // sin(0)
        assert!(f[129..].iter().all(|v| *v == 1.0)); // cos(0)
        let out = e.embed(0.0);
        assert_eq!(out.len(), 768);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[200], 1.0);
    }

    #[test]
    fn normalisation_clamps() {
        let e = embedder(8);
        assert_eq!(e.normalise(256.0), 0.5);
        assert_eq!(e.normalise(-5.0), 0.0);
        assert_eq!(e.normalise(9999.0), 1.0);
    }

    #[test]
    fn timestep_cos_first() {
        let f = timestep_features(0.0, &[1.0, 2.0]);
        assert_eq!(f, [1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn context_concatenation() {
        let c = Conditioning {
            prompt: vec![1.0; 2 * 3],
            prompt_tokens: 2,
            prompt_mask: vec![1.0, 0.0],
            seconds_start: vec![2.0; 3],
            seconds_total: vec![3.0; 3],
        };
        let (ctx, mask, tokens) = c.cross_attention_context();
        assert_eq!(tokens, 4);
        assert_eq!(ctx.len(), 12);
        assert_eq!(&ctx[6..9], &[2.0, 2.0, 2.0]);
        assert_eq!(mask, [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(c.global().len(), 6);
    }
}
