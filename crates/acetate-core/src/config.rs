//! Model hyper-parameters.
//!
//! Pinned from `RoyalCities/Foundation-1/model_config.json`, which is the
//! Stable Audio Open 1.0 architecture byte for byte except `sample_size`
//! (882000 = 20 s vs SAO's 2097152 = 47.5 s). Nothing here is inferred; the
//! weight loader fails on shape if a checkpoint disagrees.

use serde::{Deserialize, Serialize};

/// Oobleck autoencoder; only the decoder half runs at inference.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OobleckConfig {
    pub out_channels: usize,
    pub channels: usize,
    pub c_mults: Vec<usize>,
    pub strides: Vec<usize>,
    pub latent_dim: usize,
    pub use_snake: bool,
    pub final_tanh: bool,
}

impl OobleckConfig {
    /// Product of strides: one latent frame covers this many samples.
    pub fn downsampling_ratio(&self) -> usize {
        self.strides.iter().product()
    }
}

/// `google/t5-base` (v1.0) encoder.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct T5Config {
    pub d_model: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    pub layer_norm_epsilon: f32,
    pub max_length: usize,
}

/// Fourier-feature "number" conditioner for `seconds_start` / `seconds_total`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NumberCondConfig {
    pub min_val: f32,
    pub max_val: f32,
    /// Output width (== cond_dim, 768).
    pub features: usize,
}

/// Diffusion transformer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DitConfig {
    /// Latent channels in and out (64).
    pub io_channels: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    /// Cross-attention context width (768).
    pub cond_token_dim: usize,
    /// Global (prepended) conditioning width (1536 = 2 × 768).
    pub global_cond_dim: usize,
    /// Fourier timestep feature width before its MLP (256).
    pub timestep_features_dim: usize,
    pub project_cond_tokens: bool,
}

impl DitConfig {
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }
    /// SwiGLU inner width: stable-audio-tools' `FeedForward` uses
    /// `inner_dim = int(dim * mult)` with `mult = 4` and no ⅔ GLU correction,
    /// so 6144 for 1536 (`models/transformer.py`). This is what gives the DiT
    /// its ~1.05 B parameters.
    pub fn ff_inner_dim(&self) -> usize {
        self.embed_dim * 4
    }
    /// Cross-attention keys/values use 12 heads of 64 for 24 query heads
    /// (diffusers: `num_key_value_attention_heads = 12`); each KV head serves
    /// two query heads.
    pub fn cross_kv_heads(&self) -> usize {
        self.cond_token_dim / self.head_dim()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    pub sample_rate: u32,
    pub audio_channels: usize,
    /// Native training window in samples (Foundation-1: 882000 = 20 s).
    pub sample_size: usize,
    pub decoder: OobleckConfig,
    pub t5: T5Config,
    pub number_cond: NumberCondConfig,
    pub dit: DitConfig,
}

impl ModelConfig {
    /// Foundation-1 / Stable Audio Open 1.0.
    pub fn foundation1() -> Self {
        Self {
            sample_rate: 44_100,
            audio_channels: 2,
            sample_size: 882_000,
            decoder: OobleckConfig {
                out_channels: 2,
                channels: 128,
                c_mults: vec![1, 2, 4, 8, 16],
                strides: vec![2, 4, 4, 8, 8],
                latent_dim: 64,
                use_snake: true,
                final_tanh: false,
            },
            t5: T5Config {
                d_model: 768,
                d_kv: 64,
                d_ff: 3072,
                num_layers: 12,
                num_heads: 12,
                vocab_size: 32_128,
                relative_attention_num_buckets: 32,
                relative_attention_max_distance: 128,
                layer_norm_epsilon: 1e-6,
                max_length: 128,
            },
            number_cond: NumberCondConfig {
                min_val: 0.0,
                max_val: 512.0,
                features: 768,
            },
            dit: DitConfig {
                io_channels: 64,
                embed_dim: 1536,
                depth: 24,
                num_heads: 24,
                cond_token_dim: 768,
                global_cond_dim: 1536,
                timestep_features_dim: 256,
                project_cond_tokens: false,
            },
        }
    }

    /// Same architecture, 47.5 s window.
    pub fn stable_audio_open_1_0() -> Self {
        Self {
            sample_size: 2_097_152,
            ..Self::foundation1()
        }
    }

    /// Latent frames for a duration, rounded up to the autoencoder hop.
    pub fn latent_len_for_seconds(&self, seconds: f32) -> usize {
        let samples = (seconds * self.sample_rate as f32).ceil() as usize;
        samples.div_ceil(self.decoder.downsampling_ratio())
    }

    /// Latent frames for the full native window.
    pub fn native_latent_len(&self) -> usize {
        self.sample_size.div_ceil(self.decoder.downsampling_ratio())
    }

    /// Seconds for `bars` bars of 4/4 at `bpm`.
    pub fn bars_to_seconds(bpm: f32, bars: u32) -> f32 {
        bars as f32 * 4.0 * 60.0 / bpm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foundation1_dims() {
        let c = ModelConfig::foundation1();
        assert_eq!(c.decoder.downsampling_ratio(), 2048);
        assert_eq!(c.dit.head_dim(), 64);
        assert_eq!(c.dit.ff_inner_dim(), 6144);
        assert_eq!(c.dit.cross_kv_heads(), 12);
        assert_eq!(c.native_latent_len(), 431); // 882000 / 2048 rounded up
        assert_eq!(c.latent_len_for_seconds(7.5), 162);
    }

    #[test]
    fn sao_window() {
        assert_eq!(
            ModelConfig::stable_audio_open_1_0().native_latent_len(),
            1024
        );
    }

    #[test]
    fn bars() {
        assert_eq!(ModelConfig::bars_to_seconds(120.0, 4), 8.0);
        assert!((ModelConfig::bars_to_seconds(128.0, 8) - 15.0).abs() < 1e-6);
    }
}
