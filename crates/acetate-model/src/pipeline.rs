//! Prompt → loop: the three networks plus the host-side sampler, wired the
//! way stable-audio-tools' `generate_diffusion_cond` wires them.

use std::path::Path;

use acetate_core::conditioning::{timestep_features, Conditioning, NumberEmbedder};
use acetate_core::config::ModelConfig;
use acetate_core::sampler::{self, apply_cfg, SamplerConfig, VModel};
use acetate_core::text::Tokenizer;
use acetate_core::weights::{names, Checkpoint, ModelFiles};
use anyhow::{bail, Context, Result};

use crate::decoder::Decoder;
use crate::dit::{Dit, DitInputs};
use crate::t5::T5Encoder;

pub struct Model {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub t5: T5Encoder,
    pub seconds_start: NumberEmbedder,
    pub seconds_total: NumberEmbedder,
    pub dit: Dit,
    pub decoder: Decoder,
}

/// Loader knobs that depend on how a checkpoint was exported.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Snake `alpha`/`beta` stored in log scale (stable-audio-tools default).
    pub snake_logscale: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            snake_logscale: true,
        }
    }
}

impl Model {
    pub fn load(dir: impl AsRef<Path>, config: ModelConfig, opts: &LoadOptions) -> Result<Self> {
        let files = ModelFiles::in_dir(&dir);
        let missing = files.missing();
        if !missing.is_empty() {
            bail!(
                "missing model files: {}",
                missing
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        let main = Checkpoint::open(&files.main)?;
        let t5_ckpt = Checkpoint::open(&files.t5_weights)?;
        let tokenizer = Tokenizer::load(&files.t5_tokenizer, config.t5.max_length)?;
        let t5 = T5Encoder::load(&t5_ckpt, &config.t5).context("T5 encoder weights")?;
        let number = |id: &str| -> Result<NumberEmbedder> {
            let p = names::number_embedder(id);
            let freqs = main.get(&format!("{p}.sinusoidal.weights"))?;
            let half = freqs.data.len();
            let w = main.expect(
                &format!("{p}.to_out.weight"),
                &[config.number_cond.features, 2 * half + 1],
            )?;
            let b = main.expect(&format!("{p}.to_out.bias"), &[config.number_cond.features])?;
            Ok(NumberEmbedder {
                min_val: config.number_cond.min_val,
                max_val: config.number_cond.max_val,
                frequencies: freqs.data,
                weight: w.data,
                bias: b.data,
            })
        };
        let seconds_start = number("seconds_start")?;
        let seconds_total = number("seconds_total")?;
        let dit = Dit::load(&main, &config.dit).context("DiT weights")?;
        let decoder = Decoder::load(&main, &config.decoder, opts.snake_logscale)
            .context("decoder weights")?;
        Ok(Self {
            config,
            tokenizer,
            t5,
            seconds_start,
            seconds_total,
            dit,
            decoder,
        })
    }

    /// Text + timing → the DiT's conditioning.
    pub fn condition(&self, prompt: &str, seconds_total: f32) -> Result<Conditioning> {
        let enc = self.tokenizer.encode(prompt)?;
        let embeddings = self.t5.encode(&enc.ids, &enc.mask)?;
        Ok(Conditioning {
            prompt: embeddings,
            prompt_tokens: enc.ids.len(),
            prompt_mask: enc.mask.iter().map(|m| *m as f32).collect(),
            seconds_start: self.seconds_start.embed(0.0),
            seconds_total: self.seconds_total.embed(seconds_total),
        })
    }
}

/// The DiT with classifier-free guidance, as the sampler's model.
pub struct GuidedDit<'a> {
    pub dit: &'a Dit,
    pub latent_len: usize,
    pub context: Vec<f32>,
    pub null_context: Vec<f32>,
    pub ctx_tokens: usize,
    pub context_bias: Vec<f32>,
    pub global_cond: Vec<f32>,
    pub cfg_scale: f32,
    pub cfg_rescale: f32,
    pub calls: usize,
}

impl<'a> GuidedDit<'a> {
    pub fn new(
        dit: &'a Dit,
        latent_len: usize,
        cond: &Conditioning,
        sampler: &SamplerConfig,
    ) -> Self {
        let (context, mask, ctx_tokens) = cond.cross_attention_context();
        Self {
            dit,
            latent_len,
            null_context: vec![0.0; context.len()],
            context,
            ctx_tokens,
            context_bias: Dit::context_bias(&mask),
            global_cond: cond.global(),
            cfg_scale: sampler.cfg_scale,
            cfg_rescale: sampler.cfg_rescale,
            calls: 0,
        }
    }

    fn call(&mut self, x_in: &[f32], t_features: &[f32], context: &[f32]) -> Result<Vec<f32>> {
        self.calls += 1;
        self.dit.predict(&DitInputs {
            x: x_in,
            latent_len: self.latent_len,
            t_features,
            global_cond: &self.global_cond,
            context,
            ctx_tokens: self.ctx_tokens,
            context_bias: &self.context_bias,
        })
    }
}

impl VModel for GuidedDit<'_> {
    fn predict_v(&mut self, x_in: &[f32], t: f32) -> Result<Vec<f32>> {
        let tf = timestep_features(t, &self.dit.timestep_freqs);
        let cond = self.call(x_in, &tf, &self.context.clone())?;
        if self.cfg_scale == 1.0 {
            return Ok(cond);
        }
        // Unconditional branch: zeroed cross-attention context, same mask
        // and global conditioning, as DiffusionTransformer's CFG batch does.
        let uncond = self.call(x_in, &tf, &self.null_context.clone())?;
        Ok(apply_cfg(&cond, &uncond, self.cfg_scale, self.cfg_rescale))
    }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: String,
    /// Length to render, in seconds; the latent canvas is this rounded up to
    /// the autoencoder hop, and `seconds_total` conditioning is this rounded
    /// up to a whole second.
    pub seconds: f32,
    pub seed: u64,
    pub sampler: SamplerConfig,
    /// Render the model's full native window (what the reference does) and
    /// crop afterwards, instead of a canvas sized to `seconds`.
    pub full_window: bool,
}

pub struct Output {
    /// Planar channels at the model's sample rate, uncropped.
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: u32,
    pub latent_frames: usize,
    pub dit_calls: usize,
}

impl Model {
    pub fn generate(
        &self,
        req: &Request,
        mut progress: impl FnMut(&str, usize, usize),
    ) -> Result<Output> {
        let c = &self.config;
        let frames = if req.full_window {
            c.native_latent_len()
        } else {
            c.latent_len_for_seconds(req.seconds)
        };
        let seconds_total = req.seconds.ceil();
        progress("conditioning", 0, 1);
        let cond = self.condition(&req.prompt, seconds_total)?;
        let latent = c.dit.io_channels * frames;

        // Standard-normal latent noise from the seed.
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(req.seed);
        let noise: Vec<f32> = (0..latent)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let mut sde_noise =
            sampler::GaussianNoise(rand_chacha::ChaCha8Rng::seed_from_u64(req.seed ^ 0x5eed));

        let mut model = GuidedDit::new(&self.dit, frames, &cond, &req.sampler);
        let latents = sampler::sample(&mut model, &noise, &req.sampler, &mut sde_noise, |i, n| {
            progress("denoising", i, n)
        })?;
        progress("decoding", 0, 1);
        let channels = self.decoder.decode(&latents, frames)?;
        Ok(Output {
            channels,
            sample_rate: c.sample_rate,
            latent_frames: frames,
            dit_calls: model.calls,
        })
    }
}
