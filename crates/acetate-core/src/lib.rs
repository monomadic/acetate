//! Backend-agnostic pieces of a Stable Audio Open / Foundation-1 runtime.
//!
//! - [`config`]: the pinned architecture.
//! - [`weights`]: safetensors access, shape checks, weight-norm folding.
//! - [`text`]: T5 tokenisation.
//! - [`conditioning`]: number embedders, timestep features, context layout.
//! - [`sampler`]: k-diffusion v-objective sampling on the host.
//! - [`audio`]: WAV out, bar trimming.
//!
//! Nothing here touches a GPU; `acetate-model` builds the networks on
//! `metal-bridge` and plugs into [`sampler::VModel`].

pub mod audio;
pub mod conditioning;
pub mod config;
pub mod sampler;
pub mod text;
pub mod weights;

pub use config::ModelConfig;
