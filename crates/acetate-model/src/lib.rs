//! Stable Audio Open / Foundation-1 networks on `metal-bridge`.
//!
//! - [`t5`]: the text encoder.
//! - [`dit`]: the diffusion transformer, one graph per latent length.
//! - [`decoder`]: the Oobleck decoder.
//! - [`noise`]: initial latent noise, bit-matching MPS `torch.randn`.
//! - [`pipeline`]: load everything, condition, sample, decode.
//! - [`feeds`], [`graph`], [`resident`]: plumbing shared by the three.
//!
//! Everything compiles on every platform; the GPU paths return
//! `metal_bridge::Error::Unsupported` off macOS.

pub mod decoder;
pub mod dit;
pub mod feeds;
pub mod graph;
pub mod noise;
pub mod pipeline;
pub mod resident;
pub mod t5;

pub use pipeline::{LoadOptions, Model, Output, Request};
