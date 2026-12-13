//! Initial latent noise, drawn the way the reference draws it.
//!
//! stable-audio-tools' `generate_diffusion_cond` does
//!
//! ```python
//! torch.manual_seed(seed)
//! noise = torch.randn([batch_size, model.io_channels, sample_size], device=device)
//! ```
//!
//! On MPS that is the first call on a freshly seeded generator, so it reads
//! Philox draw 0, and a Float32 `randn` builds a Normal/Float32 MPSGraph random
//! op (mean 0, standard deviation 1, no scale or shift ops after it:
//! `aten/src/ATen/native/mps/operations/Distributions.mm`, `random_mps_impl`
//! and `normal_mps_impl`, PyTorch 2.10). metal-bridge's
//! [`random::normal_from_state`] runs that op for an explicit generator
//! state, so the same seed and shape give the same bytes as `ref/noise.f32`.
//!
//! Apple does not promise the MPSGraph random stream is stable across macOS
//! releases; compare against a reference dumped on the same OS build.

use anyhow::{Context, Result};
use metal_bridge::ops::Precision;
use metal_bridge::random;

/// Philox draws consumed between `torch.manual_seed` and the initial `randn`.
pub const INITIAL_NOISE_DRAW: u64 = 0;

/// `torch.randn([1, channels, frames], device="mps")` right after
/// `torch.manual_seed(seed)`, row-major (`[channels, frames]`).
pub fn initial(seed: u64, channels: usize, frames: usize) -> Result<Vec<f32>> {
    let state = random::state(seed, INITIAL_NOISE_DRAW);
    random::normal_from_state(&state, &[1, channels, frames], Precision::F32)
        .with_context(|| format!("initial noise [1, {channels}, {frames}] for seed {seed}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The state the reference's generator feeds MPSGraph after
    /// `manual_seed`: `[1, philox(seed, 0), seed_lo, seed_hi]`.
    #[test]
    fn seeds_the_first_draw() {
        let s = random::state(7, INITIAL_NOISE_DRAW);
        assert_eq!(s[0], 1);
        assert_eq!(&s[1..5], &random::philox(7, 0));
        assert_eq!((s[5], s[6]), (7, 0));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn unsupported_off_macos() {
        let err = initial(0, 64, 4).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<metal_bridge::Error>(),
            Some(metal_bridge::Error::Unsupported)
        ));
    }

    /// Byte parity with `torch.randn` needs `ref/noise.f32` from the Mac; here
    /// only determinism, seed sensitivity and plausible moments.
    #[cfg(target_os = "macos")]
    #[test]
    fn deterministic_standard_normal() {
        let (channels, frames) = (64, 256);
        let a = initial(42, channels, frames).unwrap();
        let b = initial(42, channels, frames).unwrap();
        let c = initial(43, channels, frames).unwrap();
        assert_eq!(a.len(), channels * frames);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert_ne!(a, c);
        let n = a.len() as f64;
        let mean = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = a
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "variance {var}");
    }
}
