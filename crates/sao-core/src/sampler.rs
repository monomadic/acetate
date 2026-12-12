//! k-diffusion sampling for a v-objective model, as stable-audio-tools runs
//! it (`inference/sampling.py::sample_k` with `K.external.VDenoiser`).
//!
//! Everything here is plain f32 on the host; only the model call runs on the
//! GPU. Order of operations follows k-diffusion so a port can match PyTorch
//! to the ULP once the model itself matches.
//!
//! Defaults for Stable Audio Open / Foundation-1: 100 steps, `sigma_min 0.3`,
//! `sigma_max 500`, `rho 1`, `cfg_scale 7`, sampler `dpmpp-3m-sde`. The SDE
//! samplers draw from a `BrownianTreeNoiseSampler` (torchsde) in the
//! reference, which this crate does not reproduce; use `DpmPp2M` (ODE,
//! deterministic) for parity work and `DpmPp3MSde` with the Gaussian noise
//! sampler for listening.

use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    Euler,
    DpmPp2M,
    DpmPp3MSde,
}

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub kind: SamplerKind,
    pub steps: usize,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub rho: f32,
    /// Classifier-free guidance scale applied to the raw v prediction.
    pub cfg_scale: f32,
    /// `cfg_rescale` from stable-audio-tools (0 = off).
    pub cfg_rescale: f32,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            kind: SamplerKind::DpmPp2M,
            steps: 100,
            sigma_min: 0.3,
            sigma_max: 500.0,
            rho: 1.0,
            cfg_scale: 7.0,
            cfg_rescale: 0.0,
        }
    }
}

/// `K.sampling.get_sigmas_polyexponential(n, sigma_min, sigma_max, rho)`:
/// `ramp = linspace(1, 0, n) ** rho`, `sigmas = exp(ramp * (ln σmax − ln σmin) + ln σmin)`,
/// then a trailing 0.
pub fn sigmas_polyexponential(n: usize, sigma_min: f32, sigma_max: f32, rho: f32) -> Vec<f32> {
    assert!(n >= 1);
    let (lmin, lmax) = (sigma_min.ln(), sigma_max.ln());
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        // torch.linspace(1, 0, n)[i] = 1 - i / (n - 1)
        let ramp = if n == 1 {
            1.0
        } else {
            1.0 - i as f32 / (n - 1) as f32
        };
        let ramp = ramp.powf(rho);
        out.push((ramp * (lmax - lmin) + lmin).exp());
    }
    out.push(0.0);
    out
}

/// `K.external.VDenoiser` scalings with `sigma_data = 1`.
#[derive(Debug, Clone, Copy)]
pub struct VScalings {
    pub c_skip: f32,
    pub c_out: f32,
    pub c_in: f32,
}

pub fn v_scalings(sigma: f32) -> VScalings {
    let sigma_data = 1.0f32;
    let s2 = sigma * sigma + sigma_data * sigma_data;
    VScalings {
        c_skip: (sigma_data * sigma_data) / s2,
        c_out: -sigma * sigma_data / s2.sqrt(),
        c_in: 1.0 / s2.sqrt(),
    }
}

/// `VDenoiser.sigma_to_t`: `atan(sigma / sigma_data) / pi * 2`.
pub fn sigma_to_t(sigma: f32) -> f32 {
    (sigma / 1.0).atan() / PI * 2.0
}

/// The model as the sampler sees it: given the scaled input `x_in = x * c_in`
/// and the timestep `t`, return the raw v prediction (same shape), already
/// combined across the conditional and unconditional branches.
pub trait VModel {
    fn predict_v(&mut self, x_in: &[f32], t: f32) -> anyhow::Result<Vec<f32>>;
}

/// Classifier-free guidance on raw model outputs, as
/// `ConditionedDiffusionModelWrapper` does before `VDenoiser` rescales:
/// `uncond + (cond − uncond) * scale`, then optional rescale toward the
/// conditional output's standard deviation.
pub fn apply_cfg(cond: &[f32], uncond: &[f32], scale: f32, rescale: f32) -> Vec<f32> {
    let guided: Vec<f32> = cond
        .iter()
        .zip(uncond)
        .map(|(c, u)| u + (c - u) * scale)
        .collect();
    if rescale <= 0.0 {
        return guided;
    }
    let std = |v: &[f32]| {
        let n = v.len() as f32;
        let mean = v.iter().sum::<f32>() / n;
        (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1.0)).sqrt()
    };
    let (sc, sg) = (std(cond), std(&guided));
    let factor = sc / sg;
    guided
        .iter()
        .map(|g| rescale * (g * factor) + (1.0 - rescale) * g)
        .collect()
}

/// `denoised = model(x * c_in, t) * c_out + x * c_skip`.
fn denoise(model: &mut dyn VModel, x: &[f32], sigma: f32) -> anyhow::Result<Vec<f32>> {
    let s = v_scalings(sigma);
    let x_in: Vec<f32> = x.iter().map(|v| v * s.c_in).collect();
    let v = model.predict_v(&x_in, sigma_to_t(sigma))?;
    Ok(v.iter()
        .zip(x)
        .map(|(v, x)| v * s.c_out + x * s.c_skip)
        .collect())
}

/// Source of standard-normal draws for the SDE samplers.
pub trait NoiseSampler {
    fn draw(&mut self, count: usize, sigma_from: f32, sigma_to: f32) -> Vec<f32>;
}

/// Plain Gaussian noise. Not torchsde's Brownian tree, so SDE output will
/// not match PyTorch bit for bit even with the same seed.
pub struct GaussianNoise<R: rand::Rng>(pub R);

impl<R: rand::Rng> NoiseSampler for GaussianNoise<R> {
    fn draw(&mut self, count: usize, _from: f32, _to: f32) -> Vec<f32> {
        use rand_distr::{Distribution, StandardNormal};
        (0..count)
            .map(|_| StandardNormal.sample(&mut self.0))
            .collect()
    }
}

/// Run the sampler. `noise` is standard normal of the latent's size; the
/// sampler multiplies it by `sigmas[0]` itself, as `sample_k` does.
pub fn sample(
    model: &mut dyn VModel,
    noise: &[f32],
    config: &SamplerConfig,
    noise_sampler: &mut dyn NoiseSampler,
    mut on_step: impl FnMut(usize, usize),
) -> anyhow::Result<Vec<f32>> {
    let sigmas =
        sigmas_polyexponential(config.steps, config.sigma_min, config.sigma_max, config.rho);
    let mut x: Vec<f32> = noise.iter().map(|n| n * sigmas[0]).collect();
    match config.kind {
        SamplerKind::Euler => sample_euler(model, &mut x, &sigmas, &mut on_step)?,
        SamplerKind::DpmPp2M => sample_dpmpp_2m(model, &mut x, &sigmas, &mut on_step)?,
        SamplerKind::DpmPp3MSde => {
            sample_dpmpp_3m_sde(model, &mut x, &sigmas, noise_sampler, &mut on_step)?
        }
    }
    Ok(x)
}

/// `K.sampling.sample_euler` with `s_churn = 0`.
fn sample_euler(
    model: &mut dyn VModel,
    x: &mut [f32],
    sigmas: &[f32],
    on_step: &mut impl FnMut(usize, usize),
) -> anyhow::Result<()> {
    let n = sigmas.len() - 1;
    for i in 0..n {
        on_step(i, n);
        let denoised = denoise(model, x, sigmas[i])?;
        // d = (x - denoised) / sigma ; x = x + d * (sigma_next - sigma)
        let dt = sigmas[i + 1] - sigmas[i];
        for (xi, di) in x.iter_mut().zip(&denoised) {
            let d = (*xi - di) / sigmas[i];
            *xi += d * dt;
        }
    }
    Ok(())
}

/// `K.sampling.sample_dpmpp_2m` (deterministic multistep, log-sigma space).
fn sample_dpmpp_2m(
    model: &mut dyn VModel,
    x: &mut [f32],
    sigmas: &[f32],
    on_step: &mut impl FnMut(usize, usize),
) -> anyhow::Result<()> {
    let n = sigmas.len() - 1;
    let sigma_fn = |t: f32| (-t).exp();
    let t_fn = |sigma: f32| -(sigma.ln());
    let mut old_denoised: Option<Vec<f32>> = None;
    for i in 0..n {
        on_step(i, n);
        let denoised = denoise(model, x, sigmas[i])?;
        let (t, t_next) = (t_fn(sigmas[i]), t_fn(sigmas[i + 1]));
        let h = t_next - t;
        let ratio = sigma_fn(t_next) / sigma_fn(t);
        let decay = (-h).exp_m1(); // (-h).expm1()
        match (&old_denoised, sigmas[i + 1] == 0.0) {
            (Some(old), false) => {
                let h_last = t - t_fn(sigmas[i - 1]);
                let r = h_last / h;
                for ((xi, di), oi) in x.iter_mut().zip(&denoised).zip(old) {
                    let denoised_d = (1.0 + 1.0 / (2.0 * r)) * di - (1.0 / (2.0 * r)) * oi;
                    *xi = ratio * *xi - decay * denoised_d;
                }
            }
            _ => {
                for (xi, di) in x.iter_mut().zip(&denoised) {
                    *xi = ratio * *xi - decay * di;
                }
            }
        }
        old_denoised = Some(denoised);
    }
    Ok(())
}

/// `K.sampling.sample_dpmpp_3m_sde` with `eta = 1`, `s_noise = 1`.
fn sample_dpmpp_3m_sde(
    model: &mut dyn VModel,
    x: &mut [f32],
    sigmas: &[f32],
    noise: &mut dyn NoiseSampler,
    on_step: &mut impl FnMut(usize, usize),
) -> anyhow::Result<()> {
    let n = sigmas.len() - 1;
    let (eta, s_noise) = (1.0f32, 1.0f32);
    let mut denoised_1: Option<Vec<f32>> = None;
    let mut denoised_2: Option<Vec<f32>> = None;
    let (mut h_1, mut h_2): (Option<f32>, Option<f32>) = (None, None);
    for i in 0..n {
        on_step(i, n);
        let denoised = denoise(model, x, sigmas[i])?;
        if sigmas[i + 1] == 0.0 {
            x.copy_from_slice(&denoised);
        } else {
            let (t, s) = (-(sigmas[i].ln()), -(sigmas[i + 1].ln()));
            let h = s - t;
            let h_eta = h * (eta + 1.0);
            let exp_h_eta = (-h_eta).exp();
            // x = exp(-h_eta) * x + (-h_eta).expm1().neg() * denoised
            let coeff = -((-h_eta).exp_m1());
            for (xi, di) in x.iter_mut().zip(&denoised) {
                *xi = exp_h_eta * *xi + coeff * di;
            }
            match (h_1, h_2, &denoised_1, &denoised_2) {
                (Some(h1), Some(h2), Some(d1), Some(d2)) => {
                    let r0 = h1 / h;
                    let r1 = h2 / h;
                    let phi_2 = h_eta.exp_m1() / h_eta + 1.0;
                    let phi_3 = phi_2 / h_eta - 0.5;
                    for (((xi, di), d1i), d2i) in x.iter_mut().zip(&denoised).zip(d1).zip(d2) {
                        let d1_0 = (di - d1i) / r0;
                        let d1_1 = (d1i - d2i) / r1;
                        let d1v = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1);
                        let d2v = (d1_0 - d1_1) / (r0 + r1);
                        *xi = *xi + phi_2 * d1v - phi_3 * d2v;
                    }
                }
                (Some(h1), _, Some(d1), _) => {
                    let r = h1 / h;
                    let phi_2 = h_eta.exp_m1() / h_eta + 1.0;
                    for ((xi, di), d1i) in x.iter_mut().zip(&denoised).zip(d1) {
                        let d = (di - d1i) / r;
                        *xi += phi_2 * d;
                    }
                }
                _ => {}
            }
            if eta > 0.0 {
                let sigma_up = sigmas[i + 1] * (-(-2.0 * h * eta).exp_m1()).sqrt();
                let draws = noise.draw(x.len(), sigmas[i], sigmas[i + 1]);
                for (xi, zi) in x.iter_mut().zip(&draws) {
                    *xi += zi * sigma_up * s_noise;
                }
            }
        }
        denoised_2 = denoised_1.take();
        denoised_1 = Some(denoised);
        h_2 = h_1;
        h_1 = Some(-(sigmas[i + 1].max(f32::MIN_POSITIVE).ln()) + sigmas[i].ln());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_endpoints_and_monotone() {
        let s = sigmas_polyexponential(100, 0.3, 500.0, 1.0);
        assert_eq!(s.len(), 101);
        assert!((s[0] - 500.0).abs() < 1e-3);
        assert!((s[99] - 0.3).abs() < 1e-6);
        assert_eq!(s[100], 0.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn v_scalings_identities() {
        let s = v_scalings(0.0);
        assert_eq!((s.c_skip, s.c_out, s.c_in), (1.0, 0.0, 1.0));
        let s = v_scalings(1.0);
        assert!((s.c_skip - 0.5).abs() < 1e-7);
        assert!((s.c_in - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-7);
        assert!((sigma_to_t(1.0) - 0.5).abs() < 1e-7);
    }

    /// A model whose v is exactly the noise component of x recovers the clean
    /// signal: with x = x0 + σ·ε, v* = ε·c_in... We use the simplest test that
    /// holds for every sampler: a model that predicts v = 0 leaves the
    /// scaled input decaying to the origin-free fixed point `denoised = x·c_skip`,
    /// and the samplers must run without NaNs and shrink the norm.
    struct ZeroV;
    impl VModel for ZeroV {
        fn predict_v(&mut self, x_in: &[f32], _t: f32) -> anyhow::Result<Vec<f32>> {
            Ok(vec![0.0; x_in.len()])
        }
    }

    #[test]
    fn samplers_run_and_contract() {
        let noise = vec![1.0f32, -2.0, 0.5, 3.0];
        for kind in [
            SamplerKind::Euler,
            SamplerKind::DpmPp2M,
            SamplerKind::DpmPp3MSde,
        ] {
            let cfg = SamplerConfig {
                kind,
                steps: 12,
                ..Default::default()
            };
            let mut rng = GaussianNoise(rand_chacha::ChaCha8Rng::seed_from_u64(0));
            let out = sample(&mut ZeroV, &noise, &cfg, &mut rng, |_, _| {}).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(norm(&out) < norm(&noise) * 500.0, "{kind:?}: {out:?}");
        }
    }

    #[test]
    fn cfg_combination() {
        let g = apply_cfg(&[2.0], &[1.0], 7.0, 0.0);
        assert_eq!(g, [8.0]);
        let same = apply_cfg(&[1.0, 2.0], &[1.0, 2.0], 7.0, 0.0);
        assert_eq!(same, [1.0, 2.0]);
    }

    use rand::SeedableRng;
}
