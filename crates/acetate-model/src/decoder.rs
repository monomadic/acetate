//! Oobleck decoder (stable-audio-tools `OobleckDecoder`): latents `[64, L]`
//! → stereo audio `[2, L·2048]`.
//!
//! ```text
//! layers.0   WNConv1d(64 → 2048, k7, p3)
//! layers.1-5 DecoderBlock(2048→1024 s8, 1024→512 s8, 512→256 s4, 256→128 s4, 128→128 s2)
//!              = Snake, WNConvTranspose1d(k = 2s, s, p = ⌈s/2⌉), ResidualUnit ×3 (dilation 1, 3, 9)
//!              ResidualUnit = Snake, WNConv1d(k7, dilation d, p 3d), Snake, WNConv1d(k1); + input
//! layers.6   Snake(128)
//! layers.7   WNConv1d(128 → 2, k7, p3, no bias)
//! ```
//! Weight norm is folded on the host at load; Snake's `alpha`/`beta` are
//! stored per channel and, with `alpha_logscale`, exponentiated here.

use acetate_core::config::OobleckConfig;
use acetate_core::weights::{names, weight_normed, Checkpoint, Tensor};
use anyhow::{Context, Result};

/// A `SnakeBeta` layer prepared for the graph: `alpha [1, C, 1, 1]` and
/// `inv_beta = 1 / (beta + 1e-9) [1, C, 1, 1]`.
pub struct Snake {
    pub alpha: Tensor,
    pub inv_beta: Tensor,
}

impl Snake {
    fn load(ckpt: &Checkpoint, prefix: &str, channels: usize, logscale: bool) -> Result<Self> {
        let a = ckpt.expect(&format!("{prefix}.alpha"), &[channels])?;
        let b = ckpt.expect(&format!("{prefix}.beta"), &[channels])?;
        let shape = vec![1, channels, 1, 1];
        let (alpha, beta): (Vec<f32>, Vec<f32>) = if logscale {
            (
                a.data.iter().map(|v| v.exp()).collect(),
                b.data.iter().map(|v| v.exp()).collect(),
            )
        } else {
            (a.data, b.data)
        };
        Ok(Self {
            alpha: Tensor {
                shape: shape.clone(),
                data: alpha,
            },
            inv_beta: Tensor {
                shape,
                data: beta.iter().map(|b| 1.0 / (b + 1e-9)).collect(),
            },
        })
    }
}

/// A folded 1-D convolution: `w [out, in, 1, k]`, optional `b [1, out, 1, 1]`.
pub struct Conv {
    pub w: Tensor,
    pub b: Option<Tensor>,
    pub kernel: usize,
    pub dilation: usize,
    pub pad: usize,
}

impl Conv {
    fn load(
        ckpt: &Checkpoint,
        prefix: &str,
        (out, inp, k): (usize, usize, usize),
        dilation: usize,
        bias: bool,
    ) -> Result<Self> {
        let mut w = weight_normed(ckpt, prefix, &[out, inp, k])?;
        w.shape = vec![out, inp, 1, k];
        let b = if bias {
            let mut b = ckpt.expect(&format!("{prefix}.bias"), &[out])?;
            b.shape = vec![1, out, 1, 1];
            Some(b)
        } else {
            None
        };
        Ok(Self {
            w,
            b,
            kernel: k,
            dilation,
            pad: (k - 1) * dilation / 2,
        })
    }
}

/// A folded transposed convolution: `w [in, out, 1, k]`, `b [1, out, 1, 1]`.
pub struct ConvT {
    pub w: Tensor,
    pub b: Tensor,
    pub stride: usize,
    pub pad: usize,
    pub out_channels: usize,
}

pub struct ResidualUnit {
    pub snake1: Snake,
    pub conv1: Conv,
    pub snake2: Snake,
    pub conv2: Conv,
}

pub struct DecoderBlock {
    pub snake: Snake,
    pub up: ConvT,
    pub units: [ResidualUnit; 3],
}

pub struct Decoder {
    pub config: OobleckConfig,
    pub input: Conv,
    pub blocks: Vec<DecoderBlock>,
    pub final_snake: Snake,
    pub output: Conv,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        crate::resident::release(&self.weights());
    }
}

impl Decoder {
    /// `snake_logscale`: whether the checkpoint's Snake parameters are
    /// log-scale (`SnakeBeta(alpha_logscale=True)`, the stable-audio-tools
    /// default) and must be exponentiated.
    pub fn load(ckpt: &Checkpoint, config: &OobleckConfig, snake_logscale: bool) -> Result<Self> {
        let p = names::DECODER;
        let ch = config.channels;
        // c_mults = [1] + c_mults, so the widest level is c_mults[-1]·channels.
        let mut mults = vec![1usize];
        mults.extend(&config.c_mults);
        let widest = mults[mults.len() - 1] * ch;
        let input = Conv::load(
            ckpt,
            &format!("{p}.layers.0"),
            (widest, config.latent_dim, 7),
            1,
            true,
        )?;
        let mut blocks = Vec::new();
        for (bi, i) in (1..mults.len()).rev().enumerate() {
            let (cin, cout) = (mults[i] * ch, mults[i - 1] * ch);
            let stride = config.strides[i - 1];
            let bp = format!("{p}.layers.{}", bi + 1);
            let k = 2 * stride;
            let mut w = weight_normed(ckpt, &format!("{bp}.layers.1"), &[cin, cout, k])?;
            w.shape = vec![cin, cout, 1, k];
            let mut b = ckpt.expect(&format!("{bp}.layers.1.bias"), &[cout])?;
            b.shape = vec![1, cout, 1, 1];
            let unit = |ui: usize, dilation: usize| -> Result<ResidualUnit> {
                let up = format!("{bp}.layers.{}.layers", ui + 2);
                Ok(ResidualUnit {
                    snake1: Snake::load(ckpt, &format!("{up}.0"), cout, snake_logscale)?,
                    conv1: Conv::load(ckpt, &format!("{up}.1"), (cout, cout, 7), dilation, true)?,
                    snake2: Snake::load(ckpt, &format!("{up}.2"), cout, snake_logscale)?,
                    conv2: Conv::load(ckpt, &format!("{up}.3"), (cout, cout, 1), 1, true)?,
                })
            };
            blocks.push(DecoderBlock {
                snake: Snake::load(ckpt, &format!("{bp}.layers.0"), cin, snake_logscale)?,
                up: ConvT {
                    w,
                    b,
                    stride,
                    pad: stride.div_ceil(2),
                    out_channels: cout,
                },
                units: [unit(0, 1)?, unit(1, 3)?, unit(2, 9)?],
            });
        }
        let narrowest = mults[0] * ch;
        let final_snake = Snake::load(
            ckpt,
            &format!("{p}.layers.{}", mults.len()),
            narrowest,
            snake_logscale,
        )?;
        let output = Conv::load(
            ckpt,
            &format!("{p}.layers.{}", mults.len() + 1),
            (config.out_channels, narrowest, 7),
            1,
            false,
        )?;
        let me = Self {
            config: config.clone(),
            input,
            blocks,
            final_snake,
            output,
        };
        me.register();
        Ok(me)
    }

    /// Every tensor the graph feeds.
    fn weights(&self) -> Vec<&Tensor> {
        fn conv<'a>(all: &mut Vec<&'a Tensor>, c: &'a Conv) {
            all.push(&c.w);
            all.extend(c.b.iter());
        }
        fn snake<'a>(all: &mut Vec<&'a Tensor>, s: &'a Snake) {
            all.extend([&s.alpha, &s.inv_beta]);
        }
        let mut all = Vec::new();
        conv(&mut all, &self.input);
        for bl in &self.blocks {
            snake(&mut all, &bl.snake);
            all.extend([&bl.up.w, &bl.up.b]);
            for u in &bl.units {
                snake(&mut all, &u.snake1);
                conv(&mut all, &u.conv1);
                snake(&mut all, &u.snake2);
                conv(&mut all, &u.conv2);
            }
        }
        snake(&mut all, &self.final_snake);
        conv(&mut all, &self.output);
        all
    }

    fn register(&self) {
        // SAFETY: the tensors live in `self` unchanged until `Drop` releases them.
        unsafe { crate::resident::hold(&self.weights()) }
    }

    /// Decode `[latent_dim, frames]` to `[out_channels, frames · ratio]`
    /// as `out_channels` planar vectors.
    pub fn decode(&self, latents: &[f32], frames: usize) -> Result<Vec<Vec<f32>>> {
        let c = &self.config;
        anyhow::ensure!(latents.len() == c.latent_dim * frames, "latent size");
        let samples = frames * c.downsampling_ratio();
        let mut out = vec![0.0f32; c.out_channels * samples];
        self.run(latents, frames, &mut out)
            .context("Oobleck decoder graph")?;
        Ok((0..c.out_channels)
            .map(|ch| out[ch * samples..(ch + 1) * samples].to_vec())
            .collect())
    }

    #[cfg(target_os = "macos")]
    fn run(&self, latents: &[f32], frames: usize, out: &mut [f32]) -> Result<()> {
        use crate::feeds::FeedList;
        use crate::graph::{conv1d, conv_transpose1d, snake};
        use metal_bridge::resident::{self, build as b};
        use metal_bridge::sys::objc2::Message;

        let c = &self.config;
        let key = format!("acetate/decoder/{frames}");
        let mut f = FeedList::new();
        f.push("x", latents, &[1, c.latent_dim, 1, frames]);
        push_conv(&mut f, "in", &self.input);
        for (i, bl) in self.blocks.iter().enumerate() {
            push_snake(&mut f, &format!("b{i}.snake"), &bl.snake);
            f.push_tensor(&format!("b{i}.up.w"), &bl.up.w, &bl.up.w.shape);
            f.push_tensor(&format!("b{i}.up.b"), &bl.up.b, &bl.up.b.shape);
            for (u, unit) in bl.units.iter().enumerate() {
                let n = format!("b{i}.u{u}");
                push_snake(&mut f, &format!("{n}.s1"), &unit.snake1);
                push_conv(&mut f, &format!("{n}.c1"), &unit.conv1);
                push_snake(&mut f, &format!("{n}.s2"), &unit.snake2);
                push_conv(&mut f, &format!("{n}.c2"), &unit.conv2);
            }
        }
        push_snake(&mut f, "final", &self.final_snake);
        push_conv(&mut f, "out", &self.output);
        let shapes = f.shapes();

        resident::run(
            &key,
            |g| {
                let inputs: Vec<_> = shapes.iter().map(|s| b::placeholder(g, s)).collect();
                // Retained handles, not borrows: a closure returning `&Tensor`
                // would tie the result's lifetime to the `&str` argument.
                let t = |name: &str| inputs[f.index(name)].retain();
                let opt_t = |name: &str| f.try_index(name).map(|i| inputs[i].retain());
                let conv = |g: &b::Graph, x: &b::Tensor, name: &str, cv: &Conv| {
                    conv1d(
                        g,
                        x,
                        &t(&format!("{name}.w")),
                        opt_t(&format!("{name}.b")).as_deref(),
                        1,
                        cv.pad,
                        cv.dilation,
                    )
                };
                let snk = |g: &b::Graph, x: &b::Tensor, name: &str| {
                    snake(
                        g,
                        x,
                        &t(&format!("{name}.alpha")),
                        &t(&format!("{name}.inv_beta")),
                    )
                };

                let mut x = conv(g, &t("x"), "in", &self.input)?;
                let mut len = frames;
                for (i, bl) in self.blocks.iter().enumerate() {
                    x = snk(g, &x, &format!("b{i}.snake"));
                    len *= bl.up.stride;
                    x = conv_transpose1d(
                        g,
                        &x,
                        &t(&format!("b{i}.up.w")),
                        Some(&*t(&format!("b{i}.up.b"))),
                        bl.up.stride,
                        bl.up.pad,
                        bl.up.out_channels,
                        len,
                    )?;
                    for (u, unit) in bl.units.iter().enumerate() {
                        let n = format!("b{i}.u{u}");
                        let h = snk(g, &x, &format!("{n}.s1"));
                        let h = conv(g, &h, &format!("{n}.c1"), &unit.conv1)?;
                        let h = snk(g, &h, &format!("{n}.s2"));
                        let h = conv(g, &h, &format!("{n}.c2"), &unit.conv2)?;
                        x = b::add(g, &h, &x);
                    }
                }
                let x = snk(g, &x, "final");
                let mut y = conv(g, &x, "out", &self.output)?;
                if c.final_tanh {
                    y = b::tanh(g, &y);
                }
                Ok((inputs, vec![y]))
            },
            |_| Ok(f.feeds()),
            out,
        )?;
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn run(&self, _l: &[f32], _f: usize, _o: &mut [f32]) -> Result<()> {
        Err(metal_bridge::Error::Unsupported.into())
    }
}

#[cfg(target_os = "macos")]
fn push_conv<'a>(f: &mut crate::feeds::FeedList<'a>, name: &str, cv: &'a Conv) {
    f.push_tensor(&format!("{name}.w"), &cv.w, &cv.w.shape);
    f.push_opt(&format!("{name}.b"), &cv.b, &[1, cv.w.shape[0], 1, 1]);
}

#[cfg(target_os = "macos")]
fn push_snake<'a>(f: &mut crate::feeds::FeedList<'a>, name: &str, s: &'a Snake) {
    f.push_tensor(&format!("{name}.alpha"), &s.alpha, &s.alpha.shape);
    f.push_tensor(&format!("{name}.inv_beta"), &s.inv_beta, &s.inv_beta.shape);
}

#[cfg(test)]
mod tests {
    #[test]
    fn level_geometry() {
        let c = acetate_core::ModelConfig::foundation1().decoder;
        let mut mults = vec![1usize];
        mults.extend(&c.c_mults);
        let levels: Vec<(usize, usize, usize)> = (1..mults.len())
            .rev()
            .map(|i| {
                (
                    mults[i] * c.channels,
                    mults[i - 1] * c.channels,
                    c.strides[i - 1],
                )
            })
            .collect();
        assert_eq!(
            levels,
            [
                (2048, 1024, 8),
                (1024, 512, 8),
                (512, 256, 4),
                (256, 128, 4),
                (128, 128, 2)
            ]
        );
        // Transposed conv length: (L-1)·s − 2·⌈s/2⌉ + 2s = L·s for even s.
        for (_, _, s) in levels {
            let l = 7;
            assert_eq!((l - 1) * s - 2 * s.div_ceil(2) + 2 * s, l * s);
        }
    }

    #[test]
    fn conv_padding_for_dilation() {
        // k7: pad 3d keeps length.
        for d in [1, 3, 9] {
            assert_eq!((7 - 1) * d / 2, 3 * d);
        }
    }
}
