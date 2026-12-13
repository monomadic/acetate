//! The diffusion transformer (stable-audio-tools `DiffusionTransformer` with
//! a `ContinuousTransformer`, `global_cond_type = prepend`).
//!
//! Forward, for one denoising step:
//! ```text
//! x [1, 64, L]            latent, already scaled by c_in
//! ctx = to_cond_embed(ctx)  Linear, SiLU, Linear (768 → 768, no bias)
//! x = preprocess_conv(x) + x
//! x = project_in(x)                                   [1, L, 1536]
//! g = to_global_embed(global_cond) + to_timestep_embed(fourier(t))
//! x = concat([g, x])                                  [1, L+1, 1536]
//! for each block:
//!     x += self_attn(pre_norm(x))          fused to_qkv, rotary on dims 0..32
//!     x += cross_attn(cross_norm(x), ctx)  12 KV heads → 24 Q heads, no mask
//!     x += ff(ff_norm(x))                  SwiGLU
//! x = project_out(x[1:])                              [1, L, 64]
//! v = postprocess_conv(x) + x
//! ```
//! One whole-model graph per latent length, weights resident on the device.

use acetate_core::config::DitConfig;
use acetate_core::weights::{names, split_glu, split_kv, split_rows, Checkpoint, Tensor};
use anyhow::{Context, Result};

/// Optional bias: many of this model's linears are `bias=False`, and the
/// checkpoint is the source of truth.
fn maybe(ckpt: &Checkpoint, name: &str, shape: &[usize]) -> Result<Option<Tensor>> {
    if ckpt.contains(name) {
        Ok(Some(ckpt.expect(name, shape)?))
    } else {
        Ok(None)
    }
}

pub struct Block {
    pub pre_norm: Tensor,
    pub pre_norm_beta: Option<Tensor>,
    pub self_q: Tensor,
    pub self_k: Tensor,
    pub self_v: Tensor,
    pub self_out: Tensor,
    pub self_out_bias: Option<Tensor>,
    pub cross_norm: Tensor,
    pub cross_norm_beta: Option<Tensor>,
    pub cross_q: Tensor,
    pub cross_k: Tensor,
    pub cross_v: Tensor,
    pub cross_out: Tensor,
    pub cross_out_bias: Option<Tensor>,
    pub ff_norm: Tensor,
    pub ff_norm_beta: Option<Tensor>,
    pub ff_value: Tensor,
    pub ff_value_bias: Tensor,
    pub ff_gate: Tensor,
    pub ff_gate_bias: Tensor,
    pub ff_out: Tensor,
    pub ff_out_bias: Tensor,
}

pub struct Dit {
    pub config: DitConfig,
    /// `[io, io, 1, 1]` for the 2-D convolution path (kernel 1).
    pub preprocess_w: Tensor,
    pub preprocess_b: Option<Tensor>,
    pub postprocess_w: Tensor,
    pub postprocess_b: Option<Tensor>,
    /// `timestep_features.weight` `[128]` (stored `[128, 1]`).
    pub timestep_freqs: Vec<f32>,
    pub t_embed_w1: Tensor,
    pub t_embed_b1: Option<Tensor>,
    pub t_embed_w2: Tensor,
    pub t_embed_b2: Option<Tensor>,
    pub g_embed_w1: Tensor,
    pub g_embed_b1: Option<Tensor>,
    pub g_embed_w2: Tensor,
    pub g_embed_b2: Option<Tensor>,
    /// `to_cond_embed`: the cross-attention context MLP, applied once to the
    /// context before every block reads it.
    pub c_embed_w1: Tensor,
    pub c_embed_b1: Option<Tensor>,
    pub c_embed_w2: Tensor,
    pub c_embed_b2: Option<Tensor>,
    pub project_in: Tensor,
    pub project_in_bias: Option<Tensor>,
    pub project_out: Tensor,
    pub project_out_bias: Option<Tensor>,
    pub blocks: Vec<Block>,
    /// Rotary width per head (32 of 64) and its inverse frequencies.
    pub rot_dim: usize,
    pub inv_freq: Vec<f32>,
}

impl Drop for Dit {
    fn drop(&mut self) {
        crate::resident::release(&self.weights());
    }
}

impl Dit {
    pub fn load(ckpt: &Checkpoint, config: &DitConfig) -> Result<Self> {
        let p = names::DIT;
        let (io, dim, ctx) = (config.io_channels, config.embed_dim, config.cond_token_dim);
        let inner = config.ff_inner_dim();
        let kv_inner = config.cross_kv_heads() * config.head_dim();
        // With project_cond_tokens the context would widen to embed_dim and
        // the cross-attention KV shapes with it; the pinned configs don't.
        anyhow::ensure!(
            !config.project_cond_tokens,
            "project_cond_tokens = true is not supported"
        );

        let conv = |name: &str| -> Result<Tensor> {
            // Conv1d weight [out, in, 1] → [out, in, 1, 1] for the 2-D path.
            let mut t = ckpt.expect(name, &[io, io, 1])?;
            t.shape = vec![io, io, 1, 1];
            Ok(t)
        };
        let bias4 = |name: &str| -> Result<Option<Tensor>> {
            Ok(maybe(ckpt, name, &[io])?.map(|mut t| {
                t.shape = vec![1, io, 1, 1];
                t
            }))
        };

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let l = names::layer(i);
            // Self-attention is one fused projection, chunked q, k, v.
            let qkv = ckpt.expect(&format!("{l}.self_attn.to_qkv.weight"), &[3 * dim, dim])?;
            let [self_q, self_k, self_v]: [Tensor; 3] = split_rows(&qkv, 3)?
                .try_into()
                .map_err(|_| anyhow::anyhow!("{l}: to_qkv split"))?;
            let cross_kv = ckpt.expect(
                &format!("{l}.cross_attn.to_kv.weight"),
                &[2 * kv_inner, ctx],
            )?;
            let (cross_k, cross_v) = split_kv(&cross_kv)?;
            let proj = ckpt.expect(&format!("{l}.ff.ff.0.proj.weight"), &[2 * inner, dim])?;
            let (ff_value, ff_gate) = split_glu(&proj)?;
            let proj_b = ckpt.expect(&format!("{l}.ff.ff.0.proj.bias"), &[2 * inner])?;
            let (ff_value_bias, ff_gate_bias) = split_glu(&proj_b)?;
            // The output linear sits at index 2 (after a Dropout) or 1.
            let out_name = ckpt
                .first_present(&[
                    &format!("{l}.ff.ff.2.weight"),
                    &format!("{l}.ff.ff.1.weight"),
                ])
                .map(str::to_owned)
                .with_context(|| format!("{l}: feed-forward output weight"))?;
            let out_bias_name = out_name.replace(".weight", ".bias");
            blocks.push(Block {
                pre_norm: ckpt.expect(&format!("{l}.pre_norm.gamma"), &[dim])?,
                pre_norm_beta: maybe(ckpt, &format!("{l}.pre_norm.beta"), &[dim])?,
                self_q,
                self_k,
                self_v,
                self_out: ckpt.expect(&format!("{l}.self_attn.to_out.weight"), &[dim, dim])?,
                self_out_bias: maybe(ckpt, &format!("{l}.self_attn.to_out.bias"), &[dim])?,
                cross_norm: ckpt.expect(&format!("{l}.cross_attend_norm.gamma"), &[dim])?,
                cross_norm_beta: maybe(ckpt, &format!("{l}.cross_attend_norm.beta"), &[dim])?,
                cross_q: ckpt.expect(&format!("{l}.cross_attn.to_q.weight"), &[dim, dim])?,
                cross_k,
                cross_v,
                cross_out: ckpt.expect(&format!("{l}.cross_attn.to_out.weight"), &[dim, dim])?,
                cross_out_bias: maybe(ckpt, &format!("{l}.cross_attn.to_out.bias"), &[dim])?,
                ff_norm: ckpt.expect(&format!("{l}.ff_norm.gamma"), &[dim])?,
                ff_norm_beta: maybe(ckpt, &format!("{l}.ff_norm.beta"), &[dim])?,
                ff_value,
                ff_value_bias,
                ff_gate,
                ff_gate_bias,
                ff_out: ckpt.expect(&out_name, &[dim, inner])?,
                ff_out_bias: ckpt.expect(&out_bias_name, &[dim])?,
            });
        }

        let tf = ckpt.expect(
            &format!("{p}.timestep_features.weight"),
            &[config.timestep_features_dim / 2, 1],
        )?;
        let rot_dim = (config.head_dim() / 2).max(32);
        // The checkpoint stores the rotary buffer (F16 in Foundation-1), and
        // `load_state_dict` copies it over the computed one, so the
        // reference rotates with the stored values. Compute only if absent.
        let inv_freq_name = format!("{p}.transformer.rotary_pos_emb.inv_freq");
        let inv_freq: Vec<f32> = if ckpt.contains(&inv_freq_name) {
            ckpt.expect(&inv_freq_name, &[rot_dim / 2])?.data
        } else {
            (0..rot_dim / 2)
                .map(|i| 1.0 / 10_000f32.powf((2 * i) as f32 / rot_dim as f32))
                .collect()
        };

        let me = Self {
            config: config.clone(),
            preprocess_w: conv(&format!("{p}.preprocess_conv.weight"))?,
            preprocess_b: bias4(&format!("{p}.preprocess_conv.bias"))?,
            postprocess_w: conv(&format!("{p}.postprocess_conv.weight"))?,
            postprocess_b: bias4(&format!("{p}.postprocess_conv.bias"))?,
            timestep_freqs: tf.data,
            t_embed_w1: ckpt.expect(
                &format!("{p}.to_timestep_embed.0.weight"),
                &[dim, config.timestep_features_dim],
            )?,
            t_embed_b1: maybe(ckpt, &format!("{p}.to_timestep_embed.0.bias"), &[dim])?,
            t_embed_w2: ckpt.expect(&format!("{p}.to_timestep_embed.2.weight"), &[dim, dim])?,
            t_embed_b2: maybe(ckpt, &format!("{p}.to_timestep_embed.2.bias"), &[dim])?,
            g_embed_w1: ckpt.expect(
                &format!("{p}.to_global_embed.0.weight"),
                &[dim, config.global_cond_dim],
            )?,
            g_embed_b1: maybe(ckpt, &format!("{p}.to_global_embed.0.bias"), &[dim])?,
            g_embed_w2: ckpt.expect(&format!("{p}.to_global_embed.2.weight"), &[dim, dim])?,
            g_embed_b2: maybe(ckpt, &format!("{p}.to_global_embed.2.bias"), &[dim])?,
            c_embed_w1: ckpt.expect(&format!("{p}.to_cond_embed.0.weight"), &[ctx, ctx])?,
            c_embed_b1: maybe(ckpt, &format!("{p}.to_cond_embed.0.bias"), &[ctx])?,
            c_embed_w2: ckpt.expect(&format!("{p}.to_cond_embed.2.weight"), &[ctx, ctx])?,
            c_embed_b2: maybe(ckpt, &format!("{p}.to_cond_embed.2.bias"), &[ctx])?,
            project_in: ckpt.expect(&format!("{p}.transformer.project_in.weight"), &[dim, io])?,
            project_in_bias: maybe(ckpt, &format!("{p}.transformer.project_in.bias"), &[dim])?,
            project_out: ckpt.expect(&format!("{p}.transformer.project_out.weight"), &[io, dim])?,
            project_out_bias: maybe(ckpt, &format!("{p}.transformer.project_out.bias"), &[io])?,
            blocks,
            rot_dim,
            inv_freq,
        };
        me.register();
        Ok(me)
    }

    /// Every tensor the graph feeds.
    fn weights(&self) -> Vec<&Tensor> {
        let mut all: Vec<&Tensor> = vec![
            &self.preprocess_w,
            &self.postprocess_w,
            &self.t_embed_w1,
            &self.t_embed_w2,
            &self.g_embed_w1,
            &self.g_embed_w2,
            &self.c_embed_w1,
            &self.c_embed_w2,
            &self.project_in,
            &self.project_out,
        ];
        all.extend(
            [
                &self.preprocess_b,
                &self.postprocess_b,
                &self.t_embed_b1,
                &self.t_embed_b2,
                &self.g_embed_b1,
                &self.g_embed_b2,
                &self.c_embed_b1,
                &self.c_embed_b2,
                &self.project_in_bias,
                &self.project_out_bias,
            ]
            .into_iter()
            .flatten(),
        );
        for bl in &self.blocks {
            all.extend([
                &bl.pre_norm,
                &bl.self_q,
                &bl.self_k,
                &bl.self_v,
                &bl.self_out,
                &bl.cross_norm,
                &bl.cross_q,
                &bl.cross_k,
                &bl.cross_v,
                &bl.cross_out,
                &bl.ff_norm,
                &bl.ff_value,
                &bl.ff_value_bias,
                &bl.ff_gate,
                &bl.ff_gate_bias,
                &bl.ff_out,
                &bl.ff_out_bias,
            ]);
            all.extend(
                [
                    &bl.self_out_bias,
                    &bl.cross_out_bias,
                    &bl.pre_norm_beta,
                    &bl.cross_norm_beta,
                    &bl.ff_norm_beta,
                ]
                .into_iter()
                .flatten(),
            );
        }
        all
    }

    fn register(&self) {
        // SAFETY: the tensors live in `self` unchanged until `Drop` releases them.
        unsafe { crate::resident::hold(&self.weights()) }
    }

    /// Rotary tables for `positions` tokens: `cos`/`sin` of `pos · inv_freq`,
    /// each `[positions, rot_dim/2]`.
    pub fn rotary_tables(&self, positions: usize) -> (Vec<f32>, Vec<f32>) {
        let pairs = self.inv_freq.len();
        let mut cos = Vec::with_capacity(positions * pairs);
        let mut sin = Vec::with_capacity(positions * pairs);
        for p in 0..positions {
            for f in &self.inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        (cos, sin)
    }
}

/// Inputs of one denoising call, host side.
pub struct DitInputs<'a> {
    /// `[64, L]` latent scaled by `c_in`.
    pub x: &'a [f32],
    pub latent_len: usize,
    /// `[256]` Fourier timestep features (`acetate_core::conditioning::timestep_features`).
    pub t_features: &'a [f32],
    /// `[1536]`.
    pub global_cond: &'a [f32],
    /// `[ctx_tokens, 768]`.
    pub context: &'a [f32],
    pub ctx_tokens: usize,
}

impl Dit {
    /// Raw v prediction `[64, L]`.
    pub fn predict(&self, inputs: &DitInputs<'_>) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.config.io_channels * inputs.latent_len];
        self.run(inputs, &mut out).context("DiT graph")?;
        Ok(out)
    }

    #[cfg(target_os = "macos")]
    fn run(&self, inp: &DitInputs<'_>, out: &mut [f32]) -> Result<()> {
        use crate::feeds::FeedList;
        use crate::graph::{
            conv1d, layer_norm, linear_no_bias, merge_heads, repeat_kv_heads, rope_half,
            split_heads, staged_attention, swiglu_ff,
        };
        use metal_bridge::resident::{self, build as b};
        use metal_bridge::sys::objc2::Message;

        let c = &self.config;
        let (io, dim, heads, hd) = (c.io_channels, c.embed_dim, c.num_heads, c.head_dim());
        let (ctx_w, kv_heads) = (c.cond_token_dim, c.cross_kv_heads());
        let inner = c.ff_inner_dim();
        let l = inp.latent_len;
        let seq = l + 1; // prepended global token
        let (cos, sin) = self.rotary_tables(seq);
        let pairs = self.rot_dim / 2;
        let key = format!("acetate/dit/{l}/{}", inp.ctx_tokens);

        let mut f = FeedList::new();
        f.push("x", inp.x, &[1, io, 1, l]);
        f.push("t", inp.t_features, &[1, c.timestep_features_dim]);
        f.push("g", inp.global_cond, &[1, c.global_cond_dim]);
        f.push("ctx", inp.context, &[1, inp.ctx_tokens, ctx_w]);
        f.push("cos", &cos, &[seq, pairs]);
        f.push("sin", &sin, &[seq, pairs]);
        f.push_tensor("pre_w", &self.preprocess_w, &[io, io, 1, 1]);
        f.push_opt("pre_b", &self.preprocess_b, &[1, io, 1, 1]);
        f.push_tensor("post_w", &self.postprocess_w, &[io, io, 1, 1]);
        f.push_opt("post_b", &self.postprocess_b, &[1, io, 1, 1]);
        f.push_tensor("te_w1", &self.t_embed_w1, &[dim, c.timestep_features_dim]);
        f.push_opt("te_b1", &self.t_embed_b1, &[dim]);
        f.push_tensor("te_w2", &self.t_embed_w2, &[dim, dim]);
        f.push_opt("te_b2", &self.t_embed_b2, &[dim]);
        f.push_tensor("ge_w1", &self.g_embed_w1, &[dim, c.global_cond_dim]);
        f.push_opt("ge_b1", &self.g_embed_b1, &[dim]);
        f.push_tensor("ge_w2", &self.g_embed_w2, &[dim, dim]);
        f.push_opt("ge_b2", &self.g_embed_b2, &[dim]);
        f.push_tensor("ce_w1", &self.c_embed_w1, &[ctx_w, ctx_w]);
        f.push_opt("ce_b1", &self.c_embed_b1, &[ctx_w]);
        f.push_tensor("ce_w2", &self.c_embed_w2, &[ctx_w, ctx_w]);
        f.push_opt("ce_b2", &self.c_embed_b2, &[ctx_w]);
        f.push_tensor("pin_w", &self.project_in, &[dim, io]);
        f.push_opt("pin_b", &self.project_in_bias, &[dim]);
        f.push_tensor("pout_w", &self.project_out, &[io, dim]);
        f.push_opt("pout_b", &self.project_out_bias, &[io]);
        for (i, bl) in self.blocks.iter().enumerate() {
            let n = |s: &str| format!("b{i}.{s}");
            f.push_tensor(&n("pre_norm"), &bl.pre_norm, &[dim]);
            f.push_opt(&n("pre_norm_b"), &bl.pre_norm_beta, &[dim]);
            f.push_tensor(&n("sq"), &bl.self_q, &[dim, dim]);
            f.push_tensor(&n("sk"), &bl.self_k, &[dim, dim]);
            f.push_tensor(&n("sv"), &bl.self_v, &[dim, dim]);
            f.push_tensor(&n("so"), &bl.self_out, &[dim, dim]);
            f.push_opt(&n("so_b"), &bl.self_out_bias, &[dim]);
            f.push_tensor(&n("cross_norm"), &bl.cross_norm, &[dim]);
            f.push_opt(&n("cross_norm_b"), &bl.cross_norm_beta, &[dim]);
            f.push_tensor(&n("cq"), &bl.cross_q, &[dim, dim]);
            f.push_tensor(&n("ck"), &bl.cross_k, &[kv_heads * hd, ctx_w]);
            f.push_tensor(&n("cv"), &bl.cross_v, &[kv_heads * hd, ctx_w]);
            f.push_tensor(&n("co"), &bl.cross_out, &[dim, dim]);
            f.push_opt(&n("co_b"), &bl.cross_out_bias, &[dim]);
            f.push_tensor(&n("ff_norm"), &bl.ff_norm, &[dim]);
            f.push_opt(&n("ff_norm_b"), &bl.ff_norm_beta, &[dim]);
            f.push_tensor(&n("ffv"), &bl.ff_value, &[inner, dim]);
            f.push_tensor(&n("ffv_b"), &bl.ff_value_bias, &[inner]);
            f.push_tensor(&n("ffg"), &bl.ff_gate, &[inner, dim]);
            f.push_tensor(&n("ffg_b"), &bl.ff_gate_bias, &[inner]);
            f.push_tensor(&n("ffo"), &bl.ff_out, &[dim, inner]);
            f.push_tensor(&n("ffo_b"), &bl.ff_out_bias, &[dim]);
        }
        let shapes = f.shapes();
        let depth = self.blocks.len();
        let rot_dim = self.rot_dim;
        let eps = 1e-5f32;

        resident::run(
            &key,
            |g| {
                let inputs: Vec<_> = shapes.iter().map(|s| b::placeholder(g, s)).collect();
                // Retained handles, not borrows: a closure returning `&Tensor`
                // would tie the result's lifetime to the `&str` argument.
                let t = |name: &str| inputs[f.index(name)].retain();
                let opt_t = |name: &str| f.try_index(name).map(|i| inputs[i].retain());
                let lin = |g: &b::Graph, x: &b::Tensor, w: &str, bias: &str| -> crate::graph::T {
                    match opt_t(bias) {
                        Some(bias) => b::linear(g, x, &t(w), &bias),
                        None => linear_no_bias(g, x, &t(w)),
                    }
                };

                // Conditioning embeddings → the prepended token.
                let te = lin(g, &t("t"), "te_w1", "te_b1");
                let te = lin(g, &b::silu(g, &te), "te_w2", "te_b2");
                let ge = lin(g, &t("g"), "ge_w1", "ge_b1");
                let ge = lin(g, &b::silu(g, &ge), "ge_w2", "ge_b2");
                let prepend = b::reshape(g, &b::add(g, &ge, &te), &[1, 1, dim]);

                // Latent in: conv + residual, to tokens, project in, prepend.
                let x = t("x");
                let pre = conv1d(g, &x, &t("pre_w"), opt_t("pre_b").as_deref(), 1, 0, 1)?;
                let x = b::add(g, &pre, &x);
                let x = b::transpose(g, &b::reshape(g, &x, &[1, io, l]), 1, 2); // [1, L, io]
                let x = lin(g, &x, "pin_w", "pin_b");
                let mut x = b::concat(g, &[&*prepend, &*x], 1); // [1, seq, dim]

                // to_cond_embed on the context tokens.
                let ctx = lin(g, &t("ctx"), "ce_w1", "ce_b1");
                let ctx = lin(g, &b::silu(g, &ctx), "ce_w2", "ce_b2");
                let scale = 1.0 / (hd as f64).sqrt();
                for i in 0..depth {
                    let n = |s: &str| format!("b{i}.{s}");
                    // Self-attention with rotary on q and k.
                    let h = layer_norm(
                        g,
                        &x,
                        &t(&n("pre_norm")),
                        opt_t(&n("pre_norm_b")).as_deref(),
                        eps,
                    );
                    let q = split_heads(g, &linear_no_bias(g, &h, &t(&n("sq"))), heads, hd);
                    let k = split_heads(g, &linear_no_bias(g, &h, &t(&n("sk"))), heads, hd);
                    let v = split_heads(g, &linear_no_bias(g, &h, &t(&n("sv"))), heads, hd);
                    let q = rope_half(g, &q, &t("cos"), &t("sin"), rot_dim);
                    let k = rope_half(g, &k, &t("cos"), &t("sin"), rot_dim);
                    let a = staged_attention(g, &q, &k, &v, Some(scale), None);
                    let a = lin(g, &merge_heads(g, &a), &n("so"), &n("so_b"));
                    x = b::add(g, &x, &a);
                    // Cross-attention: grouped KV heads. No padding mask: upstream
                    // `TransformerBlock.forward` passes none to `cross_attn`.
                    let h = layer_norm(
                        g,
                        &x,
                        &t(&n("cross_norm")),
                        opt_t(&n("cross_norm_b")).as_deref(),
                        eps,
                    );
                    let q = split_heads(g, &linear_no_bias(g, &h, &t(&n("cq"))), heads, hd);
                    let k = split_heads(g, &linear_no_bias(g, &ctx, &t(&n("ck"))), kv_heads, hd);
                    let v = split_heads(g, &linear_no_bias(g, &ctx, &t(&n("cv"))), kv_heads, hd);
                    let k = repeat_kv_heads(g, &k, heads / kv_heads);
                    let v = repeat_kv_heads(g, &v, heads / kv_heads);
                    let a = staged_attention(g, &q, &k, &v, Some(scale), None);
                    let a = lin(g, &merge_heads(g, &a), &n("co"), &n("co_b"));
                    x = b::add(g, &x, &a);
                    // Feed-forward.
                    let h = layer_norm(
                        g,
                        &x,
                        &t(&n("ff_norm")),
                        opt_t(&n("ff_norm_b")).as_deref(),
                        eps,
                    );
                    let ff = swiglu_ff(
                        g,
                        &h,
                        &t(&n("ffv")),
                        &t(&n("ffv_b")),
                        &t(&n("ffg")),
                        &t(&n("ffg_b")),
                        &t(&n("ffo")),
                        &t(&n("ffo_b")),
                    );
                    x = b::add(g, &x, &ff);
                }
                // Drop the prepended token, project out, conv + residual.
                let x = b::slice(g, &x, 1, 1, l);
                let x = lin(g, &x, "pout_w", "pout_b"); // [1, L, io]
                let x = b::reshape(g, &b::transpose(g, &x, 1, 2), &[1, io, 1, l]);
                let post = conv1d(g, &x, &t("post_w"), opt_t("post_b").as_deref(), 1, 0, 1)?;
                let y = b::add(g, &post, &x);
                Ok((inputs, vec![y]))
            },
            |_| Ok(f.feeds()),
            out,
        )?;
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn run(&self, _inp: &DitInputs<'_>, _out: &mut [f32]) -> Result<()> {
        Err(metal_bridge::Error::Unsupported.into())
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn rotary_inv_freq() {
        let c = acetate_core::ModelConfig::foundation1().dit;
        let rot_dim = (c.head_dim() / 2).max(32);
        assert_eq!(rot_dim, 32);
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / 10_000f32.powf((2 * i) as f32 / 32.0))
            .collect();
        assert_eq!(inv_freq[0], 1.0);
        assert!((inv_freq[15] - 1.0 / 10_000f32.powf(30.0 / 32.0)).abs() < 1e-9);
    }
}
