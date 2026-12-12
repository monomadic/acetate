//! `google/t5-base` encoder (v1.0: ReLU feed-forward, no gating), as
//! stable-audio-tools' `T5Conditioner` runs it: `last_hidden_state`
//! multiplied by the attention mask, so padding rows are zero.
//!
//! One whole-model graph per token count (always `max_length`, so one graph).
//! Weights are host F32 registered with `metal_bridge::resident` and uploaded
//! once. The token embedding lookup and the relative-position bias are
//! gathers, done on the host.

use acetate_core::config::T5Config;
use acetate_core::weights::{Checkpoint, Tensor};
use anyhow::{Context, Result};

pub struct T5Encoder {
    pub config: T5Config,
    /// `shared.weight` — `[vocab, d_model]`.
    pub embedding: Tensor,
    /// `relative_attention_bias.weight` — `[buckets, heads]`.
    pub relative_bias: Tensor,
    pub layers: Vec<T5Layer>,
    pub final_norm: Tensor,
}

pub struct T5Layer {
    pub attn_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub ff_norm: Tensor,
    pub wi: Tensor,
    pub wo: Tensor,
}

impl Drop for T5Encoder {
    fn drop(&mut self) {
        crate::resident::release(&self.weights());
    }
}

impl T5Encoder {
    pub fn load(ckpt: &Checkpoint, config: &T5Config) -> Result<Self> {
        let d = config.d_model;
        let heads = config.num_heads;
        let inner = config.num_heads * config.d_kv;
        let embedding = ckpt.expect("shared.weight", &[config.vocab_size, d])?;
        let relative_bias = ckpt.expect(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            &[config.relative_attention_num_buckets, heads],
        )?;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("encoder.block.{i}.layer");
            layers.push(T5Layer {
                attn_norm: ckpt.expect(&format!("{p}.0.layer_norm.weight"), &[d])?,
                q: ckpt.expect(&format!("{p}.0.SelfAttention.q.weight"), &[inner, d])?,
                k: ckpt.expect(&format!("{p}.0.SelfAttention.k.weight"), &[inner, d])?,
                v: ckpt.expect(&format!("{p}.0.SelfAttention.v.weight"), &[inner, d])?,
                o: ckpt.expect(&format!("{p}.0.SelfAttention.o.weight"), &[d, inner])?,
                ff_norm: ckpt.expect(&format!("{p}.1.layer_norm.weight"), &[d])?,
                wi: ckpt.expect(
                    &format!("{p}.1.DenseReluDense.wi.weight"),
                    &[config.d_ff, d],
                )?,
                wo: ckpt.expect(
                    &format!("{p}.1.DenseReluDense.wo.weight"),
                    &[d, config.d_ff],
                )?,
            });
        }
        let final_norm = ckpt.expect("encoder.final_layer_norm.weight", &[d])?;
        let me = Self {
            config: config.clone(),
            embedding,
            relative_bias,
            layers,
            final_norm,
        };
        me.register();
        Ok(me)
    }

    /// Every tensor the graph feeds (not the embedding table, which is
    /// gathered on the host).
    fn weights(&self) -> Vec<&Tensor> {
        let mut all = vec![&self.relative_bias, &self.final_norm];
        for l in &self.layers {
            all.extend([
                &l.attn_norm,
                &l.q,
                &l.k,
                &l.v,
                &l.o,
                &l.ff_norm,
                &l.wi,
                &l.wo,
            ]);
        }
        all
    }

    fn register(&self) {
        // SAFETY: the tensors live in `self` unchanged until `Drop` releases them.
        unsafe { crate::resident::hold(&self.weights()) }
    }

    /// Host gather: `[tokens, d_model]` rows of the embedding table.
    pub fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.config.d_model;
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let id = id as usize;
            out.extend_from_slice(&self.embedding.data[id * d..(id + 1) * d]);
        }
        out
    }

    /// HF `T5Attention._relative_position_bucket` (bidirectional).
    pub fn relative_position_bucket(&self, relative_position: i64) -> usize {
        let num_buckets = self.config.relative_attention_num_buckets as i64 / 2;
        let max_distance = self.config.relative_attention_max_distance as i64;
        let mut bucket = if relative_position > 0 {
            num_buckets
        } else {
            0
        };
        let n = relative_position.abs();
        let max_exact = num_buckets / 2;
        if n < max_exact {
            bucket += n;
        } else {
            let large = max_exact as f64
                + ((n as f64 / max_exact as f64).ln()
                    / (max_distance as f64 / max_exact as f64).ln()
                    * (num_buckets - max_exact) as f64)
                    .floor();
            bucket += (large as i64).min(num_buckets - 1);
        }
        bucket as usize
    }

    /// `[heads, tokens, tokens]` position bias plus the additive padding mask
    /// (`(1 − mask) · finfo(f32).min` on key positions), ready to add to
    /// scores. Query position `i`, key position `j`, relative `j − i`.
    pub fn score_bias(&self, tokens: usize, mask: &[u32]) -> Vec<f32> {
        let heads = self.config.num_heads;
        let mut out = vec![0.0f32; heads * tokens * tokens];
        for i in 0..tokens {
            for j in 0..tokens {
                let bucket = self.relative_position_bucket(j as i64 - i as i64);
                let masked = if mask[j] == 0 { f32::MIN } else { 0.0 };
                for h in 0..heads {
                    out[(h * tokens + i) * tokens + j] =
                        self.relative_bias.data[bucket * heads + h] + masked;
                }
            }
        }
        out
    }

    /// Encode padded ids: `[tokens, d_model]`, padding rows zeroed.
    pub fn encode(&self, ids: &[u32], mask: &[u32]) -> Result<Vec<f32>> {
        let tokens = ids.len();
        anyhow::ensure!(mask.len() == tokens, "mask length");
        let embedded = self.embed(ids);
        let bias = self.score_bias(tokens, mask);
        let mut out = vec![0.0f32; tokens * self.config.d_model];
        self.run(tokens, &embedded, &bias, &mut out)
            .context("T5 encoder graph")?;
        let d = self.config.d_model;
        for (t, m) in mask.iter().enumerate() {
            if *m == 0 {
                out[t * d..(t + 1) * d].fill(0.0);
            }
        }
        Ok(out)
    }

    #[cfg(target_os = "macos")]
    fn run(&self, tokens: usize, embedded: &[f32], bias: &[f32], out: &mut [f32]) -> Result<()> {
        use crate::feeds::FeedList;
        use crate::graph::{
            linear_no_bias, merge_heads, split_heads, staged_attention, t5_rms_norm,
        };
        use metal_bridge::resident::{self, build as b};
        use metal_bridge::sys::objc2::Message;

        let c = &self.config;
        let (d, heads, dk, dff) = (c.d_model, c.num_heads, c.d_kv, c.d_ff);
        let inner = heads * dk;
        let key = format!("acetate/t5/{tokens}");
        let mut f = FeedList::new();
        f.push("x", embedded, &[1, tokens, d]);
        f.push("bias", bias, &[1, heads, tokens, tokens]);
        for (i, l) in self.layers.iter().enumerate() {
            let n = |s: &str| format!("l{i}.{s}");
            f.push_tensor(&n("attn_norm"), &l.attn_norm, &[d]);
            f.push_tensor(&n("q"), &l.q, &[inner, d]);
            f.push_tensor(&n("k"), &l.k, &[inner, d]);
            f.push_tensor(&n("v"), &l.v, &[inner, d]);
            f.push_tensor(&n("o"), &l.o, &[d, inner]);
            f.push_tensor(&n("ff_norm"), &l.ff_norm, &[d]);
            f.push_tensor(&n("wi"), &l.wi, &[dff, d]);
            f.push_tensor(&n("wo"), &l.wo, &[d, dff]);
        }
        f.push_tensor("final_norm", &self.final_norm, &[d]);
        let shapes = f.shapes();
        let layers = self.layers.len();
        let eps = c.layer_norm_epsilon;
        resident::run(
            &key,
            |g| {
                let inputs: Vec<_> = shapes.iter().map(|s| b::placeholder(g, s)).collect();
                // Retained handles, not borrows: a closure returning `&Tensor`
                // would tie the result's lifetime to the `&str` argument.
                let t = |name: &str| inputs[f.index(name)].retain();
                let mut x = t("x");
                let bias = t("bias");
                for i in 0..layers {
                    let n = |s: &str| format!("l{i}.{s}");
                    let h = t5_rms_norm(g, &x, &t(&n("attn_norm")), eps);
                    let q = split_heads(g, &linear_no_bias(g, &h, &t(&n("q"))), heads, dk);
                    let k = split_heads(g, &linear_no_bias(g, &h, &t(&n("k"))), heads, dk);
                    let v = split_heads(g, &linear_no_bias(g, &h, &t(&n("v"))), heads, dk);
                    // T5: no 1/sqrt(d) scaling; the bias carries position and mask.
                    let a = staged_attention(g, &q, &k, &v, None, Some(&*bias));
                    let a = linear_no_bias(g, &merge_heads(g, &a), &t(&n("o")));
                    x = b::add(g, &x, &a);
                    let h = t5_rms_norm(g, &x, &t(&n("ff_norm")), eps);
                    let ff = b::relu(g, &linear_no_bias(g, &h, &t(&n("wi"))));
                    let ff = linear_no_bias(g, &ff, &t(&n("wo")));
                    x = b::add(g, &x, &ff);
                }
                let y = t5_rms_norm(g, &x, &t("final_norm"), eps);
                Ok((inputs, vec![y]))
            },
            |_| Ok(f.feeds()),
            out,
        )?;
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn run(&self, _tokens: usize, _e: &[f32], _b: &[f32], _o: &mut [f32]) -> Result<()> {
        Err(metal_bridge::Error::Unsupported.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder() -> T5Encoder {
        let c = acetate_core::ModelConfig::foundation1().t5;
        let z = |shape: &[usize]| Tensor {
            shape: shape.to_vec(),
            data: vec![0.0; shape.iter().product()],
        };
        let mut rb = z(&[32, 12]);
        for (i, v) in rb.data.iter_mut().enumerate() {
            *v = i as f32;
        }
        T5Encoder {
            config: c.clone(),
            embedding: Tensor {
                shape: vec![4, c.d_model],
                data: (0..4 * c.d_model).map(|i| (i / c.d_model) as f32).collect(),
            },
            relative_bias: rb,
            layers: vec![],
            final_norm: z(&[c.d_model]),
        }
    }

    #[test]
    fn buckets_match_hf_reference_points() {
        let e = encoder();
        // Bidirectional, 32 buckets: 16 for each direction, 8 exact.
        assert_eq!(e.relative_position_bucket(0), 0);
        assert_eq!(e.relative_position_bucket(1), 17);
        assert_eq!(e.relative_position_bucket(-1), 1);
        assert_eq!(e.relative_position_bucket(7), 23);
        assert_eq!(e.relative_position_bucket(8), 24);
        assert_eq!(e.relative_position_bucket(-8), 8);
        assert_eq!(e.relative_position_bucket(127), 31);
        assert_eq!(e.relative_position_bucket(1000), 31);
        assert_eq!(e.relative_position_bucket(-1000), 15);
    }

    #[test]
    fn embed_and_bias_layout() {
        let e = encoder();
        let rows = e.embed(&[2, 0, 3]);
        assert_eq!(rows.len(), 3 * 768);
        assert_eq!(rows[0], 2.0);
        assert_eq!(rows[768], 0.0);
        assert_eq!(rows[2 * 768], 3.0);
        let bias = e.score_bias(3, &[1, 1, 0]);
        assert_eq!(bias.len(), 12 * 9);
        // head 0, query 0, key 1: bucket(1) = 17 → relative_bias[17*12 + 0]
        assert_eq!(bias[1], 17.0 * 12.0);
        // key 2 is masked for every query and head.
        assert!(bias[2] < -1e30 && bias[5] < -1e30 && bias[12 * 9 - 1] < -1e30);
    }
}
