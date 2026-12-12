//! Graph-building helpers shared by the three networks, on top of
//! `metal_bridge::resident::build`. Every helper says which PyTorch op it
//! stands in for and which MPSGraph calls it makes, so parity work can
//! reason about it the way metal-bridge's own ops are reasoned about.
//!
//! Layout conventions: sequences are `[batch, tokens, width]`; heads are
//! split to `[batch, heads, tokens, head_dim]`; 1-D audio is carried as
//! `[batch, channels, 1, length]` so MPSGraph's 2-D convolutions apply.

#![cfg(target_os = "macos")]

use metal_bridge::resident::build::{self as b, Graph, Tensor};
use metal_bridge::sys::objc2::rc::Retained;
use metal_bridge::sys::objc2::Message;
use metal_bridge::Result;

pub type T = Retained<Tensor>;

/// `F.layer_norm(x, (width,), weight=gamma, bias=None, eps)` over the last
/// axis: `mean`, `variance`, `normalization` (the op PyTorch-MPS emits).
pub fn layer_norm(g: &Graph, x: &Tensor, gamma: &Tensor, eps: f32) -> T {
    let rank = b::shape(x).len();
    let axes = [rank - 1];
    let m = b::mean(g, x, &axes);
    let v = b::variance(g, x, &axes);
    b::normalization(g, x, &m, &v, Some(gamma), None, eps)
}

/// T5's `T5LayerNorm`: `x * rsqrt(mean(x²) + eps) * weight` (no centring).
/// `square`, `mean`, `add ε`, `rsqrt`, `multiply`, `multiply`.
pub fn t5_rms_norm(g: &Graph, x: &Tensor, weight: &Tensor, eps: f32) -> T {
    let rank = b::shape(x).len();
    let ms = b::mean(g, &b::square(g, x), &[rank - 1]);
    let inv = b::rsqrt(g, &b::add(g, &ms, &b::scalar(g, eps as f64)));
    b::multiply(g, &b::multiply(g, x, &inv), weight)
}

/// `nn.Linear` without bias: `x @ wᵀ` with `w [out, in]`.
pub fn linear_no_bias(g: &Graph, x: &Tensor, w: &Tensor) -> T {
    b::matmul(g, x, &b::transpose(g, w, 0, 1))
}

/// `[batch, tokens, heads·dim]` → `[batch, heads, tokens, dim]`.
pub fn split_heads(g: &Graph, x: &Tensor, heads: usize, dim: usize) -> T {
    let s = b::shape(x);
    let r = b::reshape(g, x, &[s[0], s[1], heads, dim]);
    b::transpose(g, &r, 1, 2)
}

/// `[batch, heads, tokens, dim]` → `[batch, tokens, heads·dim]`.
pub fn merge_heads(g: &Graph, x: &Tensor) -> T {
    let s = b::shape(x);
    let t = b::transpose(g, x, 1, 2);
    b::reshape(g, &t, &[s[0], s[2], s[1] * s[3]])
}

/// Repeat each KV head to serve `factor` query heads (grouped-query
/// attention): `[b, kv, t, d]` → `[b, kv·factor, t, d]` by stacking copies
/// on a new axis and reshaping, which is `repeat_interleave` on the head axis.
pub fn repeat_kv_heads(g: &Graph, kv: &Tensor, factor: usize) -> T {
    if factor == 1 {
        return kv.retain();
    }
    let s = b::shape(kv);
    let copies: Vec<T> = (0..factor).map(|_| kv.retain()).collect();
    let refs: Vec<&Tensor> = copies.iter().map(|t| &**t).collect();
    let stacked = b::stack(g, &refs, 2); // [b, kv, factor, t, d]
    b::reshape(g, &stacked, &[s[0], s[1] * factor, s[2], s[3]])
}

/// Staged attention with an additive score bias (mask and/or position
/// bias already combined by the caller, broadcastable to
/// `[batch, heads, queries, keys]`): `matmul(q, kᵀ)`, optional `multiply`
/// by `scale`, `add bias`, `softmax` over keys, `matmul(·, v)`.
///
/// This is `F.scaled_dot_product_attention(..., attn_mask=bias)`'s math
/// path. For the fused kernel with no mask use `build::attention`.
pub fn staged_attention(
    g: &Graph,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: Option<f64>,
    bias: Option<&Tensor>,
) -> T {
    let kt = b::transpose(g, k, 2, 3);
    let mut scores = b::matmul(g, q, &kt);
    if let Some(s) = scale {
        scores = b::multiply(g, &scores, &b::scalar(g, s));
    }
    if let Some(bias) = bias {
        scores = b::add(g, &scores, bias);
    }
    let p = b::softmax(g, &scores, 3);
    b::matmul(g, &p, v)
}

/// Rotary embedding on the first `rot_dim` entries of each head, interleaved
/// pairs `(x₀,x₁),(x₂,x₃),…` as lucidrains' `rotate_half` with `(d r), r=2`:
/// `even' = even·cos − odd·sin`, `odd' = odd·cos + even·sin`; the remaining
/// `dim − rot_dim` entries pass through. `cos`/`sin` are `[tokens, rot_dim/2]`
/// feeds (`t · inv_freq`, computed on the host).
///
/// `slice` ×3, `reshape` to pairs, `slice` ×2, `multiply` ×4,
/// `subtract`/`add`, `stack`, `reshape`, `concat`.
pub fn rope_interleaved(
    g: &Graph,
    x: &Tensor, // [b, heads, tokens, dim]
    cos: &Tensor,
    sin: &Tensor,
    rot_dim: usize,
) -> T {
    let s = b::shape(x);
    let (bsz, heads, tokens, dim) = (s[0], s[1], s[2], s[3]);
    let pairs = rot_dim / 2;
    let head = b::slice(g, x, 3, 0, rot_dim);
    let head = b::reshape(g, &head, &[bsz, heads, tokens, pairs, 2]);
    let even = b::reshape(
        g,
        &b::slice(g, &head, 4, 0, 1),
        &[bsz, heads, tokens, pairs],
    );
    let odd = b::reshape(
        g,
        &b::slice(g, &head, 4, 1, 1),
        &[bsz, heads, tokens, pairs],
    );
    let cos = b::reshape(g, cos, &[1, 1, tokens, pairs]);
    let sin = b::reshape(g, sin, &[1, 1, tokens, pairs]);
    let even_out = b::subtract(g, &b::multiply(g, &even, &cos), &b::multiply(g, &odd, &sin));
    let odd_out = b::add(g, &b::multiply(g, &odd, &cos), &b::multiply(g, &even, &sin));
    let rotated = b::stack(g, &[&*even_out, &*odd_out], 4); // [b, h, t, pairs, 2]
    let rotated = b::reshape(g, &rotated, &[bsz, heads, tokens, rot_dim]);
    if rot_dim == dim {
        rotated
    } else {
        let tail = b::slice(g, x, 3, rot_dim, dim - rot_dim);
        b::concat(g, &[&*rotated, &*tail], 3)
    }
}

/// SwiGLU feed-forward as stable-audio-tools' `FeedForward(glu=True)`:
/// `GLU`: `proj(x)` split into value and gate, `value · silu(gate)`; then
/// the output linear. The GLU projection arrives pre-split (`w_value`,
/// `w_gate` `[inner, dim]`, biases `[inner]`), the output as `[dim, inner]`.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_ff(
    g: &Graph,
    x: &Tensor,
    w_value: &Tensor,
    b_value: &Tensor,
    w_gate: &Tensor,
    b_gate: &Tensor,
    w_out: &Tensor,
    b_out: &Tensor,
) -> T {
    let value = b::linear(g, x, w_value, b_value);
    let gate = b::linear(g, x, w_gate, b_gate);
    let h = b::multiply(g, &value, &b::silu(g, &gate));
    b::linear(g, &h, w_out, b_out)
}

/// 1-D convolution on `[batch, channels, 1, length]`: `w [out, in, 1, k]`,
/// optional bias `[1, out, 1, 1]`, dilation `d`, symmetric padding `pad`.
pub fn conv1d(
    g: &Graph,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Result<T> {
    let y = b::convolution_dilated(g, x, w, &[stride], &[pad], &[dilation])?;
    Ok(match bias {
        Some(bias) => b::add(g, &y, bias),
        None => y,
    })
}

/// `ConvTranspose1d` on `[batch, in, 1, length]`: `w [in, out, 1, k]`,
/// bias `[1, out, 1, 1]`, result length `out_len`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    g: &Graph,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    pad: usize,
    out_channels: usize,
    out_len: usize,
) -> Result<T> {
    let s = b::shape(x);
    let y = b::convolution_transpose(
        g,
        x,
        w,
        [1, stride],
        [0, pad],
        &[s[0], out_channels, 1, out_len],
    )?;
    Ok(match bias {
        Some(bias) => b::add(g, &y, bias),
        None => y,
    })
}

/// `SnakeBeta`: `x + inv_beta · sin(x · alpha)²`, with `alpha [1, C, 1, 1]`
/// and `inv_beta = 1 / (beta + 1e-9)` precomputed on the host.
/// `multiply`, `sin`, `square`, `multiply`, `add`.
pub fn snake(g: &Graph, x: &Tensor, alpha: &Tensor, inv_beta: &Tensor) -> T {
    let s = b::square(g, &b::sin(g, &b::multiply(g, x, alpha)));
    b::add(g, x, &b::multiply(g, &s, inv_beta))
}
