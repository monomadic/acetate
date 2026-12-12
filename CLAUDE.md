# acetate — working rules

Rust port of Foundation-1 / Stable Audio Open 1.0 inference on Apple silicon,
built on `metal-bridge` (MPSGraph). Read `README.md` first; the validation
section is the plan.

## Hard constraints

- Architecture numbers in `acetate-core/src/config.rs` are pinned from the real
  `model_config.json`. Change them only with the file in front of you.
- Parity before taste. A stage is done when its output matches the PyTorch-MPS
  reference dump byte for byte (`tools/dump_reference.py`), not when it sounds fine.
- No second implementation of anything `metal-bridge` has. Missing graph ops go
  into metal-bridge as builders (one MPSGraph call each, documented, GPU-tested),
  not into this repo.
- Host-side maths (`sampler.rs`, `conditioning.rs`) follows k-diffusion /
  stable-audio-tools operation order exactly. Don't "simplify" an expression.
- Everything compiles off macOS; GPU paths return `metal_bridge::Error::Unsupported`.
- Python only in `tools/`, only where the reference itself is PyTorch.

## Layout

- `acetate-core`: no GPU, fully testable anywhere.
- `acetate-model`: one whole-model graph per network, weights registered resident.
  `feeds.rs` names every graph input; never count feed positions by hand.
- `acetate`: thin.

## Checks

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```
