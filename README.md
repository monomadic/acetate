# acetate

**Cut bar-locked loops with local music models, in one Rust binary on Apple silicon.**

An acetate is a one-off record cut for one DJ, to order. That is what this makes:
a loop of exactly the bars you asked for, from a text prompt, on your own machine.
The first model on the lathe is Foundation-1 (Stable Audio Open 1.0 architecture);
the substrate is built to take others.

`acetate cut "Drums, Kick, Punchy, Clean, 128 BPM, 4 bars" --bpm 128 --bars 4` → a 24-bit
WAV, exactly 4 bars long, ready for a sampler bank. No Python, no PyTorch, no
model server: the three networks run as MPSGraph graphs through
[metal-bridge](https://github.com/monomadic/metal-bridge), with the sampler on the host.

Status: **scaffold, unvalidated.** Everything compiles and the host-side pieces are
tested, but the GPU graphs have not yet been run against the PyTorch reference.
See [Validation](#validation) for the plan; nothing in this README claims parity yet.

## What's in the box

| Crate | Does |
|---|---|
| `acetate-core` | The pinned architecture, safetensors loading with shape checks and weight-norm folding, T5 tokenisation, number/timestep embedders, k-diffusion v-objective samplers (Euler, DPM++ 2M, DPM++ 3M SDE), WAV out and bar trimming. Pure Rust, tested on any OS. |
| `acetate-model` | T5-base encoder, the 24-block DiT (rotary self-attention, grouped-KV masked cross-attention, SwiGLU, prepended global token), and the Oobleck decoder (Snake, weight-normed transposed and dilated convolutions), each as one whole-model `metal-bridge` graph with device-resident weights. Plus the pipeline that wires them with classifier-free guidance. |
| `acetate` | `acetate cut` (alias `gen`), `acetate inspect`, `acetate models`, `acetate t5`. |
| `tools/dump_reference.py` | Dumps every intermediate from the PyTorch model so each Rust stage can be diffed byte for byte. |

The architecture is Stable Audio Open 1.0's; Foundation-1 is a full fine-tune of it
(same tensors, 20 s window instead of 47.5 s), trained for tempo-synced, bar-counted
samples. `--arch stable-audio-open` switches the window.

## Getting the models

```sh
acetate models       # prints the expected layout and the download commands
```

```
~/.local/share/models/foundation/
  model.safetensors            RoyalCities/Foundation-1 Foundation_1.safetensors (DiT + decoder + number conditioners)
  model_config.json            RoyalCities/Foundation-1 (for the reference dump)
  t5/model.safetensors         google-t5/t5-base
  t5/tokenizer.json            google-t5/t5-base
```

Both repos are public on Hugging Face (no sign-in). Foundation-1 publishes its checkpoint
as `Foundation_1.safetensors`, so save it under the name above:

```sh
d=~/.local/share/models/foundation; hf=https://huggingface.co
mkdir -p $d/t5
curl -fL -o $d/model.safetensors   $hf/RoyalCities/Foundation-1/resolve/main/Foundation_1.safetensors
curl -fL -o $d/model_config.json   $hf/RoyalCities/Foundation-1/resolve/main/model_config.json
curl -fL -o $d/t5/model.safetensors $hf/google-t5/t5-base/resolve/main/model.safetensors
curl -fL -o $d/t5/tokenizer.json    $hf/google-t5/t5-base/resolve/main/tokenizer.json
acetate models   # all ✓
```

The repo also has `Foundation-1.2-Samples.safetensors` and `Foundation-1.2-Keybeds.safetensors`;
acetate targets `Foundation_1.safetensors`; the 1.2 variants are untested.

acetate looks for the model directory in this order: `--models DIR`, `ACETATE_MODELS`,
`~/.local/share/models/foundation`, then `./models/foundation-1` (relative to the working
directory). `acetate models` prints which one it picked.
Foundation-1 is under the Stability AI Community licence.

## Usage

```sh
cargo build --release
./target/release/acetate cut "Bass, Reese, Dark, Sub, F minor, 140 BPM, 2 bars" --bpm 140 --bars 2 -o reese.wav
./target/release/acetate cut "..." --steps 50 --cfg 6 --seed 7 --sampler dpmpp3m-sde --peak-db -1
./target/release/acetate inspect ~/.local/share/models/foundation/model.safetensors --grep layers.0
```

Prompting follows Foundation-1's taxonomy: instrument family, timbre words, FX,
key, BPM and bar count in the text. The CLI's `--bpm`/`--bars` set the rendered
length and the crop; put them in the prompt too so the model agrees.

## How a generation runs

1. Tokenise (T5, padded to 128) → T5 encoder graph → `[128, 768]`, padding rows zeroed.
2. `seconds_start = 0`, `seconds_total = ⌈seconds⌉` → Fourier number embedders → two `[768]` tokens.
3. Cross-attention context = `[prompt tokens; start; total]` (130 tokens, padding masked);
   global conditioning = `[start; total]` (1536).
4. Latent canvas `[64, L]`, `L = ⌈seconds · 44100 / 2048⌉` (or the full window with
   `--full-window`), noise × σ₀. The noise is MPS `torch.randn` after
   `torch.manual_seed(seed)`, drawn through metal-bridge's Philox generator contract.
5. k-diffusion loop (σ 500 → 0.3, polyexponential, ρ = 1): each step runs the DiT twice
   (conditional, and unconditional with a zeroed context), combines with CFG, converts
   v → denoised with `VDenoiser` scalings.
6. Oobleck decoder graph → `[2, L · 2048]` → crop to `bars × 4 × 60 / bpm` samples,
   short fade at the loop point, optional peak normalise, 24-bit WAV.

## Validation

The port is validated stage by stage against PyTorch-MPS, the way metal-bridge's
other ports were. The order of work:

1. `uv run tools/dump_reference.py --models ~/.local/share/models/foundation --device mps` on the Mac
   writes `ref/` with every intermediate for one prompt and seed.
2. `acetate t5 "<prompt>" --out t5.f32` and `cmp` against `ref/t5.f32`. Expect ULP-level
   differences at first from the host-side embedding gather — none, ideally, since
   it's a copy.
3. Initial noise: `acetate noise --seed <seed> --frames <latent_len from ref/meta.json>`
   and `cmp` against `ref/noise.f32`. Expect zero differences on the same macOS build;
   Apple does not promise the MPSGraph random stream across OS releases.
4. Number embedders: compare `seconds_*.f32`. These run on the host (`sin`/`cos`/matmul
   in f32), so they may differ in the last bit from MPS; if so, move them into a
   graph with `build::{sin, cos, linear}`.
5. DiT step 0: feed `ref/dit_in_000.f32` and the conditioning through `Dit::predict`,
   compare with `ref/dit_v_cond_000.f32`. This is where the real traps live
   (rotary layout, GLU split order, KV-head repeat order, LayerNorm op, fused vs
   staged attention). Fix one at a time; the metal-bridge playbook applies.
6. Full sampler with `--sampler dpmpp2m`: compare `latents.f32`.
7. Decoder: compare `audio.f32` (Snake log-scale flag, weight-norm fold order,
   transposed-conv padding).
8. Only then listen.

Known differences from the reference, by design until proven otherwise:

- `dpmpp3m-sde` uses a plain Gaussian noise sampler, not torchsde's Brownian tree.
- Self-attention is staged (matmul/softmax/matmul). If the reference used the fused
  MPS SDPA kernel, switch to `build::attention` — the choice is one line in `dit.rs`.
- Cross-attention masks padded prompt tokens. Current stable-audio-tools
  (`DiffusionTransformer.forward`) sets `cross_attn_cond_mask = None` ("temporarily
  disabling conditioning masks"), so the reference attends to the zeroed padding rows.
  Check against the installed version at DiT step 0; if it matches upstream, drop the mask.
- T5 runs in f32. stable-audio-tools' `T5Conditioner` loads the encoder with
  `.to(torch.float16)`, so expect step 2 to differ until the T5 graph runs in f16.

## Where it goes next

- Reference-conditioned generation (Foundation-1's audio-to-audio style transfer).
- `acetate serve`: a tiny HTTP API so a watched-folder → VirtualDJ sampler pipeline can
  request loops; tagging with [seratocue](https://github.com/monomadic/seratocue) for cue/BPM.
- Stable Audio 3 small/medium on the same substrate (T5Gemma encoder, SAME decoder,
  ping-pong sampler, no CFG).
- LoRA loading for genre packs.

## Development

```sh
cargo test                                # host-side tests on any OS
cargo clippy --all-targets -- -D warnings
RUST_LOG=debug cargo run -- cut "..."     # per-stage timing
```

The GPU paths need macOS 15+. `metal-bridge` is pinned by rev in `Cargo.toml`;
bump it deliberately, since a changed builder is a numerical change.

## License

MIT for this code. Model weights carry their own licences (Stability AI Community
for Foundation-1 / Stable Audio Open; Apache-2.0 for t5-base).
