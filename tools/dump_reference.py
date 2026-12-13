# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "transformers", "numpy", "stable-audio-tools"]
# ///
"""Dump per-stage reference tensors from the PyTorch model, for `acetate verify`.

The port matches PyTorch one stage at a time. This writes, for one prompt and
one seed, every intermediate the Rust side can reproduce, as little-endian f32:

    ref/
      tokens.json               ids, mask
      t5.f32                    [128, 768]  T5 last_hidden_state × mask
      seconds_start.f32         [768]
      seconds_total.f32         [768]
      noise.f32                 [64, L]     torch.randn on the chosen device
      sigmas.f32                [steps + 1]
      dit_in_000.f32            [64, L]     x · c_in at step 0
      dit_t_000.f32             [256]       Fourier timestep features
      dit_v_cond_000.f32        [64, L]     raw v, conditional branch
      dit_v_uncond_000.f32      [64, L]     raw v, unconditional branch
      latents.f32               [64, L]     after the sampler
      audio.f32                 [2, L·2048] decoder output
      meta.json                 shapes, versions, device, OS build

Run on the Mac with `uv run tools/dump_reference.py --models ~/.local/share/models/foundation ...`.
`--device mps` is the reference the Rust side targets; `--device cpu` is a
sanity reference only (different rounding).

Only the hooks and the loop below are specific to this tool; model loading is
stable-audio-tools' own.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch


def save(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().to("cpu", torch.float32).contiguous().numpy()
    arr.astype("<f4").tofile(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--prompt", default="Drums, Kick, Punchy, Clean, 128 BPM, 4 bars")
    ap.add_argument("--seconds", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--sampler", default="dpmpp-2m", help="dpmpp-2m is deterministic; dpmpp-3m-sde is the SAO default")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--full-window", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("ref"))
    args = ap.parse_args()

    from stable_audio_tools import create_model_from_config
    from stable_audio_tools.models.utils import load_ckpt_state_dict
    from stable_audio_tools.inference.generation import generate_diffusion_cond

    config = json.loads((args.models / "model_config.json").read_text())
    model = create_model_from_config(config)
    model.load_state_dict(load_ckpt_state_dict(str(args.models / "model.safetensors")), strict=False)
    model = model.to(args.device).eval().requires_grad_(False)
    sr = config["sample_rate"]
    hop = model.pretransform.downsampling_ratio
    args.out.mkdir(parents=True, exist_ok=True)

    seconds_total = float(np.ceil(args.seconds))
    if args.full_window:
        sample_size = config["sample_size"]
    else:
        frames = int(np.ceil(args.seconds * sr / hop))
        sample_size = frames * hop
    latent_len = sample_size // hop

    # --- conditioning stages -------------------------------------------------
    cond = model.conditioner([{"prompt": args.prompt, "seconds_start": 0, "seconds_total": seconds_total}], args.device)
    t5_emb, t5_mask = cond["prompt"]
    save(args.out / "t5.f32", t5_emb[0])
    save(args.out / "seconds_start.f32", cond["seconds_start"][0][0, 0])
    save(args.out / "seconds_total.f32", cond["seconds_total"][0][0, 0])
    tok = model.conditioner.conditioners["prompt"].tokenizer(
        [args.prompt], truncation=True, max_length=128, padding="max_length", return_tensors="pt"
    )
    (args.out / "tokens.json").write_text(json.dumps({"ids": tok["input_ids"][0].tolist(), "mask": tok["attention_mask"][0].tolist()}))

    # --- hook the DiT to capture every call ----------------------------------
    calls: list[dict] = []
    dit = model.model  # ConditionedDiffusionModelWrapper
    inner = dit.model  # DiTWrapper
    original = inner.forward

    def hooked(x, t, **kw):
        out = original(x, t, **kw)
        calls.append({"x": x.detach().clone(), "t": t.detach().clone(), "v": out.detach().clone(),
                      "has_ctx": kw.get("cross_attn_cond") is not None and bool(kw["cross_attn_cond"].abs().sum() > 0)})
        return out

    inner.forward = hooked

    torch.manual_seed(args.seed)
    noise = torch.randn([1, model.io_channels, latent_len], device=args.device)
    save(args.out / "noise.f32", noise[0])

    audio = generate_diffusion_cond(
        model,
        steps=args.steps,
        cfg_scale=args.cfg,
        conditioning=[{"prompt": args.prompt, "seconds_start": 0, "seconds_total": seconds_total}],
        sample_size=sample_size,
        sigma_min=0.3,
        sigma_max=500,
        sampler_type=args.sampler,
        device=args.device,
        seed=args.seed,
        init_noise=noise if "init_noise" in generate_diffusion_cond.__code__.co_varnames else None,
        return_latents=False,
    )
    save(args.out / "audio.f32", audio[0])

    # The wrapper batches cond and uncond; split by half if it did.
    step = 0
    for c in calls:
        x, t, v = c["x"], c["t"], c["v"]
        if x.shape[0] == 2:
            x_c, v_c, v_u = x[0], v[0], v[1]
        else:
            x_c, v_c, v_u = x[0], v[0], None
        save(args.out / f"dit_in_{step:03d}.f32", x_c)
        save(args.out / f"dit_v_cond_{step:03d}.f32", v_c)
        if v_u is not None:
            save(args.out / f"dit_v_uncond_{step:03d}.f32", v_u)
        (args.out / f"dit_t_{step:03d}.json").write_text(json.dumps({"t": float(t.flatten()[0])}))
        step += 1

    meta = {
        "prompt": args.prompt, "seconds": args.seconds, "seconds_total": seconds_total,
        "seed": args.seed, "steps": args.steps, "cfg": args.cfg, "sampler": args.sampler,
        "device": args.device, "latent_len": latent_len, "sample_size": sample_size,
        "dit_calls": len(calls), "torch": torch.__version__, "platform": platform.platform(),
        "macos_build": subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip() if platform.system() == "Darwin" else None,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
