//! `acetate`: bar-locked loops from Foundation-1 / Stable Audio Open on Apple silicon.

use std::path::PathBuf;
use std::time::Instant;

use acetate_core::audio;
use acetate_core::config::ModelConfig;
use acetate_core::sampler::{SamplerConfig, SamplerKind};
use acetate_core::weights::{self, Checkpoint, ModelFiles};
use acetate_model::{LoadOptions, Model, Request};
use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};

const HF: &str = "https://huggingface.co";

#[derive(Parser)]
#[command(name = "acetate", version, about)]
struct Cli {
    /// Directory with model.safetensors and t5/ (see `acetate models`).
    /// Default: ~/.local/share/models/foundation, then ./models/foundation-1.
    #[arg(long, env = "ACETATE_MODELS", global = true)]
    models: Option<PathBuf>,
    /// Architecture preset.
    #[arg(long, value_enum, default_value_t = Arch::Foundation1, global = true)]
    arch: Arch,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Arch {
    Foundation1,
    StableAudioOpen,
}

impl Arch {
    fn config(self) -> ModelConfig {
        match self {
            Arch::Foundation1 => ModelConfig::foundation1(),
            Arch::StableAudioOpen => ModelConfig::stable_audio_open_1_0(),
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Cut a loop.
    #[command(alias = "gen")]
    Cut(GenArgs),
    /// List the tensors in a safetensors file (name, dtype, shape).
    Inspect {
        file: PathBuf,
        /// Only names containing this text.
        #[arg(long)]
        grep: Option<String>,
    },
    /// Show which model files are expected and which are present.
    Models,
    /// Encode a prompt with T5 and write the embeddings as little-endian f32.
    T5 {
        prompt: String,
        #[arg(long, default_value = "t5.f32")]
        out: PathBuf,
    },
    /// Write the initial latent noise (`torch.manual_seed` + `torch.randn` on
    /// MPS) as little-endian f32, to compare with `ref/noise.f32`.
    Noise {
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Latent frames (`latent_len` in `ref/meta.json`); defaults to
        /// `--seconds` rounded up to the autoencoder hop.
        #[arg(long)]
        frames: Option<usize>,
        #[arg(long, default_value_t = 7.5)]
        seconds: f32,
        #[arg(long, default_value = "noise.f32")]
        out: PathBuf,
    },
}

#[derive(Args)]
struct GenArgs {
    /// Text prompt. Foundation-1 likes instrument, timbre, key, BPM and bar
    /// count in the prompt itself, e.g. "Drums, Kick, Punchy, 128 BPM, 4 bars".
    prompt: String,
    #[arg(long, default_value_t = 128.0)]
    bpm: f32,
    #[arg(long, default_value_t = 4)]
    bars: u32,
    /// Override the rendered length instead of bars × BPM.
    #[arg(long)]
    seconds: Option<f32>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 100)]
    steps: usize,
    #[arg(long, default_value_t = 7.0)]
    cfg: f32,
    #[arg(long, value_enum, default_value_t = Sampler::Dpmpp2m)]
    sampler: Sampler,
    /// Render the model's full native window and crop, as the reference does.
    #[arg(long)]
    full_window: bool,
    /// Output WAV (24-bit).
    #[arg(long, short, default_value = "out.wav")]
    out: PathBuf,
    /// Peak-normalise to this dBFS (omit to leave levels as generated).
    #[arg(long)]
    peak_db: Option<f32>,
    /// Loop-point fade in samples.
    #[arg(long, default_value_t = 64)]
    fade: usize,
}

#[derive(Clone, Copy, ValueEnum)]
enum Sampler {
    Euler,
    Dpmpp2m,
    Dpmpp3mSde,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_target(false)
        .init();
    let cli = Cli::parse();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let model_dir = weights::resolve_model_dir(cli.models.clone(), home.as_deref());
    match cli.command {
        Command::Inspect { file, grep } => inspect(&file, grep.as_deref()),
        Command::Models => models(&model_dir),
        Command::T5 { prompt, out } => t5(&model_dir, cli.arch.config(), &prompt, &out),
        Command::Noise {
            seed,
            frames,
            seconds,
            out,
        } => noise(cli.arch.config(), seed, frames, seconds, &out),
        Command::Cut(args) => cut(&model_dir, cli.arch.config(), args),
    }
}

fn inspect(file: &PathBuf, grep: Option<&str>) -> Result<()> {
    let c = Checkpoint::open(file)?;
    let mut total = 0usize;
    for (name, (dtype, shape)) in c.list() {
        if grep.is_some_and(|g| !name.contains(g)) {
            continue;
        }
        let n: usize = shape.iter().product();
        total += n;
        println!("{name}  {dtype}  {shape:?}");
    }
    println!("# {total} parameters listed");
    Ok(())
}

fn models(dir: &PathBuf) -> Result<()> {
    println!("model directory: {}\n", dir.display());
    let f = ModelFiles::in_dir(dir);
    for (what, p) in [
        ("main checkpoint", &f.main),
        ("T5 weights", &f.t5_weights),
        ("T5 tokenizer", &f.t5_tokenizer),
    ] {
        println!(
            "{} {what}: {}",
            if p.exists() { "✓" } else { "✗" },
            p.display()
        );
    }
    let d = dir.display();
    println!(
        "\nFetch with (Hugging Face, no sign-in needed; the Foundation-1 checkpoint is \
         published as Foundation_1.safetensors and saved here as model.safetensors):\n\
         \n  mkdir -p {d}/t5\
         \n  curl -fL -o {d}/model.safetensors {HF}/RoyalCities/Foundation-1/resolve/main/Foundation_1.safetensors\
         \n  curl -fL -o {d}/model_config.json {HF}/RoyalCities/Foundation-1/resolve/main/model_config.json\
         \n  curl -fL -o {d}/t5/model.safetensors {HF}/google-t5/t5-base/resolve/main/model.safetensors\
         \n  curl -fL -o {d}/t5/tokenizer.json {HF}/google-t5/t5-base/resolve/main/tokenizer.json\
         \n\nLookup order: --models / ACETATE_MODELS, ~/.local/share/models/foundation, ./models/foundation-1."
    );
    Ok(())
}

fn t5(dir: &PathBuf, config: ModelConfig, prompt: &str, out: &PathBuf) -> Result<()> {
    let model = Model::load(dir, config, &LoadOptions::default())?;
    let enc = model.tokenizer.encode(prompt)?;
    tracing::info!("{} tokens ({} real)", enc.ids.len(), enc.real_tokens());
    let started = Instant::now();
    let e = model.t5.encode(&enc.ids, &enc.mask)?;
    tracing::info!("T5 in {:.2?}", started.elapsed());
    let bytes: Vec<u8> = e.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, bytes).with_context(|| out.display().to_string())?;
    println!(
        "wrote {} ({} × {} f32)",
        out.display(),
        enc.ids.len(),
        e.len() / enc.ids.len()
    );
    Ok(())
}

fn noise(
    config: ModelConfig,
    seed: u64,
    frames: Option<usize>,
    seconds: f32,
    out: &PathBuf,
) -> Result<()> {
    let frames = frames.unwrap_or_else(|| config.latent_len_for_seconds(seconds));
    let channels = config.dit.io_channels;
    let n = acetate_model::noise::initial(seed, channels, frames)?;
    let bytes: Vec<u8> = n.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, bytes).with_context(|| out.display().to_string())?;
    println!(
        "wrote {} ({channels} × {frames} f32, seed {seed})",
        out.display()
    );
    Ok(())
}

fn cut(dir: &PathBuf, config: ModelConfig, a: GenArgs) -> Result<()> {
    let seconds = a
        .seconds
        .unwrap_or_else(|| ModelConfig::bars_to_seconds(a.bpm, a.bars));
    if seconds * config.sample_rate as f32 > config.sample_size as f32 {
        bail!(
            "{seconds:.2}s exceeds the model window ({:.2}s)",
            config.sample_size as f32 / config.sample_rate as f32
        );
    }
    let sampler = SamplerConfig {
        kind: match a.sampler {
            Sampler::Euler => SamplerKind::Euler,
            Sampler::Dpmpp2m => SamplerKind::DpmPp2M,
            Sampler::Dpmpp3mSde => SamplerKind::DpmPp3MSde,
        },
        steps: a.steps,
        cfg_scale: a.cfg,
        ..Default::default()
    };
    let started = Instant::now();
    let model = Model::load(dir, config.clone(), &LoadOptions::default())?;
    tracing::info!("loaded in {:.2?}", started.elapsed());

    let req = Request {
        prompt: a.prompt.clone(),
        seconds,
        seed: a.seed,
        sampler,
        full_window: a.full_window,
    };
    let started = Instant::now();
    let mut last = String::new();
    let out = model.generate(&req, |stage, i, n| {
        if stage != last {
            tracing::info!("{stage}");
            last = stage.to_owned();
        }
        if stage == "denoising" && (i + 1) % 10 == 0 {
            tracing::info!("  step {}/{n}", i + 1);
        }
    })?;
    tracing::info!(
        "generated {} latent frames with {} DiT calls in {:.2?}",
        out.latent_frames,
        out.dit_calls,
        started.elapsed()
    );

    let mut channels = out.channels;
    let frames = if a.seconds.is_some() {
        (seconds * out.sample_rate as f32).round() as usize
    } else {
        audio::bar_samples(a.bpm, a.bars, out.sample_rate)
    };
    audio::trim_and_fade(&mut channels, frames, a.fade);
    if let Some(db) = a.peak_db {
        audio::normalise_peak(&mut channels, db);
    }
    audio::write_wav_24(&a.out, &channels, out.sample_rate)?;
    println!(
        "{}  {} bars @ {} BPM  {:.3}s  {} samples",
        a.out.display(),
        a.bars,
        a.bpm,
        frames as f32 / out.sample_rate as f32,
        frames
    );
    Ok(())
}
