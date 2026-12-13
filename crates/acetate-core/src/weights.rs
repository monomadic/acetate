//! Checkpoint access: memory-mapped safetensors, F32/F16/BF16 → F32, shape
//! checks against the config, and the two host-side transforms a port needs
//! before upload (weight-norm folding, interleaved GLU split).
//!
//! Tensor names follow stable-audio-tools' `model.safetensors` for the DiT
//! and decoder (prefixes `model.model.` and `pretransform.model.decoder.`)
//! and Hugging Face `t5-base` for the text encoder. Names are data: the CLI's
//! `inspect` prints what a file actually holds, and [`Checkpoint::expect`]
//! fails with both the name and the shape it wanted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;

/// One tensor as the model wants it: F32, row-major, with its shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// A memory-mapped safetensors file.
pub struct Checkpoint {
    path: PathBuf,
    map: Mmap,
}

impl Checkpoint {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file =
            std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the file is opened read-only and not modified while mapped.
        let map =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        SafeTensors::deserialize(&map)
            .with_context(|| format!("not safetensors: {}", path.display()))?;
        Ok(Self { path, map })
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.map).expect("validated in open")
    }

    /// Every tensor name with its dtype and shape, sorted.
    pub fn list(&self) -> BTreeMap<String, (String, Vec<usize>)> {
        self.tensors()
            .tensors()
            .into_iter()
            .map(|(name, view)| (name, (format!("{:?}", view.dtype()), view.shape().to_vec())))
            .collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors().tensor(name).is_ok()
    }

    /// Load a tensor as F32 whatever its stored dtype.
    pub fn get(&self, name: &str) -> Result<Tensor> {
        let t = self.tensors();
        let view = t
            .tensor(name)
            .map_err(|_| anyhow!("{}: no tensor named {name:?}", self.path.display()))?;
        let bytes = view.data();
        let data = match view.dtype() {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect(),
            Dtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect(),
            other => bail!("{name}: unsupported dtype {other:?}"),
        };
        Ok(Tensor {
            shape: view.shape().to_vec(),
            data,
        })
    }

    /// Load and require an exact shape.
    pub fn expect(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self.get(name)?;
        if t.shape != shape {
            bail!(
                "{name}: shape {:?} in {}, model wants {shape:?}",
                t.shape,
                self.path.display()
            );
        }
        Ok(t)
    }

    /// The first present name from a list of spellings (checkpoints from
    /// different PyTorch versions store weight-norm parameters under
    /// `weight_g`/`weight_v` or `parametrizations.weight.original0/1`).
    pub fn first_present<'a>(&self, names: &[&'a str]) -> Option<&'a str> {
        names.iter().copied().find(|n| self.contains(n))
    }
}

/// `torch._weight_norm(v, g, dim=0)`: `w = v * (g / ‖v‖)` where the norm is
/// over every axis but the first, per output channel. Computed as PyTorch
/// does: `g / norm` first, then the product.
pub fn fold_weight_norm(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    let out = v.shape[0];
    if g.len() != out {
        bail!("weight_norm g {:?} vs v {:?}", g.shape, v.shape);
    }
    let per = v.len() / out;
    let mut data = Vec::with_capacity(v.len());
    for o in 0..out {
        let row = &v.data[o * per..(o + 1) * per];
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = g.data[o] / norm;
        data.extend(row.iter().map(|x| x * scale));
    }
    Ok(Tensor {
        shape: v.shape.clone(),
        data,
    })
}

/// Load a weight-normed layer's effective weight under either naming scheme.
pub fn weight_normed(ckpt: &Checkpoint, prefix: &str, shape: &[usize]) -> Result<Tensor> {
    let (g_name, v_name) = (format!("{prefix}.weight_g"), format!("{prefix}.weight_v"));
    let (g_new, v_new) = (
        format!("{prefix}.parametrizations.weight.original0"),
        format!("{prefix}.parametrizations.weight.original1"),
    );
    let (g, v) = if ckpt.contains(&g_name) {
        (ckpt.get(&g_name)?, ckpt.expect(&v_name, shape)?)
    } else if ckpt.contains(&g_new) {
        (ckpt.get(&g_new)?, ckpt.expect(&v_new, shape)?)
    } else if ckpt.contains(&format!("{prefix}.weight")) {
        // Already folded (e.g. by `remove_weight_norm` before export).
        return ckpt.expect(&format!("{prefix}.weight"), shape);
    } else {
        bail!("{prefix}: no weight, weight_g/weight_v or parametrizations found");
    };
    fold_weight_norm(&g, &v)
}

/// Split a GLU projection `[2·inner, in]` into the value and gate halves, as
/// `x.chunk(2, dim=-1)` on its output: the first `inner` rows are the value,
/// the second the gate (stable-audio-tools applies the activation to the gate).
pub fn split_glu(proj: &Tensor) -> Result<(Tensor, Tensor)> {
    let rows = proj.shape[0];
    if !rows.is_multiple_of(2) {
        bail!("GLU projection has odd row count {rows}");
    }
    let inner = rows / 2;
    let cols: usize = proj.shape[1..].iter().product();
    let (a, b) = proj.data.split_at(inner * cols);
    let mut shape = proj.shape.clone();
    shape[0] = inner;
    Ok((
        Tensor {
            shape: shape.clone(),
            data: a.to_vec(),
        },
        Tensor {
            shape,
            data: b.to_vec(),
        },
    ))
}

/// Split a fused `to_kv` weight `[2·kv, in]` into K and V `[kv, in]`.
pub fn split_kv(kv: &Tensor) -> Result<(Tensor, Tensor)> {
    split_glu(kv)
}

/// Where the model files live. `dir` holds `model.safetensors` (DiT +
/// decoder + number conditioners) and `t5/` with Hugging Face `t5-base`
/// (`model.safetensors`, `tokenizer.json`).
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub main: PathBuf,
    pub t5_weights: PathBuf,
    pub t5_tokenizer: PathBuf,
}

impl ModelFiles {
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            main: dir.join("model.safetensors"),
            t5_weights: dir.join("t5").join("model.safetensors"),
            t5_tokenizer: dir.join("t5").join("tokenizer.json"),
        }
    }

    pub fn missing(&self) -> Vec<&Path> {
        [&self.main, &self.t5_weights, &self.t5_tokenizer]
            .into_iter()
            .filter(|p| !p.exists())
            .map(|p| p.as_path())
            .collect()
    }
}

/// Where to look for the model directory when `--models` / `ACETATE_MODELS`
/// is not given, in order: `~/.local/share/models/foundation`, then
/// `./models/foundation-1`.
pub fn default_model_dirs(home: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home {
        dirs.push(home.join(".local/share/models/foundation"));
    }
    dirs.push(PathBuf::from("models/foundation-1"));
    dirs
}

/// The model directory: `explicit` (from `--models` or `ACETATE_MODELS`) if
/// given, else the first of [`default_model_dirs`] that holds all the files,
/// else the first that exists, else the first candidate (where downloads
/// should go).
pub fn resolve_model_dir(explicit: Option<PathBuf>, home: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir;
    }
    let candidates = default_model_dirs(home);
    candidates
        .iter()
        .find(|d| ModelFiles::in_dir(d).missing().is_empty())
        .or_else(|| candidates.iter().find(|d| d.is_dir()))
        .unwrap_or(&candidates[0])
        .clone()
}

/// Tensor names for the DiT and decoder, in one place.
pub mod names {
    pub const DIT: &str = "model.model";
    pub const DECODER: &str = "pretransform.model.decoder";
    pub const COND: &str = "conditioner.conditioners";

    pub fn layer(i: usize) -> String {
        format!("{DIT}.transformer.layers.{i}")
    }
    pub fn number_embedder(id: &str) -> String {
        format!("{COND}.{id}.embedder.embedding")
    }
    /// Decoder layer indices: `0` input conv, `1..=5` upsampling blocks,
    /// `6` final Snake, `7` output conv.
    pub fn decoder_block(level: usize) -> String {
        format!("{DECODER}.layers.{}", level + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_fold_matches_definition() {
        // v: two output rows of 3; g: per-row target norms.
        let v = Tensor {
            shape: vec![2, 3],
            data: vec![3.0, 4.0, 0.0, 0.0, 0.0, 2.0],
        };
        let g = Tensor {
            shape: vec![2, 1],
            data: vec![10.0, 1.0],
        };
        let w = fold_weight_norm(&g, &v).unwrap();
        assert_eq!(w.data, [6.0, 8.0, 0.0, 0.0, 0.0, 1.0]);
        let norm0 = (36.0f32 + 64.0).sqrt();
        assert_eq!(norm0, 10.0);
    }

    #[test]
    fn glu_split_halves_rows() {
        let p = Tensor {
            shape: vec![4, 2],
            data: (0..8).map(|i| i as f32).collect(),
        };
        let (value, gate) = split_glu(&p).unwrap();
        assert_eq!(value.shape, [2, 2]);
        assert_eq!(value.data, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(gate.data, [4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn safetensors_roundtrip() {
        use safetensors::tensor::{serialize, TensorView};
        let f32s = [1.0f32, -2.5, 3.0];
        let bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![3], &bytes).unwrap();
        let halves: Vec<u8> = f32s
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let hview = TensorView::new(Dtype::F16, vec![1, 3], &halves).unwrap();
        let file = serialize([("a.weight", view), ("b.weight_g", hview)], &None).unwrap();
        let dir = std::env::temp_dir().join(format!("acetate-core-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        std::fs::write(&path, file).unwrap();
        let c = Checkpoint::open(&path).unwrap();
        assert_eq!(c.list().len(), 2);
        assert_eq!(c.expect("a.weight", &[3]).unwrap().data, f32s);
        assert_eq!(c.get("b.weight_g").unwrap().data, f32s);
        assert!(c.expect("a.weight", &[1, 3]).is_err());
        assert!(c.get("nope").is_err());
        assert_eq!(c.first_present(&["x", "a.weight"]), Some("a.weight"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn model_dir_lookup_order() {
        let home = std::env::temp_dir().join(format!("acetate-home-{}", std::process::id()));
        let shared = home.join(".local/share/models/foundation");
        std::fs::remove_dir_all(&home).ok();

        // Explicit wins, even if it doesn't exist.
        let explicit = PathBuf::from("/nowhere");
        assert_eq!(
            resolve_model_dir(Some(explicit.clone()), Some(&home)),
            explicit
        );
        // Nothing on disk: downloads go to the shared location.
        assert_eq!(resolve_model_dir(None, Some(&home)), shared);
        // No home: the repo-relative directory.
        assert_eq!(
            resolve_model_dir(None, None),
            PathBuf::from("models/foundation-1")
        );
        // A complete shared directory is chosen.
        std::fs::create_dir_all(shared.join("t5")).unwrap();
        for f in [
            "model.safetensors",
            "t5/model.safetensors",
            "t5/tokenizer.json",
        ] {
            std::fs::write(shared.join(f), b"").unwrap();
        }
        assert_eq!(resolve_model_dir(None, Some(&home)), shared);
        std::fs::remove_dir_all(&home).ok();
    }
}
