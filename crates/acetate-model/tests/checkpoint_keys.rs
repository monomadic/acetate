//! Every loader against the real Foundation-1 key list.
//!
//! `data/foundation1-keys.txt` is `acetate inspect` output for
//! `RoyalCities/Foundation-1` `Foundation_1.safetensors` (F16, 1.21 B
//! parameters including the unused encoder). The loaders run against a
//! manifest checkpoint that has those names and shapes and reads as zeros, so
//! a wrong name or shape fails here instead of on the Mac.

use std::collections::BTreeSet;

use acetate_core::config::ModelConfig;
use acetate_core::weights::{names, Checkpoint};
use acetate_model::decoder::Decoder;
use acetate_model::dit::Dit;
use acetate_model::pipeline::load_number_embedder;

const KEYS: &str = include_str!("data/foundation1-keys.txt");

fn checkpoint() -> Checkpoint {
    Checkpoint::from_inspect_listing("foundation1-keys.txt", KEYS).unwrap()
}

#[test]
fn number_embedders_load() {
    let ckpt = checkpoint();
    let config = ModelConfig::foundation1();
    for id in ["seconds_start", "seconds_total"] {
        let e = load_number_embedder(&ckpt, &config, id).unwrap();
        assert_eq!(e.frequencies.len(), 128);
        assert_eq!(e.features(), config.number_cond.features);
    }
}

/// Full width, two blocks: the zero-filled weights of all 24 would need
/// gigabytes. `every_block_has_the_same_tensors` covers the other 22.
#[test]
fn dit_loads() {
    let ckpt = checkpoint();
    let mut config = ModelConfig::foundation1().dit;
    config.depth = 2;
    let dit = Dit::load(&ckpt, &config).unwrap();
    assert_eq!(dit.blocks.len(), 2);
    assert_eq!(dit.inv_freq.len(), 16);
}

#[test]
fn every_block_has_the_same_tensors() {
    let ckpt = checkpoint();
    let depth = ModelConfig::foundation1().dit.depth;
    let all = ckpt.list();
    let suffixes = |i: usize| -> BTreeSet<(String, Vec<usize>)> {
        let prefix = format!("{}.", names::layer(i));
        all.iter()
            .filter_map(|(k, (_, shape))| {
                k.strip_prefix(&prefix)
                    .map(|s| (s.to_owned(), shape.clone()))
            })
            .collect()
    };
    let first = suffixes(0);
    assert!(!first.is_empty());
    for i in 1..depth {
        assert_eq!(suffixes(i), first, "block {i}");
    }
    assert!(
        suffixes(depth).is_empty(),
        "more blocks than the config's depth"
    );
}

#[test]
fn decoder_loads() {
    let ckpt = checkpoint();
    let config = ModelConfig::foundation1();
    Decoder::load(&ckpt, &config.decoder, true).unwrap();
}

/// Every DiT, decoder and conditioner tensor in the file is read by some
/// loader (the autoencoder's encoder is not used for text-to-audio).
#[test]
fn nothing_left_unread() {
    let ckpt = checkpoint();
    let config = ModelConfig::foundation1();
    for id in ["seconds_start", "seconds_total"] {
        load_number_embedder(&ckpt, &config, id).unwrap();
    }
    let mut dit = config.dit.clone();
    dit.depth = 2;
    Dit::load(&ckpt, &dit).unwrap();
    Decoder::load(&ckpt, &config.decoder, true).unwrap();
    let later_blocks: Vec<String> = (2..config.dit.depth)
        .map(|i| format!("{}.", names::layer(i)))
        .collect();
    let unread: Vec<String> = ckpt
        .unread()
        .into_iter()
        .filter(|k| !k.starts_with("pretransform.model.encoder."))
        .filter(|k| !later_blocks.iter().any(|p| k.starts_with(p)))
        .collect();
    assert!(unread.is_empty(), "unread tensors: {unread:#?}");
}
