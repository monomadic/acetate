//! WAV output and bar-exact trimming for loops.

use std::path::Path;

use anyhow::{Context, Result};

/// Samples for `bars` bars of 4/4 at `bpm` and `sample_rate`, rounded to the
/// nearest sample (the generator pads to the autoencoder hop; the DJ wants
/// the loop point on the bar).
pub fn bar_samples(bpm: f32, bars: u32, sample_rate: u32) -> usize {
    (bars as f64 * 4.0 * 60.0 / bpm as f64 * sample_rate as f64).round() as usize
}

/// Write interleaved or planar stereo f32 as 24-bit PCM (what VDJ samplers
/// and most DAWs accept without resampling fuss).
pub fn write_wav_24(path: impl AsRef<Path>, channels: &[Vec<f32>], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path.as_ref(), spec)
        .with_context(|| format!("create {}", path.as_ref().display()))?;
    let frames = channels.first().map_or(0, Vec::len);
    let scale = 8_388_607.0f32; // 2^23 - 1
    for i in 0..frames {
        for ch in channels {
            let v = (ch[i].clamp(-1.0, 1.0) * scale).round() as i32;
            w.write_sample(v)?;
        }
    }
    w.finalize()?;
    Ok(())
}

/// Peak-normalise in place to `peak_db` (e.g. -1.0 dBFS). No-op on silence.
pub fn normalise_peak(channels: &mut [Vec<f32>], peak_db: f32) {
    let peak = channels
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f32, |m, v| m.max(v.abs()));
    if peak <= 0.0 {
        return;
    }
    let target = 10f32.powf(peak_db / 20.0);
    let g = target / peak;
    for c in channels {
        for v in c {
            *v *= g;
        }
    }
}

/// Trim every channel to `frames` samples from the start, and apply a short
/// linear fade at both ends (`fade` samples) so the loop point does not click.
pub fn trim_and_fade(channels: &mut [Vec<f32>], frames: usize, fade: usize) {
    for c in channels.iter_mut() {
        c.truncate(frames);
        let n = c.len();
        let fade = fade.min(n / 2);
        for i in 0..fade {
            let g = i as f32 / fade as f32;
            c[i] *= g;
            c[n - 1 - i] *= g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_at_128() {
        // 4 bars @ 128 BPM = 7.5 s = 330750 samples at 44.1 kHz
        assert_eq!(bar_samples(128.0, 4, 44_100), 330_750);
    }

    #[test]
    fn trim_fade_and_normalise() {
        let mut ch = vec![vec![0.5f32; 10], vec![-0.25; 10]];
        trim_and_fade(&mut ch, 8, 2);
        assert_eq!(ch[0].len(), 8);
        assert_eq!(ch[0][0], 0.0);
        assert_eq!(ch[0][1], 0.25);
        assert_eq!(ch[0][4], 0.5);
        normalise_peak(&mut ch, 0.0);
        assert!((ch[0][4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn wav_roundtrip() {
        let dir = std::env::temp_dir().join(format!("acetate-wav-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.wav");
        write_wav_24(&p, &[vec![0.0, 0.5, -0.5], vec![1.0, -1.0, 0.0]], 44_100).unwrap();
        let r = hound::WavReader::open(&p).unwrap();
        assert_eq!(r.spec().channels, 2);
        assert_eq!(r.spec().bits_per_sample, 24);
        assert_eq!(r.len(), 6);
        std::fs::remove_dir_all(dir).ok();
    }
}
