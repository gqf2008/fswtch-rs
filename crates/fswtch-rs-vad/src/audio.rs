//! Audio decoding (via `symphonia`) and mono channel/resample helpers, with no tensor runtime.
//!
//! The previous FireRedVAD port carried aha's candle-based sinc resampler. Silero VAD is fed
//! 16 kHz mono f32 PCM, so the remaining needs are: decode WAV/MP3 to mono f32, average
//! interleaved channels, and resample to 16 kHz. All three are plain Rust here.

use std::{f64::consts::PI, io::Cursor};

use anyhow::{Result, anyhow};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Taps on each side of the windowed-sinc resampling kernel.
const SINC_HALF_TAPS: usize = 16;

/// Resamples mono f32 PCM from `orig_sr` to `target_sr` with a Hann-windowed sinc kernel.
///
/// `orig_sr == target_sr` returns the input unchanged. Downsampling lowers the sinc cutoff to
/// `target/orig` to avoid aliasing; boundaries are normalised over the available taps.
pub fn resample_mono(input: &[f32], orig_sr: usize, target_sr: usize) -> Vec<f32> {
    if orig_sr == 0 || target_sr == 0 || orig_sr == target_sr || input.is_empty() {
        return input.to_vec();
    }
    let ratio = target_sr as f64 / orig_sr as f64;
    let out_len = ((input.len() as f64) * ratio).ceil() as usize;
    let cutoff = ratio.min(1.0);
    let half = SINC_HALF_TAPS as f64;
    let half_i = SINC_HALF_TAPS as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        // Input sample position corresponding to output sample `i`.
        let center = i as f64 / ratio;
        let base = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut norm = 0.0f64;
        for idx in (base - half_i + 1)..=(base + half_i) {
            let t = center - idx as f64;
            if t.abs() >= half {
                continue;
            }
            let window = 0.5 * (1.0 + (PI * t / half).cos());
            let sinc = if t == 0.0 {
                cutoff
            } else {
                cutoff * (PI * cutoff * t).sin() / (PI * cutoff * t)
            };
            let k = window * sinc;
            // Normalize over the *available* taps only: taps outside the buffer (or clipped by
            // `get`) contribute no signal, so counting their weights in the denominator would
            // attenuate the first/last ~16 output samples (up to ~50 % for a constant input).
            if idx >= 0
                && let Some(&s) = input.get(idx as usize)
            {
                acc += s as f64 * k;
                norm += k;
            }
        }
        out.push(if norm.abs() > 1e-12 {
            (acc / norm) as f32
        } else {
            0.0
        });
    }
    out
}

/// Averages interleaved multi-channel PCM down to mono (truncating a trailing partial frame).
pub fn interleaved_to_mono(interleaved: &[f32], channels: usize) -> Result<Vec<f32>> {
    if channels == 0 {
        return Err(anyhow!("channels must be > 0"));
    }
    if channels == 1 {
        return Ok(interleaved.to_vec());
    }
    let frames = interleaved.len() / channels;
    let scale = 1.0 / channels as f32;
    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved[..frames * channels].chunks_exact(channels) {
        mono.push(frame.iter().sum::<f32>() * scale);
    }
    Ok(mono)
}

fn get_audio_format_from_bytes(bytes: &[u8]) -> Result<&'static str> {
    if bytes.len() < 12 {
        return Err(anyhow!("bytes too short: {}", bytes.len()));
    }
    if bytes.starts_with(&[0x52, 0x49, 0x46, 0x46]) {
        if bytes[8..12] == [0x57, 0x41, 0x56, 0x45] {
            Ok("wav")
        } else {
            Ok("riff")
        }
    } else if bytes.starts_with(&[0xFF, 0xFB])
        || bytes.starts_with(&[0xFF, 0xF3])
        || bytes.starts_with(&[0xFF, 0xF2])
    {
        Ok("mp3")
    } else if bytes.len() >= 3 && bytes[0..3] == [0x49, 0x44, 0x33] {
        // ID3 tag — typically MP3.
        Ok("mp3")
    } else if bytes.len() >= 4 && bytes[0..4] == [0x46, 0x4F, 0x52, 0x4D] {
        Ok("aiff")
    } else if bytes.len() >= 4 && bytes[0..4] == [0x4F, 0x67, 0x67, 0x53] {
        Ok("ogg")
    } else if bytes.len() >= 4 && bytes[0..4] == [0x66, 0x4C, 0x61, 0x43] {
        Ok("flac")
    } else if bytes.len() >= 8 && bytes[4..8] == [0x6D, 0x70, 0x34, 0x20] {
        Ok("m4a")
    } else if bytes.len() >= 8 && bytes[4..8] == [0x6D, 0x70, 0x34, 0x61] {
        Ok("mp4")
    } else {
        Err(anyhow!("unknown audio format"))
    }
}

/// Decodes WAV/MP3/other symphonia-supported bytes to mono f32 PCM at the source sample rate.
/// Returns `(samples, sample_rate)`.
///
/// Consumes `audio_vec` (the decoder needs an owned reader; passing `&[u8]` would force a
/// full copy of the byte buffer). A decode error after at least one packet is tolerated
/// (the corrupt tail is dropped); failing before any packet decodes is a hard error, so the
/// caller can tell "unreadable audio" from "audio that contains no speech".
pub fn decode_audio_to_mono(audio_vec: Vec<u8>) -> Result<(Vec<f32>, usize)> {
    let extension = get_audio_format_from_bytes(&audio_vec)?;
    let content = Cursor::new(audio_vec);
    let mss = MediaSourceStream::new(Box::new(content), Default::default());

    let mut hint = Hint::new();
    hint.with_extension(extension);

    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("no default audio track found"))?;
    let sample_rate = track.codec_params.sample_rate.unwrap_or(0) as usize;
    if sample_rate == 0 {
        return Err(anyhow!("audio stream has no sample rate"));
    }
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    // Per-channel buffers; `channels` is fixed by the first decoded packet.
    let mut per_channel: Vec<Vec<f32>> = Vec::new();
    let mut decoded_any = false;
    while let Ok(packet) = format.next_packet() {
        match decoder.decode(&packet) {
            Ok(decoded) => {
                decoded_any = true;
                let n_ch = decoded.spec().channels.count();
                if per_channel.len() < n_ch {
                    per_channel.resize_with(n_ch, Vec::new);
                }
                // Per-variant sample conversion into the per-channel f32 buffers.
                macro_rules! extend_channels {
                    ($buf:expr, $conv:expr) => {
                        for (ch, out) in per_channel.iter_mut().enumerate().take(n_ch) {
                            out.extend($buf.chan(ch).iter().map($conv));
                        }
                    };
                }
                match &decoded {
                    AudioBufferRef::F32(buf) => extend_channels!(buf, |s: &f32| *s),
                    AudioBufferRef::F64(buf) => extend_channels!(buf, |s: &f64| *s as f32),
                    AudioBufferRef::S16(buf) => {
                        extend_channels!(buf, |s: &i16| *s as f32 / 32768.0)
                    }
                    AudioBufferRef::S24(buf) => {
                        extend_channels!(buf, |s: &symphonia::core::sample::i24| {
                            s.inner() as f32 / 8388608.0
                        })
                    }
                    AudioBufferRef::S32(buf) => {
                        extend_channels!(buf, |s: &i32| *s as f32 / 2_147_483_648.0)
                    }
                    AudioBufferRef::S8(buf) => extend_channels!(buf, |s: &i8| *s as f32 / 128.0),
                    AudioBufferRef::U8(buf) => {
                        extend_channels!(buf, |s: &u8| (*s as f32 - 128.0) / 128.0)
                    }
                    AudioBufferRef::U16(buf) => {
                        extend_channels!(buf, |s: &u16| (*s as f32 - 32768.0) / 32768.0)
                    }
                    AudioBufferRef::U24(buf) => {
                        extend_channels!(buf, |s: &symphonia::core::sample::u24| {
                            (s.inner() as f32 - 8388608.0) / 8388608.0
                        })
                    }
                    AudioBufferRef::U32(buf) => extend_channels!(buf, |s: &u32| {
                        (*s as f64 - 2_147_483_648.0) as f32 / 2_147_483_648.0
                    }),
                }
            }
            Err(e) => {
                // Tolerate a corrupt tail (keep the audio decoded so far), but fail when
                // nothing decoded at all — otherwise a truncated/corrupt input is
                // indistinguishable from silence.
                if !decoded_any {
                    return Err(anyhow!("audio decode failed before any packet: {e}"));
                }
                eprintln!("decode error: {e}");
                break;
            }
        }
    }
    let mono = downmix(per_channel);
    Ok((mono, sample_rate))
}

/// Averages per-channel buffers into mono (empty when there are no channels). Takes the
/// channel buffers by value so the single-channel case (the common speech case) moves the
/// decoded PCM out instead of cloning it.
fn downmix(per_channel: Vec<Vec<f32>>) -> Vec<f32> {
    let mut chans = per_channel;
    if chans.is_empty() {
        return Vec::new();
    }
    if chans.len() == 1 {
        return std::mem::take(&mut chans[0]);
    }
    let len = chans.iter().map(Vec::len).min().unwrap_or(0);
    let scale = 1.0 / chans.len() as f32;
    (0..len)
        .map(|i| chans.iter().map(|ch| ch[i]).sum::<f32>() * scale)
        .collect()
}

/// Down-mixes f32 PCM (interleaved) and resamples to `target_sample_rate` when both rates are
/// known and differ. Returns mono f32.
pub fn resample_audio_from_vec_f32(
    audio_vec: Vec<f32>,
    channels: usize,
    orig_sr: Option<usize>,
    target_sample_rate: Option<usize>,
) -> Result<Vec<f32>> {
    let mut mono = interleaved_to_mono(&audio_vec, channels)?;
    if let (Some(target), Some(orig)) = (target_sample_rate, orig_sr)
        && target != orig
    {
        mono = resample_mono(&mono, orig, target);
    }
    Ok(mono)
}

/// Decodes raw audio bytes to mono f32 and resamples to `target_sample_rate` when provided.
/// Consumes `audio_vec` (see [`decode_audio_to_mono`]).
pub fn resample_audio_from_bytes(
    audio_vec: Vec<u8>,
    target_sample_rate: Option<usize>,
) -> Result<Vec<f32>> {
    let (mono, sr) = decode_audio_to_mono(audio_vec)?;
    Ok(match target_sample_rate {
        Some(target) if target != sr => resample_mono(&mono, sr, target),
        _ => mono,
    })
}

/// Reads an audio file and returns mono f32 at `target_sample_rate` when provided.
pub fn load_audio_with_resample(path: &str, target_sample_rate: Option<usize>) -> Result<Vec<f32>> {
    let path = path.strip_prefix("file://").unwrap_or(path);
    let bytes = std::fs::read(path)?;
    resample_audio_from_bytes(bytes, target_sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_downmix_averages_channels() {
        assert_eq!(
            interleaved_to_mono(&[1.0, 3.0, -1.0, 1.0], 2).unwrap(),
            vec![2.0, 0.0]
        );
        assert_eq!(
            interleaved_to_mono(&[0.5, 0.25], 1).unwrap(),
            vec![0.5, 0.25]
        );
        assert!(interleaved_to_mono(&[1.0], 0).is_err());
        // Trailing partial frame is dropped.
        assert_eq!(interleaved_to_mono(&[1.0, 3.0, 7.0], 2).unwrap(), vec![2.0]);
    }

    #[test]
    fn resample_is_identity_at_same_rate_and_empty_on_empty() {
        let x: Vec<f32> = (0..100).map(|i| i as f32).collect();
        assert_eq!(resample_mono(&x, 16_000, 16_000), x);
        assert!(resample_mono(&[], 8_000, 16_000).is_empty());
    }

    #[test]
    fn resample_upsamples_and_preserves_sine_frequency() {
        let sr = 16_000usize;
        let freq = 440.0f32;
        let x: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect();
        // 16k -> 8k: half the samples, still ~440 Hz (zero-crossing count over 1 s ≈ 880).
        let y = resample_mono(&x, sr, sr / 2);
        assert_eq!(y.len(), sr / 2);
        let crossings = y
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        assert!(
            (crossings as i32 - 880).abs() <= 10,
            "zero crossings {crossings} far from 880"
        );
        // 8k -> 16k restores the length.
        let z = resample_mono(&y, sr / 2, sr);
        assert_eq!(z.len(), sr);
    }

    #[test]
    fn resample_handles_44k_to_16k() {
        let x = vec![0.25f32; 44_100];
        let y = resample_mono(&x, 44_100, 16_000);
        assert_eq!(y.len(), 16_000);
        // Interior stays near DC 0.25.
        assert!((y[8_000] - 0.25).abs() < 1e-3);
        // Boundaries stay near DC 0.25 too: the kernel normalizes over the *available* taps,
        // so the first/last output samples must not fade toward zero.
        assert!((y[0] - 0.25).abs() < 1e-2, "y[0] = {}", y[0]);
        assert!(
            (y[y.len() - 1] - 0.25).abs() < 1e-2,
            "tail y[-1] = {}",
            y[y.len() - 1]
        );
    }
}
