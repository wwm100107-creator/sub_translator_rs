use async_trait::async_trait;
use sub_types::{SubError, TimeRangeMs};

use crate::dsp::{frame_rms, Biquad, TARGET_SAMPLE_RATE_HZ};
use crate::vad::{postprocess_vad_ranges, samples_to_duration_ms, VadDetector};

const FRAME_LEN_SAMPLES: usize = 320; // 20 ms at 16 kHz
const HOP_LEN_SAMPLES: usize = 160; // 10 ms hop
const HOP_MS: u64 = 10;
const FRAME_MS: u64 = 20;

/// Pure-Rust deterministic energy + ZCR + speech-band ratio VAD fallback.
///
/// Rejects pure silence and steady broadband white noise while detecting
/// modulated speech-band bursts (300–3000 Hz).
#[derive(Debug, Clone)]
pub struct EnergyVadDetector {
    pub min_rms: f32,
    pub max_speech_zcr: f32,
    pub min_speech_band_ratio: f32,
    pub min_burst_frames: usize,
}

impl Default for EnergyVadDetector {
    fn default() -> Self {
        Self {
            min_rms: 0.005,
            max_speech_zcr: 0.36,
            min_speech_band_ratio: 0.60,
            min_burst_frames: 4, // >= 40ms active core
        }
    }
}

impl EnergyVadDetector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn detect_sync(&self, pcm_16k: &[f32]) -> Vec<TimeRangeMs> {
        if pcm_16k.len() < FRAME_LEN_SAMPLES {
            return Vec::new();
        }
        let total_ms = samples_to_duration_ms(pcm_16k.len());
        if total_ms == 0 {
            return Vec::new();
        }

        // Precompute speech-band (300-3000 Hz) and high-band (3500-7600 Hz) signals
        let mut speech_hp = Biquad::butterworth_highpass(TARGET_SAMPLE_RATE_HZ, 300.0);
        let mut speech_lp = Biquad::butterworth_lowpass(TARGET_SAMPLE_RATE_HZ, 3_000.0);
        let mut high_hp = Biquad::butterworth_highpass(TARGET_SAMPLE_RATE_HZ, 3_500.0);
        let mut high_lp = Biquad::butterworth_lowpass(TARGET_SAMPLE_RATE_HZ, 7_600.0);

        let mut speech_band = Vec::with_capacity(pcm_16k.len());
        let mut high_band = Vec::with_capacity(pcm_16k.len());
        let mut clean = Vec::with_capacity(pcm_16k.len());

        for &raw in pcm_16k {
            let x = if raw.is_finite() { raw as f64 } else { 0.0 };
            clean.push(x as f32);
            let sb = speech_lp.process(speech_hp.process(x));
            let hb = high_lp.process(high_hp.process(x));
            speech_band.push(if sb.is_finite() { sb as f32 } else { 0.0 });
            high_band.push(if hb.is_finite() { hb as f32 } else { 0.0 });
        }

        struct FrameFeat {
            start_ms: u64,
            end_ms: u64,
            rms: f32,
            zcr: f32,
            speech_ratio: f32,
        }

        let mut feats = Vec::new();
        let mut offset = 0;
        while offset + FRAME_LEN_SAMPLES <= clean.len() {
            let end = offset + FRAME_LEN_SAMPLES;
            let frame = &clean[offset..end];
            let rms = frame_rms(frame);
            let zcr = zero_crossing_rate(frame);
            let e_speech = energy_sum(&speech_band[offset..end]);
            let e_high = energy_sum(&high_band[offset..end]);
            let speech_ratio = if e_speech + e_high > 1e-12 {
                (e_speech / (e_speech + e_high)) as f32
            } else {
                0.0
            };

            let frame_idx = (offset / HOP_LEN_SAMPLES) as u64;
            let start_ms = frame_idx * HOP_MS;
            let end_ms = (start_ms + FRAME_MS).min(total_ms);

            feats.push(FrameFeat {
                start_ms,
                end_ms,
                rms,
                zcr,
                speech_ratio,
            });
            offset += HOP_LEN_SAMPLES;
        }

        if feats.is_empty() {
            return Vec::new();
        }

        // Estimate adaptive noise floor from lower 25th percentile frame RMS
        let mut sorted_rms: Vec<f32> = feats.iter().map(|f| f.rms).collect();
        sorted_rms.sort_by(|a, b| a.total_cmp(b));
        let p25_idx = sorted_rms.len() / 4;
        let adaptive_floor = sorted_rms[p25_idx].max(self.min_rms);

        // Classify each frame as speech-active or non-speech
        let mut active = vec![false; feats.len()];
        for (i, f) in feats.iter().enumerate() {
            if f.rms < self.min_rms {
                continue;
            }
            let clear_speech_band =
                f.speech_ratio >= self.min_speech_band_ratio && f.zcr <= self.max_speech_zcr;
            let modulated_burst_above_floor =
                f.rms >= adaptive_floor * 2.4 && f.speech_ratio >= 0.45 && f.zcr <= 0.44;
            if clear_speech_band || modulated_burst_above_floor {
                active[i] = true;
            }
        }

        // Bridge very tiny 1-2 frame gaps (<= 20ms) inside voiced runs before filtering bursts
        if active.len() >= 4 {
            for i in 1..active.len() - 1 {
                if !active[i] && active[i - 1] && active[i + 1] {
                    active[i] = true;
                }
            }
        }

        // Collect contiguous active runs meeting minimum burst frame count
        let mut raw_ranges = Vec::new();
        let mut run_start: Option<usize> = None;
        for (i, &is_speech) in active.iter().enumerate() {
            match (run_start, is_speech) {
                (None, true) => run_start = Some(i),
                (Some(s), false) => {
                    if i - s >= self.min_burst_frames {
                        raw_ranges.push(TimeRangeMs::new(feats[s].start_ms, feats[i - 1].end_ms));
                    }
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = run_start {
            let len = feats.len() - s;
            if len >= self.min_burst_frames {
                raw_ranges.push(TimeRangeMs::new(
                    feats[s].start_ms,
                    feats[feats.len() - 1].end_ms,
                ));
            }
        }

        postprocess_vad_ranges(raw_ranges, total_ms)
    }
}

#[async_trait]
impl VadDetector for EnergyVadDetector {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        Ok(self.detect_sync(pcm_16k))
    }

    fn name(&self) -> &'static str {
        "energy_zcr_vad"
    }
}

fn zero_crossing_rate(frame: &[f32]) -> f32 {
    if frame.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    let mut prev = frame[0];
    for &cur in &frame[1..] {
        if (prev >= 0.0 && cur < 0.0) || (prev < 0.0 && cur >= 0.0) {
            crossings += 1;
        }
        prev = cur;
    }
    crossings as f32 / (frame.len() - 1) as f32
}

fn energy_sum(samples: &[f32]) -> f64 {
    samples
        .iter()
        .map(|&s| {
            let v = s as f64;
            v * v
        })
        .sum()
}
