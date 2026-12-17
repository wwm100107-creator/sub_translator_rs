use std::f64::consts::{FRAC_1_SQRT_2, PI};

pub const TARGET_SAMPLE_RATE_HZ: f64 = 16_000.0;
pub const SPEECH_HPF_CUTOFF_HZ: f64 = 85.0;
pub const SPEECH_LPF_CUTOFF_HZ: f64 = 7_600.0;
pub const MAX_SAFE_PEAK: f32 = 0.98;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn from_raw(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub(crate) fn butterworth_highpass(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);

        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self::from_raw(b0, b1, b2, a0, a1, a2)
    }

    pub(crate) fn butterworth_lowpass(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self::from_raw(b0, b1, b2, a0, a1, a2)
    }

    pub(crate) fn peaking_eq(sample_rate_hz: f64, center_hz: f64, q: f64, gain_db: f64) -> Self {
        let a = 10_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * center_hz / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        Self::from_raw(b0, b1, b2, a0, a1, a2)
    }

    #[inline]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Computes root-mean-square energy of a PCM slice, treating non-finite samples as `0.0`.
/// Returns `0.0` for empty slices.
pub fn frame_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for &sample in pcm {
        if sample.is_finite() {
            let s = sample as f64;
            sum_sq += s * s;
        }
    }
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

/// Pure-Rust speech-band DSP isolation pipeline for 16 kHz mono PCM:
/// 1. Sanitizes `NaN`/`Inf` samples and short-circuits empty/silent inputs.
/// 2. 85 Hz 2nd-order Butterworth high-pass filter (removes DC offset & low rumble).
/// 3. 7600 Hz 2nd-order Butterworth low-pass filter (removes ultrasonic / near-Nyquist hiss).
/// 4. Lightweight 300–3400 Hz vocal-presence emphasis (peaking EQ centered at 1350 Hz, +3.5 dB).
/// 5. Soft noise-floor downward expander (10 ms frames below -58 dBFS).
/// 6. Safe RMS normalization (without amplifying stopband-attenuated noise) and peak limiting
///    strictly within `[-0.98, 0.98]`.
pub fn preprocess_speech_pcm(raw_pcm_16k: &[f32]) -> Vec<f32> {
    if raw_pcm_16k.is_empty() {
        return Vec::new();
    }

    let mut sanitized = Vec::with_capacity(raw_pcm_16k.len());
    let mut pre_peak = 0.0_f32;
    let mut pre_sum_sq = 0.0_f64;

    for &sample in raw_pcm_16k {
        let s = if sample.is_finite() { sample } else { 0.0 };
        let abs = s.abs();
        if abs > pre_peak {
            pre_peak = abs;
        }
        pre_sum_sq += (s as f64) * (s as f64);
        sanitized.push(s);
    }

    if pre_peak < 1e-7 {
        return vec![0.0; raw_pcm_16k.len()];
    }
    let pre_rms = (pre_sum_sq / sanitized.len() as f64).sqrt() as f32;

    let mut hpf = Biquad::butterworth_highpass(TARGET_SAMPLE_RATE_HZ, SPEECH_HPF_CUTOFF_HZ);
    let mut lpf = Biquad::butterworth_lowpass(TARGET_SAMPLE_RATE_HZ, SPEECH_LPF_CUTOFF_HZ);
    let mut presence = Biquad::peaking_eq(TARGET_SAMPLE_RATE_HZ, 1_350.0, 0.70, 3.5);

    let mut filtered = Vec::with_capacity(sanitized.len());
    for &sample in &sanitized {
        let y = presence.process(lpf.process(hpf.process(sample as f64)));
        filtered.push(if y.is_finite() { y as f32 } else { 0.0 });
    }

    apply_soft_noise_gate(&mut filtered, 160, 0.0012);

    let post_rms = frame_rms(&filtered);
    let post_peak = filtered
        .iter()
        .copied()
        .fold(0.0_f32, |acc, s| acc.max(s.abs()));

    if post_peak < 1e-7 {
        return vec![0.0; raw_pcm_16k.len()];
    }

    // Only apply upward RMS boost when the signal actually survived the speech-band passband
    // (prevents boosting attenuated sub-85 Hz rumble or >7600 Hz hiss back up).
    let target_rms = 0.14_f32;
    let max_boost = 6.0_f32;
    let mut gain = if post_rms > 1e-4 && post_rms >= pre_rms * 0.25 && post_rms < target_rms {
        (target_rms / post_rms).min(max_boost)
    } else {
        1.0
    };

    if post_peak * gain > MAX_SAFE_PEAK {
        gain = MAX_SAFE_PEAK / post_peak;
    }

    for sample in &mut filtered {
        let scaled = *sample * gain;
        *sample = if scaled.is_finite() {
            scaled.clamp(-MAX_SAFE_PEAK, MAX_SAFE_PEAK)
        } else {
            0.0
        };
    }

    filtered
}

fn apply_soft_noise_gate(pcm: &mut [f32], frame_len: usize, threshold_rms: f32) {
    if pcm.is_empty() || frame_len == 0 || threshold_rms <= 0.0 {
        return;
    }

    let mut env = 1.0_f32;
    for chunk in pcm.chunks_mut(frame_len) {
        let rms = frame_rms(chunk);
        let target_gain = if rms >= threshold_rms {
            1.0
        } else {
            let ratio = (rms / threshold_rms).clamp(0.0, 1.0);
            // Smooth quadratic soft downward expander down to 0.15x floor
            0.15 + 0.85 * ratio * ratio
        };

        for sample in chunk.iter_mut() {
            let alpha = if target_gain > env { 0.25 } else { 0.08 };
            env += alpha * (target_gain - env);
            *sample *= env;
        }
    }
}
