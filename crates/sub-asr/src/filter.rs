use sub_types::AsrSegment;

pub const MAX_COMPRESSION_RATIO: f32 = 2.4;
pub const HIGH_NO_SPEECH_PROB_THRESHOLD: f32 = 0.85;
pub const LOW_ENERGY_NO_SPEECH_PROB_THRESHOLD: f32 = 0.65;
pub const LOW_ENERGY_RMS_THRESHOLD: f32 = 0.01;
pub const NEAR_SILENCE_RMS_THRESHOLD: f32 = 0.005;
pub const NEAR_SILENCE_NO_SPEECH_PROB_THRESHOLD: f32 = 0.5;
pub const VERY_LOW_SILENCE_RMS_THRESHOLD: f32 = 0.002;

const SILENCE_HALLUCINATION_ARTIFACTS: &[&str] = &[
    "ご視聴ありがとう",
    "視聴ありがとう",
    "ご清聴ありがとう",
    "チャンネル登録",
    "最後までご視聴",
    "おやすみなさい",
    "字幕は",
    "thanksforwatching",
    "thankyouforwatching",
    "pleasesubscribe",
    "likeandsubscribe",
    "subtitlesby",
    "translatedby",
    "amaraorg",
];

/// Post-ASR hallucination & repetition-loop guard.
///
/// Drops segments that exhibit:
/// - Empty/whitespace-only or pure-punctuation text
/// - Repetition loops (e.g. `>= 8` identical chars, `>= 5` consecutive 2-char repeats,
///   or any n-gram `>= 3` Unicode chars repeated `>= 4` consecutive times, including
///   punctuation/whitespace-separated repeats)
/// - `compression_ratio > 2.4`
/// - `no_speech_prob > 0.85` regardless of energy, or `no_speech_prob > 0.65` when `slice_rms < 0.01`
/// - Known Whisper silence-hallucination artifacts (e.g. `"ご視聴ありがとうございました"`)
///   on near-silent audio (`slice_rms < 0.005` with `no_speech_prob > 0.5`, or `slice_rms < 0.002`)
pub fn filter_hallucinations(segments: Vec<AsrSegment>, slice_rms: f32) -> Vec<AsrSegment> {
    segments
        .into_iter()
        .filter(|seg| !should_drop_segment(seg, slice_rms))
        .collect()
}

pub fn should_drop_segment(seg: &AsrSegment, slice_rms: f32) -> bool {
    let trimmed = seg.text.trim();
    if trimmed.is_empty() || !trimmed.chars().any(char::is_alphanumeric) {
        return true;
    }

    if let Some(cr) = seg.compression_ratio {
        if cr.is_finite() && cr > MAX_COMPRESSION_RATIO {
            return true;
        }
    }

    if let Some(nsp) = seg.no_speech_prob {
        if nsp.is_finite() {
            if nsp > HIGH_NO_SPEECH_PROB_THRESHOLD {
                return true;
            }
            if slice_rms < LOW_ENERGY_RMS_THRESHOLD && nsp > LOW_ENERGY_NO_SPEECH_PROB_THRESHOLD {
                return true;
            }
        }
    }

    if has_repetition_loop(trimmed) {
        return true;
    }

    let is_near_silence_artifact_window = (slice_rms < NEAR_SILENCE_RMS_THRESHOLD
        && seg
            .no_speech_prob
            .is_some_and(|p| p.is_finite() && p > NEAR_SILENCE_NO_SPEECH_PROB_THRESHOLD))
        || slice_rms < VERY_LOW_SILENCE_RMS_THRESHOLD;

    is_near_silence_artifact_window && is_known_silence_artifact(trimmed)
}

/// Detects Whisper repetition loops across raw characters and normalized alphanumeric characters.
pub fn has_repetition_loop(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    let raw_chars: Vec<char> = trimmed.chars().collect();
    if has_consecutive_ngram_repeat(&raw_chars) {
        return true;
    }

    let alnum_chars: Vec<char> = trimmed
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    has_consecutive_ngram_repeat(&alnum_chars)
}

fn has_consecutive_ngram_repeat(chars: &[char]) -> bool {
    let len = chars.len();
    if len < 8 {
        return false;
    }

    // 1. Single-character extreme run (>= 8 consecutive identical chars, e.g. "ええええええええ")
    let mut run = 1usize;
    for i in 1..len {
        if chars[i] == chars[i - 1] {
            run += 1;
            if run >= 8 {
                return true;
            }
        } else {
            run = 1;
        }
    }

    // 2. Two-character repeat (>= 5 consecutive repeats, e.g. "hahahahaha", "はははははははははは")
    if len >= 10 {
        for start in 0..=len - 10 {
            let pat = &chars[start..start + 2];
            if pat[0] == pat[1] {
                continue;
            }
            let mut count = 1usize;
            let mut pos = start + 2;
            while pos + 2 <= len && &chars[pos..pos + 2] == pat {
                count += 1;
                if count >= 5 {
                    return true;
                }
                pos += 2;
            }
        }
    }

    // 3. Any n-gram of >= 3 chars repeated >= 4 consecutive times
    let max_n = len / 4;
    for n in 3..=max_n {
        let needed = n * 4;
        for start in 0..=len - needed {
            let pat = &chars[start..start + n];
            let mut count = 1usize;
            let mut pos = start + n;
            while pos + n <= len && &chars[pos..pos + n] == pat {
                count += 1;
                if count >= 4 {
                    return true;
                }
                pos += n;
            }
        }
    }

    false
}

fn is_known_silence_artifact(text: &str) -> bool {
    let normalized: String = text
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();

    SILENCE_HALLUCINATION_ARTIFACTS
        .iter()
        .any(|artifact| normalized.contains(artifact))
}
