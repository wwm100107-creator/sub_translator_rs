use async_trait::async_trait;
use sub_types::{SubError, TimeRangeMs};

use crate::dsp::preprocess_speech_pcm;

pub const VAD_MERGE_GAP_MS: u64 = 350;
pub const VAD_PAD_MS: u64 = 150;
pub const VAD_MAX_SEGMENT_MS: u64 = 25_000;
pub const PCM_SAMPLE_RATE_HZ: u64 = 16_000;

/// Trait implemented by speech activity detectors operating on 16 kHz mono `f32` PCM.
#[async_trait]
pub trait VadDetector: Send + Sync {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError>;
    fn name(&self) -> &'static str;
}

/// Converts a 16 kHz PCM sample count into millisecond duration.
pub fn samples_to_duration_ms(sample_count: usize) -> u64 {
    ((sample_count as u128 * 1_000) / (PCM_SAMPLE_RATE_HZ as u128)) as u64
}

/// Post-processes raw VAD intervals:
/// 1. Drops empty/inverted segments and clamps to `[0, total_ms]`.
/// 2. Merges segments separated by `<= 350ms` silence gap.
/// 3. Pads `150ms` lead and `150ms` tail (clamped to `[0, total_ms]`) and merges overlaps.
/// 4. Splits any segment exceeding `25_000ms` (`25s`) cleanly into bounded segments.
/// 5. Returns `vec![]` when zero speech was detected.
pub fn postprocess_vad_ranges(raw: Vec<TimeRangeMs>, total_ms: u64) -> Vec<TimeRangeMs> {
    if total_ms == 0 || raw.is_empty() {
        return Vec::new();
    }

    let mut cleaned: Vec<TimeRangeMs> = raw
        .into_iter()
        .filter_map(|r| {
            let start_ms = r.start_ms.min(total_ms);
            let end_ms = r.end_ms.min(total_ms);
            (start_ms < end_ms).then_some(TimeRangeMs::new(start_ms, end_ms))
        })
        .collect();

    if cleaned.is_empty() {
        return Vec::new();
    }

    cleaned.sort_by_key(|r| (r.start_ms, r.end_ms));

    // Step 1: merge segments within 350ms gap
    let mut merged_gap = Vec::with_capacity(cleaned.len());
    let mut cur = cleaned[0];
    for next in cleaned.into_iter().skip(1) {
        if next.start_ms <= cur.end_ms.saturating_add(VAD_MERGE_GAP_MS) {
            cur.end_ms = cur.end_ms.max(next.end_ms);
        } else {
            merged_gap.push(cur);
            cur = next;
        }
    }
    merged_gap.push(cur);

    // Step 2: pad 150ms lead & 150ms tail (clamped to [0, total_ms]) and merge overlaps
    let padded: Vec<TimeRangeMs> = merged_gap
        .into_iter()
        .map(|r| {
            TimeRangeMs::new(
                r.start_ms.saturating_sub(VAD_PAD_MS),
                r.end_ms.saturating_add(VAD_PAD_MS).min(total_ms),
            )
        })
        .collect();
    let merged_padded = TimeRangeMs::merge_ranges(&padded);

    // Step 3: split segments longer than 25_000ms cleanly
    let mut final_ranges = Vec::with_capacity(merged_padded.len());
    for seg in merged_padded {
        if seg.duration_ms() <= VAD_MAX_SEGMENT_MS {
            final_ranges.push(seg);
        } else {
            let mut s = seg.start_ms;
            while s < seg.end_ms {
                let e = s.saturating_add(VAD_MAX_SEGMENT_MS).min(seg.end_ms);
                if e > s {
                    final_ranges.push(TimeRangeMs::new(s, e));
                }
                s = e;
            }
        }
    }

    final_ranges
}

/// Runs speech-band DSP isolation followed by `VadDetector::detect_speech`, returning both
/// the cleaned 16 kHz PCM and post-processed speech `TimeRangeMs` segments.
pub async fn isolate_and_detect_speech(
    detector: &dyn VadDetector,
    raw_pcm_16k: &[f32],
) -> Result<(Vec<f32>, Vec<TimeRangeMs>), SubError> {
    if raw_pcm_16k.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let clean_pcm = preprocess_speech_pcm(raw_pcm_16k);
    let ranges = detector.detect_speech(&clean_pcm).await?;
    Ok((clean_pcm, ranges))
}
