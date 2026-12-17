use async_trait::async_trait;
use sub_audio::{frame_rms, PCM_SAMPLE_RATE_HZ};
use sub_types::{AsrSegment, SubError, TimeRangeMs};

use crate::filter::filter_hallucinations;

/// Minimum RMS energy required for a VAD speech slice to be sent to an ASR engine.
/// Pure-zero / numerically silent slices below this threshold are skipped cleanly.
pub const ZERO_ENERGY_RMS_THRESHOLD: f32 = 1e-6;

/// Trait implemented by all ASR engines (`FasterWhisperWorkerAdapter`, `WhisperCppAdapter`, `MockAsrAdapter`).
#[async_trait]
pub trait AsrEngine: Send + Sync {
    async fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError>;

    fn model_id(&self) -> &str;

    async fn warmup(&self) -> Result<(), SubError>;
}

/// A non-empty, non-zero-energy 16 kHz mono PCM slice extracted from a VAD `TimeRangeMs`.
#[derive(Debug, Clone, Copy)]
pub struct SpeechSlice<'a> {
    pub range: TimeRangeMs,
    pub pcm: &'a [f32],
    pub rms: f32,
}

/// Safely slices `pcm_16k` according to VAD `speech_ranges`, clamping bounds to `pcm_16k.len()`
/// and skipping empty or zero-energy slices.
pub fn slice_vad_speech_ranges<'a>(
    pcm_16k: &'a [f32],
    speech_ranges: &[TimeRangeMs],
) -> Vec<SpeechSlice<'a>> {
    if pcm_16k.is_empty() || speech_ranges.is_empty() {
        return Vec::new();
    }

    let total_samples = pcm_16k.len() as u128;
    let total_ms = ((total_samples * 1_000) / PCM_SAMPLE_RATE_HZ as u128) as u64;

    let mut sorted = speech_ranges.to_vec();
    sorted.sort_by_key(|r| (r.start_ms, r.end_ms));

    let mut slices = Vec::with_capacity(sorted.len());
    for range in sorted {
        if range.is_empty() {
            continue;
        }
        let start_idx = ((range.start_ms as u128 * PCM_SAMPLE_RATE_HZ as u128) / 1_000)
            .min(total_samples) as usize;
        let end_idx = ((range.end_ms as u128 * PCM_SAMPLE_RATE_HZ as u128) / 1_000)
            .min(total_samples) as usize;
        if start_idx >= end_idx {
            continue;
        }

        let pcm = &pcm_16k[start_idx..end_idx];
        let rms = frame_rms(pcm);
        if !rms.is_finite() || rms < ZERO_ENERGY_RMS_THRESHOLD {
            continue;
        }

        let clamped_range =
            TimeRangeMs::new(range.start_ms.min(total_ms), range.end_ms.min(total_ms));
        if clamped_range.is_empty() {
            continue;
        }

        slices.push(SpeechSlice {
            range: clamped_range,
            pcm,
            rms,
        });
    }

    slices
}

/// Filters slice-local ASR segments for hallucinations and aligns timestamps to
/// `chunk_offset_ms + range.start_ms + local_ms`.
pub fn align_and_filter_segments(
    local_segments: Vec<AsrSegment>,
    range: TimeRangeMs,
    chunk_offset_ms: u64,
    slice_rms: f32,
) -> Vec<AsrSegment> {
    let filtered = filter_hallucinations(local_segments, slice_rms);
    let slice_dur_ms = range.duration_ms();
    let base_offset_ms = chunk_offset_ms.saturating_add(range.start_ms);

    filtered
        .into_iter()
        .map(|mut seg| {
            let local_start = seg.start_ms.min(slice_dur_ms);
            let local_end = seg.end_ms.min(slice_dur_ms).max(local_start);
            seg.start_ms = base_offset_ms.saturating_add(local_start);
            seg.end_ms = base_offset_ms.saturating_add(local_end);
            seg.text = seg.text.trim().to_string();
            seg
        })
        .collect()
}
