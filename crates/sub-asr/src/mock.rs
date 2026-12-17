use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use sub_types::{AsrSegment, SubError, TimeRangeMs};

use crate::engine::{align_and_filter_segments, slice_vad_speech_ranges, AsrEngine};

/// Deterministic in-memory `AsrEngine` for fast scheduler and pipeline unit tests.
pub struct MockAsrAdapter {
    model_id: String,
    default_language: String,
    responses: Mutex<VecDeque<Result<Vec<AsrSegment>, SubError>>>,
    call_count: AtomicUsize,
    warmup_count: AtomicUsize,
    fail_warmup: AtomicBool,
}

impl MockAsrAdapter {
    pub fn new(model_id: impl Into<String>, default_language: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            default_language: default_language.into(),
            responses: Mutex::new(VecDeque::new()),
            call_count: AtomicUsize::new(0),
            warmup_count: AtomicUsize::new(0),
            fail_warmup: AtomicBool::new(false),
        }
    }

    pub fn push_response(&self, resp: Result<Vec<AsrSegment>, SubError>) {
        self.responses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(resp);
    }

    pub fn set_fail_warmup(&self, fail: bool) {
        self.fail_warmup.store(fail, Ordering::Relaxed);
    }

    pub fn call_count(&self) -> usize {
        self.call_count.load(Ordering::Relaxed)
    }

    pub fn warmup_count(&self) -> usize {
        self.warmup_count.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl AsrEngine for MockAsrAdapter {
    async fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        // Strict VAD-gated short-circuit: never invoke ASR when speech_ranges is empty.
        if speech_ranges.is_empty() {
            return Ok(Vec::new());
        }

        let slices = slice_vad_speech_ranges(pcm_16k, speech_ranges);
        if slices.is_empty() {
            return Ok(Vec::new());
        }

        let resolved_lang = if language.trim().is_empty() || language.eq_ignore_ascii_case("auto") {
            self.default_language.clone()
        } else {
            language.trim().to_string()
        };

        let mut all_segments = Vec::new();
        for slice in slices {
            self.call_count.fetch_add(1, Ordering::Relaxed);
            let queued = {
                let mut guard = self.responses.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop_front()
            };

            let local_segments = match queued {
                Some(Ok(segs)) => segs,
                Some(Err(err)) => return Err(err),
                None => vec![AsrSegment {
                    start_ms: 0,
                    end_ms: slice.range.duration_ms(),
                    language: resolved_lang.clone(),
                    text: match resolved_lang.as_str() {
                        "ja" => "こんにちは、テスト音声です。".to_string(),
                        _ => "Hello, this is a test subtitle segment.".to_string(),
                    },
                    avg_logprob: Some(-0.2),
                    no_speech_prob: Some(0.05),
                    compression_ratio: Some(1.1),
                }],
            };

            all_segments.extend(align_and_filter_segments(
                local_segments,
                slice.range,
                chunk_offset_ms,
                slice.rms,
            ));
        }

        all_segments.sort_by_key(|s| (s.start_ms, s.end_ms));
        Ok(all_segments)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn warmup(&self) -> Result<(), SubError> {
        self.warmup_count.fetch_add(1, Ordering::Relaxed);
        if self.fail_warmup.load(Ordering::Relaxed) {
            return Err(SubError::unavailable(
                "MOCK_ASR_WARMUP_FAILED",
                "mock ASR warmup configured to fail",
                true,
            ));
        }
        Ok(())
    }
}
