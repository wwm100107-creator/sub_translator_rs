use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use sub_asr::AsrEngine;
use sub_audio::VadDetector;
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_device::DeviceManager;
use sub_scheduler::{AudioWindowExtractor, LookaheadScheduler, DEFAULT_EVENT_CHANNEL_CAPACITY};
use sub_translate::{
    build_subtitle_cues, MovieContextAnalysis, TranslateRequest, TranslateResponse, Translator,
};
use sub_types::{
    canonical_tier_warning, AsrSegment, DevicePreference, FullMoviePhase, FullMovieStartRequest,
    GlossaryEntry, MediaInfo, MediaSourceType, SubError, SyncRequest, TimeRangeMs, TranslationTier,
};
use tokio::sync::broadcast;

struct SyntheticExtractor;

#[async_trait]
impl AudioWindowExtractor for SyntheticExtractor {
    async fn extract_pcm_16k(
        &self,
        _media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        let dur_ms = end_ms.saturating_sub(start_ms).min(70_000);
        let samples = ((dur_ms * 16) as usize).max(160);
        Ok(vec![0.15_f32; samples])
    }
}

struct SyntheticVad;

#[async_trait]
impl VadDetector for SyntheticVad {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        let dur_ms = (pcm_16k.len() as u64) / 16;
        if dur_ms < 500 {
            return Ok(Vec::new());
        }
        Ok(vec![TimeRangeMs::new(0, dur_ms)])
    }

    fn name(&self) -> &'static str {
        "synthetic_vad"
    }
}

struct SyntheticAsr;

#[async_trait]
impl AsrEngine for SyntheticAsr {
    async fn transcribe_chunk(
        &self,
        _pcm_16k: &[f32],
        _speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        let mut segs = Vec::new();
        // Emit 2 Japanese sentences per 60s window
        for i in 0..2_u64 {
            let start = chunk_offset_ms + 5_000 + i * 25_000;
            let end = start + 4_000;
            segs.push(AsrSegment {
                start_ms: start,
                end_ms: end,
                language: language.to_string(),
                text: format!("おはようございます。第{}話のセリフです。", (start / 1000)),
                avg_logprob: Some(-0.2),
                no_speech_prob: Some(0.01),
                compression_ratio: Some(1.1),
            });
        }
        Ok(segs)
    }

    fn model_id(&self) -> &str {
        "synthetic-asr"
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

struct ContextAwareMockTranslator {
    analyze_calls: AtomicUsize,
    translate_calls: AtomicUsize,
    saw_auto_glossary: AtomicUsize,
}

impl ContextAwareMockTranslator {
    fn new() -> Self {
        Self {
            analyze_calls: AtomicUsize::new(0),
            translate_calls: AtomicUsize::new(0),
            saw_auto_glossary: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl Translator for ContextAwareMockTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        self.translate_calls.fetch_add(1, Ordering::SeqCst);
        if req.glossary.iter().any(|g| g.source_term == "先輩") {
            self.saw_auto_glossary.fetch_add(1, Ordering::SeqCst);
        }
        let warning = canonical_tier_warning(TranslationTier::LocalGguf);
        let translations: Vec<String> = req
            .cues
            .iter()
            .map(|seg| format!("Bản dịch tự nhiên cho mốc {}s.", seg.start_ms / 1000))
            .collect();
        let cues = build_subtitle_cues(
            &req.media_id,
            &req.source_lang,
            TranslationTier::LocalGguf,
            &warning,
            &req.cues,
            translations,
        );
        Ok(TranslateResponse {
            cues,
            warning,
            model_id: "mock-gguf".to_string(),
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::LocalGguf
    }

    fn model_id(&self, _cfg: &sub_types::TierConfig) -> String {
        "mock-gguf".to_string()
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }

    async fn analyze_movie_context(
        &self,
        _segments: &[AsrSegment],
        _source_lang: &str,
        _tier_config: &sub_types::TierConfig,
    ) -> Result<MovieContextAnalysis, SubError> {
        self.analyze_calls.fetch_add(1, Ordering::SeqCst);
        Ok(MovieContextAnalysis {
            summary: "Bối cảnh nhà nghỉ ấm áp; xưng hô anh–em tự nhiên.".to_string(),
            glossary: vec![GlossaryEntry {
                speaker: Some("Nữ chính".to_string()),
                source_term: "先輩".to_string(),
                target_pronoun_or_term: "anh".to_string(),
                relationship_note: Some("thân mật".to_string()),
            }],
        })
    }
}

#[tokio::test]
async fn full_movie_two_phase_completes_and_enables_zero_latency_seeks() {
    let config = Arc::new(AppConfig {
        device: DevicePreference::Cpu,
        ..AppConfig::default()
    });
    let device_manager = DeviceManager::new(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory sqlite"));
    let media_id = "full_movie_demo_3m".to_string();
    cache
        .upsert_media(&MediaInfo {
            media_id: media_id.clone(),
            source_type: MediaSourceType::LocalPath,
            source_uri: "synthetic.mp4".to_string(),
            title: Some("Full Movie Demo".to_string()),
            duration_ms: Some(180_000),
            stream_url: "/api/v1/media/full_movie_demo_3m/stream".to_string(),
            is_hls: false,
        })
        .expect("register media");

    let translator = Arc::new(ContextAwareMockTranslator::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);
    let scheduler = LookaheadScheduler::with_extractor(
        config,
        device_manager,
        cache,
        Arc::new(SyntheticVad),
        Arc::new(SyntheticAsr),
        Arc::clone(&translator) as Arc<dyn Translator>,
        Arc::new(SyntheticExtractor),
        tx,
    );

    let initial = scheduler
        .start_full_movie(FullMovieStartRequest {
            media_id: media_id.clone(),
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: Some("default".to_string()),
            tier_config: None,
        })
        .await
        .expect("start full movie");
    assert!(initial.active);

    // Wait for completion (synthetic 3-minute film finishes in < 1s)
    let mut final_status = initial;
    for _ in 0..80 {
        tokio::time::sleep(Duration::from_millis(25)).await;
        final_status = scheduler
            .full_movie_status(&media_id)
            .await
            .expect("status");
        if final_status.phase == FullMoviePhase::Completed {
            break;
        }
    }

    assert_eq!(final_status.phase, FullMoviePhase::Completed);
    assert!(!final_status.active);
    assert_eq!(final_status.percent_complete, 100);
    assert_eq!(final_status.asr_done_ms, 180_000);
    assert_eq!(final_status.translated_done_ms, 180_000);
    assert!(final_status.translated_segments >= 4);
    assert!(final_status
        .auto_context_summary
        .as_deref()
        .is_some_and(|s| s.contains("anh–em")));
    assert_eq!(translator.analyze_calls.load(Ordering::SeqCst), 1);
    assert!(translator.saw_auto_glossary.load(Ordering::SeqCst) >= 1);

    let translate_count_before_seeks = translator.translate_calls.load(Ordering::SeqCst);

    // Seeking ANYWHERE (0s, 75s, 145s — including silence gaps!) must hit SQLite cache with 0 scheduled jobs!
    for pos in [0_u64, 75_000, 145_000] {
        let sync = scheduler
            .sync_playback(SyncRequest {
                media_id: media_id.clone(),
                position_ms: pos,
                language: "ja".to_string(),
                tier: TranslationTier::LocalGguf,
                glossary_id: Some("default".to_string()),
                tier_config: None,
            })
            .await
            .expect("cached seek");
        assert!(sync.cache_hit, "expected instant cache_hit at {pos}ms");
        assert_eq!(sync.scheduled_jobs, 0, "expected 0 new jobs at {pos}ms");
    }
    assert_eq!(
        translator.translate_calls.load(Ordering::SeqCst),
        translate_count_before_seeks,
        "seeks after 100% full-movie completion must never invoke translator again"
    );

    scheduler.shutdown().await;
}
