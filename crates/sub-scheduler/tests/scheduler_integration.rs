use std::collections::HashSet;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use sub_asr::{AsrEngine, MockAsrAdapter};
use sub_audio::{EnergyVadDetector, VadDetector};
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_device::{DeviceManager, DeviceProbeBackend, EngineKind, HardwareProbeReport};
use sub_media::compute_file_media_id;
use sub_scheduler::{
    clamp_end_ms, cue_midpoint_in_range, plan_tier_a_range, plan_tier_b_chunks,
    AudioWindowExtractor, JobPriority, LookaheadScheduler, PriorityGate,
    DEFAULT_EVENT_CHANNEL_CAPACITY,
};
use sub_translate::{MockTranslator, TranslateRequest, TranslateResponse, Translator};
use sub_types::{
    canonical_tier_warning, AsrSegment, DevicePreference, GlossaryDocument, GlossaryEntry,
    MediaInfo, MediaSourceType, SchedulerEvent, SubError, SubtitleCue, SyncRequest, TierConfig,
    TimeRangeMs, TraditionalMtProvider, TranslationTier, UserLlmProvider,
};
use tokio::sync::{broadcast, Notify};
use tokio_util::sync::CancellationToken;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_scheduler_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct CpuOnlyProbeBackend;

impl DeviceProbeBackend for CpuOnlyProbeBackend {
    fn probe(&self, _runtime_dir: &Path) -> HardwareProbeReport {
        HardwareProbeReport::default()
    }
}

fn make_cpu_device_manager(config: &AppConfig) -> DeviceManager {
    DeviceManager::with_backend(config, Arc::new(CpuOnlyProbeBackend))
}

fn make_modulated_speech_pcm(duration_ms: u64) -> Vec<f32> {
    let total_samples = ((duration_ms as usize) * 16_000) / 1000;
    let mut pcm = vec![0.0_f32; total_samples];
    // Place periodic 2-second speech-like bursts every 4 seconds (0.5s..2.5s, 4.5s..6.5s, ...)
    for (idx, sample) in pcm.iter_mut().enumerate() {
        let ms = (idx * 1000) / 16_000;
        let phase_ms = ms % 4_000;
        if (500..2_500).contains(&phase_ms) {
            let t = idx as f32 / 16_000.0;
            let env = 0.5 * (1.0 - (2.0 * PI * 3.5 * t).cos());
            let formants = 0.55 * (2.0 * PI * 420.0 * t).sin()
                + 0.30 * (2.0 * PI * 1_150.0 * t).sin()
                + 0.15 * (2.0 * PI * 2_100.0 * t).sin();
            *sample = 0.35 * env * formants;
        }
    }
    pcm
}

struct SyntheticAudioExtractor {
    calls: AtomicUsize,
}

impl SyntheticAudioExtractor {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl AudioWindowExtractor for SyntheticAudioExtractor {
    async fn extract_pcm_16k(
        &self,
        media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let clamped_end = match media.duration_ms {
            Some(d) if d > 0 => end_ms.min(d),
            _ => end_ms,
        };
        if start_ms >= clamped_end {
            return Ok(Vec::new());
        }
        Ok(make_modulated_speech_pcm(clamped_end - start_ms))
    }
}

fn register_test_media(
    cache: &SubtitleCache,
    media_id: &str,
    duration_ms: Option<u64>,
    is_hls: bool,
) {
    let info = MediaInfo {
        media_id: media_id.to_string(),
        source_type: if is_hls {
            MediaSourceType::HlsUrl
        } else {
            MediaSourceType::LocalPath
        },
        source_uri: if is_hls {
            format!("https://example.com/{media_id}/master.m3u8")
        } else {
            format!("C:\\videos\\{media_id}.mp4")
        },
        title: Some(format!("Test {media_id}")),
        duration_ms,
        stream_url: format!("/api/v1/media/{media_id}/stream"),
        is_hls,
    };
    cache.upsert_media(&info).expect("upsert test media");
}

async fn wait_for_background_idle(
    scheduler: &LookaheadScheduler,
    media_id: &str,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        if scheduler.active_background_jobs(media_id).await == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for Tier B background jobs on {media_id}"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

#[tokio::test]
async fn priority_gate_orders_high_ahead_of_background_and_cancels_cleanly() {
    let gate = PriorityGate::new();
    let token = CancellationToken::new();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    // Hold initial slot so all subsequent waiters queue up
    let initial_permit = gate
        .acquire(JobPriority::High, &token)
        .await
        .expect("initial");

    let mut handles = Vec::new();
    for i in 0..3 {
        let g = Arc::clone(&gate);
        let t = token.clone();
        let ord = Arc::clone(&order);
        handles.push(tokio::spawn(async move {
            let _p = g.acquire(JobPriority::Background, &t).await.unwrap();
            ord.lock().unwrap().push(match i {
                0 => "bg0",
                1 => "bg1",
                _ => "bg2",
            });
        }));
    }

    // Wait briefly so background waiters register before high waiters
    tokio::time::sleep(Duration::from_millis(20)).await;

    let cancelled_high_token = CancellationToken::new();
    let g_cancel = Arc::clone(&gate);
    let t_cancel = cancelled_high_token.clone();
    let cancelled_high =
        tokio::spawn(async move { g_cancel.acquire(JobPriority::High, &t_cancel).await });

    for i in 0..2 {
        let g = Arc::clone(&gate);
        let t = token.clone();
        let ord = Arc::clone(&order);
        handles.push(tokio::spawn(async move {
            let _p = g.acquire(JobPriority::High, &t).await.unwrap();
            ord.lock()
                .unwrap()
                .push(if i == 0 { "high0" } else { "high1" });
        }));
    }

    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(gate.has_high_waiters());

    // Cancel one high waiter before releasing initial permit; remaining high waiters still preempt bg
    cancelled_high_token.cancel();
    assert!(cancelled_high.await.unwrap().is_none());

    drop(initial_permit);
    for h in handles {
        h.await.unwrap();
    }

    let recorded = order.lock().unwrap().clone();
    assert_eq!(recorded.len(), 5);
    assert!(recorded[0].starts_with("high"));
    assert!(recorded[1].starts_with("high"));
    assert!(recorded[2].starts_with("bg"));
    assert!(recorded[3].starts_with("bg"));
    assert!(recorded[4].starts_with("bg"));
}

#[tokio::test]
async fn tier_a_priority_and_tier_b_three_minute_lookahead_and_zero_call_cache_hit() {
    let config = Arc::new(AppConfig {
        device: DevicePreference::Cpu,
        ..AppConfig::default()
    });
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-mock",
    ));
    let extractor = Arc::new(SyntheticAudioExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm.clone(),
        Arc::clone(&cache),
        vad,
        asr.clone(),
        translator.clone(),
        extractor.clone(),
        tx,
    );

    let mut rx = scheduler.subscribe();
    scheduler.warmup().await.expect("scheduler warmup");
    assert!(dm.is_warmed_up());
    assert!(dm.engine_health(EngineKind::Vad).ready);
    assert_eq!(asr.warmup_count(), 1);

    // 250-second media (> 4 minutes)
    register_test_media(&cache, "vid_4m", Some(250_000), false);

    let resp = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_4m".to_string(),
            position_ms: 10_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync playback at T=10s");

    assert_eq!(resp.media_id, "vid_4m");
    assert_eq!(resp.position_ms, 10_000);
    assert_eq!(resp.duration_ms, Some(250_000));
    assert!(!resp.cache_hit);
    assert!(resp.scheduled_jobs >= 2, "Tier A + Tier B jobs scheduled");
    assert_eq!(resp.tier_warning.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
    assert!(!resp.cues.is_empty(), "Tier A must return cues immediately");
    assert!(
        resp.cues
            .iter()
            .all(|c| c.start_ms < 30_000 && c.end_ms > 10_000),
        "Tier A cues must belong to [10s, 30s)"
    );

    // Wait for Tier B background lookahead to fill through T+180s = 190_000ms
    wait_for_background_idle(&scheduler, "vid_4m", Duration::from_secs(10)).await;

    let cov = cache
        .get_coverage_async(
            "vid_4m".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::qwen3-4b-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("coverage");
    assert_eq!(
        cov,
        vec![TimeRangeMs::new(10_000, 190_000)],
        "Tier A + Tier B must cover full [T, T+180s)"
    );

    // Verify event ordering: TierWarningEmitted + high WindowProgress before background completed
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let first_high_done = events.iter().position(|e| {
        matches!(
            e,
            SchedulerEvent::WindowProgress { priority, status, .. }
                if priority == "high" && status == "completed"
        )
    });
    let first_bg_done = events.iter().position(|e| {
        matches!(
            e,
            SchedulerEvent::WindowProgress { priority, status, .. }
                if priority == "background" && status == "completed"
        )
    });
    assert!(first_high_done.is_some());
    assert!(first_bg_done.is_some());
    assert!(first_high_done.unwrap() < first_bg_done.unwrap());
    assert!(events
        .iter()
        .any(|e| matches!(e, SchedulerEvent::TierWarningEmitted { .. })));
    assert!(events
        .iter()
        .any(|e| matches!(e, SchedulerEvent::CueReady { .. })));

    // Re-seek to T=10_000 -> 100% cache hit, ZERO new ASR / Translator / Extractor calls!
    let asr_before = asr.call_count();
    let trans_before = translator.call_count();
    let ext_before = extractor.call_count();

    let reseek_10 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_4m".to_string(),
            position_ms: 10_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=10s");
    assert!(reseek_10.cache_hit);
    assert_eq!(reseek_10.scheduled_jobs, 0);
    assert_eq!(reseek_10.cues, resp.cues);
    assert_eq!(asr.call_count(), asr_before);
    assert_eq!(translator.call_count(), trans_before);
    assert_eq!(extractor.call_count(), ext_before);

    // Re-seek to cached T=60_000 on vid_180s (fully cached [0, 180_000)):
    register_test_media(&cache, "vid_180s", Some(180_000), false);
    scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_180s".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync vid_180s at T=0");
    wait_for_background_idle(&scheduler, "vid_180s", Duration::from_secs(10)).await;

    let asr_180_before = asr.call_count();
    let trans_180_before = translator.call_count();
    let ext_180_before = extractor.call_count();

    let reseek_60 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_180s".to_string(),
            position_ms: 60_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=60s");
    assert!(reseek_60.cache_hit);
    assert_eq!(reseek_60.scheduled_jobs, 0);
    assert!(!reseek_60.cues.is_empty());
    assert_eq!(asr.call_count(), asr_180_before);
    assert_eq!(translator.call_count(), trans_180_before);
    assert_eq!(extractor.call_count(), ext_180_before);

    scheduler.shutdown().await;
}

#[tokio::test]
async fn unknown_hls_duration_none_does_not_collapse_windows() {
    assert_eq!(clamp_end_ms(25_000, None), 25_000);
    assert_eq!(clamp_end_ms(25_000, Some(0)), 25_000);
    assert_eq!(clamp_end_ms(25_000, Some(15_000)), 15_000);

    assert_eq!(
        plan_tier_a_range(5_000, None),
        Some(TimeRangeMs::new(5_000, 25_000))
    );
    assert_eq!(
        plan_tier_b_chunks(5_000, None),
        vec![
            TimeRangeMs::new(25_000, 55_000),
            TimeRangeMs::new(55_000, 85_000),
            TimeRangeMs::new(85_000, 115_000),
            TimeRangeMs::new(115_000, 145_000),
            TimeRangeMs::new(145_000, 175_000),
            TimeRangeMs::new(175_000, 185_000),
        ]
    );

    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-mock",
    ));
    let extractor = Arc::new(SyntheticAudioExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        extractor,
        tx,
    );

    register_test_media(&cache, "hls_live", None, true);

    let resp = scheduler
        .sync_playback(SyncRequest {
            media_id: "hls_live".to_string(),
            position_ms: 5_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("live HLS sync");

    assert_eq!(resp.duration_ms, None);
    assert!(!resp.cues.is_empty());

    wait_for_background_idle(&scheduler, "hls_live", Duration::from_secs(10)).await;

    let cov = cache
        .get_coverage_async(
            "hls_live".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::qwen3-4b-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("coverage");
    assert_eq!(cov, vec![TimeRangeMs::new(5_000, 185_000)]);

    scheduler.shutdown().await;
}

struct OverlapBoundaryAsr;

#[async_trait]
impl AsrEngine for OverlapBoundaryAsr {
    async fn transcribe_chunk(
        &self,
        _pcm_16k: &[f32],
        _speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        let mut segs = Vec::new();
        let window_end = chunk_offset_ms + 35_000;
        // Emit two segments in the 5s overlap zone around 50_000ms whenever the window covers them:
        // 1) [48_000, 49_800) -> midpoint 48_900 (< 50_000, owned by Chunk 0 [20_000, 50_000))
        if chunk_offset_ms <= 48_000 && window_end >= 49_800 {
            segs.push(AsrSegment {
                start_ms: 48_000,
                end_ms: 49_800,
                language: language.to_string(),
                text: "境界前のセリフ。".to_string(),
                avg_logprob: Some(-0.1),
                no_speech_prob: Some(0.02),
                compression_ratio: Some(1.0),
            });
        }
        // 2) [49_200, 51_200) -> midpoint 50_200 (>= 50_000, owned by Chunk 1 [50_000, 80_000))
        if chunk_offset_ms <= 49_200 && window_end >= 51_200 {
            segs.push(AsrSegment {
                start_ms: 49_200,
                end_ms: 51_200,
                language: language.to_string(),
                text: "境界をまたぐセリフ。".to_string(),
                avg_logprob: Some(-0.1),
                no_speech_prob: Some(0.02),
                compression_ratio: Some(1.0),
            });
        }
        // 3) Regular segment inside Tier A [0, 20_000)
        if chunk_offset_ms == 0 {
            segs.push(AsrSegment {
                start_ms: 1_000,
                end_ms: 3_000,
                language: language.to_string(),
                text: "最初のセリフ。".to_string(),
                avg_logprob: Some(-0.1),
                no_speech_prob: Some(0.02),
                compression_ratio: Some(1.0),
            });
        }
        Ok(segs)
    }

    fn model_id(&self) -> &str {
        "overlap-asr"
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

#[tokio::test]
async fn overlap_deduplication_across_35s_tier_b_chunks() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr: Arc<dyn AsrEngine> = Arc::new(OverlapBoundaryAsr);
    let translator: Arc<dyn Translator> = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-mock",
    ));
    let extractor = Arc::new(SyntheticAudioExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        extractor,
        tx,
    );

    register_test_media(&cache, "vid_overlap", Some(180_000), false);

    scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_overlap".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync overlap");

    wait_for_background_idle(&scheduler, "vid_overlap", Duration::from_secs(10)).await;

    let cues = cache
        .query_cues_async(
            "vid_overlap".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            180_000,
        )
        .await
        .expect("query cues");

    // Must contain exactly 3 unique cues — zero duplicates in the [47_500, 52_500) overlap zone!
    assert_eq!(cues.len(), 3, "expected 3 unique cues, got {cues:?}");
    let unique_starts: HashSet<u64> = cues.iter().map(|c| c.start_ms).collect();
    assert_eq!(unique_starts, HashSet::from([1_000, 48_000, 49_200]));

    scheduler.shutdown().await;
}

struct SlowPreemptTranslator {
    bg_entered: Arc<Notify>,
    bg_calls: AtomicUsize,
}

#[async_trait]
impl Translator for SlowPreemptTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let is_stale_bg = req
            .cues
            .iter()
            .any(|c| c.start_ms >= 25_000 && c.start_ms < 180_000);
        if is_stale_bg {
            self.bg_calls.fetch_add(1, Ordering::SeqCst);
            self.bg_entered.notify_waiters();
            tokio::time::sleep(Duration::from_secs(10)).await;
        }

        let warning = canonical_tier_warning(req.tier_config.tier());
        let cues = req
            .cues
            .iter()
            .map(|seg| SubtitleCue {
                id: SubtitleCue::compute_id(
                    &req.media_id,
                    seg.start_ms,
                    seg.end_ms,
                    req.tier_config.tier(),
                ),
                media_id: req.media_id.clone(),
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                source_lang: req.source_lang.clone(),
                source_text: seg.text.clone(),
                translated_text: format!("[VI] {}", seg.text),
                tier: req.tier_config.tier(),
                warning_code: Some(warning.code.clone()),
                is_partial: false,
            })
            .collect();

        Ok(TranslateResponse {
            cues,
            warning,
            model_id: "slow-preempt-mock".to_string(),
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::LocalGguf
    }

    fn model_id(&self, _cfg: &TierConfig) -> String {
        "slow-preempt-mock".to_string()
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

#[tokio::test]
async fn seek_cancellation_and_tier_a_preemption_do_not_wait_for_slow_tier_b() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let bg_entered = Arc::new(Notify::new());
    let translator = Arc::new(SlowPreemptTranslator {
        bg_entered: Arc::clone(&bg_entered),
        bg_calls: AtomicUsize::new(0),
    });
    let extractor = Arc::new(SyntheticAudioExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator.clone(),
        extractor,
        tx,
    );
    let mut rx = scheduler.subscribe();

    register_test_media(&cache, "vid_seek", Some(300_000), false);

    // 1. Seek to T=0 -> Tier A [0, 20_000) finishes immediately; Tier B [20_000, 50_000) blocks 4s
    let first = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_seek".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("initial sync at T=0");
    assert!(!first.cues.is_empty());

    // Wait until stale Tier B has actually entered translate_batch and is holding the gate
    tokio::time::timeout(Duration::from_secs(2), bg_entered.notified())
        .await
        .expect("Tier B must enter translate_batch");
    assert_eq!(translator.bg_calls.load(Ordering::SeqCst), 1);

    // 2. Far seek to T=200_000 -> MUST cancel stale Tier B and complete new Tier A in << 4s!
    let t0 = Instant::now();
    let second = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_seek".to_string(),
            position_ms: 200_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("far seek at T=200s");
    let elapsed = t0.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "new Tier A must NOT wait 10s for stale Tier B; elapsed={elapsed:?}"
    );
    assert!(!second.cues.is_empty());
    assert!(second
        .cues
        .iter()
        .all(|c| cue_midpoint_in_range(c, TimeRangeMs::new(200_000, 220_000))));

    wait_for_background_idle(&scheduler, "vid_seek", Duration::from_secs(10)).await;

    // Stale [20_000, 50_000) was cancelled before persisting, while [200_000, 300_000) succeeded
    let stale_cov = cache
        .uncached_subranges_async(
            "vid_seek".to_string(),
            20_000,
            50_000,
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::slow-preempt-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("uncached check");
    assert_eq!(stale_cov, vec![TimeRangeMs::new(20_000, 50_000)]);

    // Cancelled Tier B must NOT emit JobError
    let mut saw_job_error = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, SchedulerEvent::JobError { .. }) {
            saw_job_error = true;
        }
    }
    assert!(!saw_job_error, "seek cancellation must not emit JobError");

    scheduler.shutdown().await;
}

async fn generate_real_mp4(config: &AppConfig, output_path: &Path, duration_secs: u64) {
    let mut cmd = tokio::process::Command::new(&config.ffmpeg_exe);
    cmd.args([
        "-y",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        &format!("color=c=black:s=160x120:d={duration_secs}"),
        "-f",
        "lavfi",
        "-i",
        &format!(
            "aevalsrc=0.4*(0.5*(1-cos(2*PI*3.5*t)))*sin(2*PI*500*t):s=16000:d={duration_secs}"
        ),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        output_path.to_str().unwrap(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = tokio::time::timeout(Duration::from_secs(30), cmd.output())
        .await
        .expect("ffmpeg timeout")
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg mp4 generation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn real_ffmpeg_mp4_end_to_end_and_tier_switch_reuses_asr_cache() {
    let temp = TempTestDir::new("real_mp4");
    let config = Arc::new(AppConfig {
        data_dir: temp.path().join("data"),
        cache_db_path: temp.path().join("data").join("cache.sqlite"),
        uploads_dir: temp.path().join("data").join("uploads"),
        tmp_dir: temp.path().join("tmp"),
        device: DevicePreference::Cpu,
        ..AppConfig::default()
    });
    config.ensure_directories().expect("ensure dirs");

    let mp4_path = temp.path().join("speech_45s.mp4");
    generate_real_mp4(&config, &mp4_path, 45).await;
    let media_id = compute_file_media_id(&mp4_path).expect("compute blake3 media_id");

    let cache = Arc::new(SubtitleCache::open(&config.cache_db_path).expect("open sqlite"));
    cache
        .upsert_media_async(MediaInfo {
            media_id: media_id.clone(),
            source_type: MediaSourceType::LocalPath,
            source_uri: mp4_path.to_string_lossy().into_owned(),
            title: Some("Real 45s MP4".to_string()),
            duration_ms: Some(45_000),
            stream_url: format!("/api/v1/media/{media_id}/stream"),
            is_hls: false,
        })
        .await
        .expect("register mp4");

    cache
        .put_glossary_async(GlossaryDocument {
            id: "g_anime".to_string(),
            entries: vec![GlossaryEntry {
                speaker: Some("Haru".to_string()),
                source_term: "先輩".to_string(),
                target_pronoun_or_term: "tiền bối / anh".to_string(),
                relationship_note: Some("warm polite".to_string()),
            }],
        })
        .await
        .expect("put glossary");

    let dm = make_cpu_device_manager(&config);
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-real-test", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "tier-switch-mock",
    ));
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    // Construct via production LookaheadScheduler::new (uses real FfmpegAudioExtractor!)
    let scheduler = LookaheadScheduler::new(
        Arc::clone(&config),
        dm,
        Arc::clone(&cache),
        vad,
        asr.clone(),
        translator.clone(),
        tx,
    );

    let resp_tier1 = scheduler
        .sync_playback(SyncRequest {
            media_id: media_id.clone(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: Some("g_anime".to_string()),
            tier_config: None,
        })
        .await
        .expect("sync LocalGguf on real mp4");
    assert!(!resp_tier1.cues.is_empty());
    assert_eq!(
        resp_tier1.tier_warning.code,
        "LOCAL_GGUF_PRIVATE_UNCENSORED"
    );
    assert!(!resp_tier1.tier_warning.blocks_selection);

    wait_for_background_idle(&scheduler, &media_id, Duration::from_secs(20)).await;

    let asr_calls_after_tier1 = asr.call_count();
    assert!(asr_calls_after_tier1 > 0);
    // Verify glossary was passed to translator
    assert!(translator
        .recorded_requests()
        .iter()
        .all(|r| r.glossary.len() == 1 && r.glossary[0].source_term == "先輩"));

    // Switch to TraditionalMt (Google) -> must NOT block, must emit canonical warning,
    // AND must reuse cached ASR segments without re-invoking AsrEngine!
    let resp_tier3 = scheduler
        .sync_playback(SyncRequest {
            media_id: media_id.clone(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::TraditionalMt,
            glossary_id: Some("g_anime".to_string()),
            tier_config: Some(TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Google,
                api_key: None,
                base_url: None,
            }),
        })
        .await
        .expect("sync TraditionalMt");
    assert_eq!(
        resp_tier3.tier_warning.code,
        "TRADITIONAL_MT_LITERAL_SOULLESS"
    );
    assert!(!resp_tier3.tier_warning.blocks_selection);
    assert!(!resp_tier3.cues.is_empty());
    assert!(resp_tier3
        .cues
        .iter()
        .all(|c| c.tier == TranslationTier::TraditionalMt));

    wait_for_background_idle(&scheduler, &media_id, Duration::from_secs(10)).await;
    assert_eq!(
        asr.call_count(),
        asr_calls_after_tier1,
        "switching translation tier must reuse cached ASR segments"
    );

    scheduler.shutdown().await;
}

struct FailingOnTierBTranslator {
    fail_bg: AtomicBool,
}

#[async_trait]
impl Translator for FailingOnTierBTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let is_bg = req.cues.first().is_some_and(|c| c.start_ms >= 20_000);
        if is_bg && self.fail_bg.load(Ordering::Relaxed) {
            return Err(SubError::upstream(
                "TRANSIENT_UPSTREAM_429",
                "rate limit hit on background chunk",
                true,
            ));
        }

        let warning = canonical_tier_warning(req.tier_config.tier());
        let cues = req
            .cues
            .iter()
            .map(|seg| SubtitleCue {
                id: SubtitleCue::compute_id(
                    &req.media_id,
                    seg.start_ms,
                    seg.end_ms,
                    req.tier_config.tier(),
                ),
                media_id: req.media_id.clone(),
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                source_lang: req.source_lang.clone(),
                source_text: seg.text.clone(),
                translated_text: format!("[VI] {}", seg.text),
                tier: req.tier_config.tier(),
                warning_code: Some(warning.code.clone()),
                is_partial: false,
            })
            .collect();
        Ok(TranslateResponse {
            cues,
            warning,
            model_id: "fail-bg-mock".to_string(),
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::UserLlmApi
    }

    fn model_id(&self, _cfg: &TierConfig) -> String {
        "fail-bg-mock".to_string()
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

#[tokio::test]
async fn validation_errors_and_transient_tier_b_error_event_resilience() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(FailingOnTierBTranslator {
        fail_bg: AtomicBool::new(true),
    });
    let extractor = Arc::new(SyntheticAudioExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator.clone(),
        extractor,
        tx,
    );
    let mut rx = scheduler.subscribe();

    // 1. Unregistered media -> NotFound
    let err_missing_media = scheduler
        .sync_playback(SyncRequest {
            media_id: "does_not_exist".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect_err("unregistered media must fail");
    assert!(matches!(err_missing_media, SubError::NotFound { .. }));

    register_test_media(&cache, "vid_err", Some(80_000), false);

    // 2. UserLlmApi without tier_config -> InvalidInput
    let err_missing_cfg = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_err".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::UserLlmApi,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect_err("UserLlmApi without config must fail");
    assert!(matches!(err_missing_cfg, SubError::InvalidInput { .. }));

    // 3. Missing glossary_id -> NotFound
    let err_missing_glossary = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_err".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::TraditionalMt,
            glossary_id: Some("missing_glossary".to_string()),
            tier_config: None,
        })
        .await
        .expect_err("missing glossary must fail");
    assert!(matches!(err_missing_glossary, SubError::NotFound { .. }));

    // 4. Transient Tier B error emits JobError without crashing scheduler
    let ok_resp = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_err".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::UserLlmApi,
            glossary_id: None,
            tier_config: Some(TierConfig::UserLlmApi {
                provider: UserLlmProvider::OpenAi,
                model: "gpt-4o-mini".to_string(),
                api_key: "sk-test".to_string(),
                base_url: None,
            }),
        })
        .await
        .expect("Tier A succeeds even when Tier B fails");
    assert_eq!(
        ok_resp.tier_warning.code,
        "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
    );

    wait_for_background_idle(&scheduler, "vid_err", Duration::from_secs(10)).await;

    let mut job_errors = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let SchedulerEvent::JobError {
            code, retryable, ..
        } = ev
        {
            job_errors.push((code, retryable));
        }
    }
    assert!(!job_errors.is_empty(), "Tier B error must emit JobError");
    assert_eq!(job_errors[0].0, "TRANSIENT_UPSTREAM_429");
    assert!(job_errors[0].1);

    // Scheduler remains healthy for subsequent syncs after recovering
    translator.fail_bg.store(false, Ordering::Relaxed);
    let recovered = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_err".to_string(),
            position_ms: 25_000,
            language: "ja".to_string(),
            tier: TranslationTier::UserLlmApi,
            glossary_id: None,
            tier_config: Some(TierConfig::UserLlmApi {
                provider: UserLlmProvider::OpenAi,
                model: "gpt-4o-mini".to_string(),
                api_key: "sk-test".to_string(),
                base_url: None,
            }),
        })
        .await
        .expect("scheduler remains operational after Tier B failure");
    assert!(!recovered.cues.is_empty());

    scheduler.shutdown().await;
}

struct SeamSpeechExtractor {
    speech_start_ms: u64,
    speech_end_ms: u64,
}

#[async_trait]
impl AudioWindowExtractor for SeamSpeechExtractor {
    async fn extract_pcm_16k(
        &self,
        media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        let clamped_end = match media.duration_ms {
            Some(d) if d > 0 => end_ms.min(d),
            _ => end_ms,
        };
        if start_ms >= clamped_end {
            return Ok(Vec::new());
        }
        let dur_ms = clamped_end - start_ms;
        let total_samples = ((dur_ms as usize) * 16_000) / 1000;
        let mut pcm = vec![0.0_f32; total_samples];
        for (idx, sample) in pcm.iter_mut().enumerate() {
            let abs_ms = start_ms + ((idx as u64) * 1000) / 16_000;
            if abs_ms >= self.speech_start_ms && abs_ms < self.speech_end_ms {
                let t = (idx as f32) / 16_000.0;
                let env = 0.5 * (1.0 - (2.0 * PI * 3.5 * t).cos());
                *sample = 0.35 * env * (2.0 * PI * 500.0 * t).sin();
            }
        }
        Ok(pcm)
    }
}

#[tokio::test]
async fn tier_a_to_tier_b_seam_straddling_utterances_no_truncation_no_duplicates() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_device_manager(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-seam", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-seam-mock",
    ));
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    // Case A: Utterance [18_800, 20_400) has midpoint ~19_600 (< 20_000) ->
    // MUST be owned & persisted in full (not truncated at 20_000) by Tier A, and skipped by Tier B.
    let scheduler_a = LookaheadScheduler::with_extractor(
        Arc::clone(&config),
        dm.clone(),
        Arc::clone(&cache),
        Arc::clone(&vad),
        Arc::clone(&asr) as Arc<dyn AsrEngine>,
        Arc::clone(&translator) as Arc<dyn Translator>,
        Arc::new(SeamSpeechExtractor {
            speech_start_ms: 18_800,
            speech_end_ms: 20_400,
        }),
        tx.clone(),
    );
    register_test_media(&cache, "seam_a", Some(60_000), false);
    let resp_a = scheduler_a
        .sync_playback(SyncRequest {
            media_id: "seam_a".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("seam_a sync");
    wait_for_background_idle(&scheduler_a, "seam_a", Duration::from_secs(10)).await;
    let cues_a = cache
        .query_cues_async(
            "seam_a".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            60_000,
        )
        .await
        .unwrap();
    assert_eq!(cues_a.len(), 1, "expected 1 cue for seam_a, got {cues_a:?}");
    assert_eq!(
        cues_a, resp_a.cues,
        "Tier A must own the full straddling cue"
    );
    assert!(
        cues_a[0].end_ms > 20_000,
        "Tier A cue must NOT be truncated at 20_000: {:?}",
        cues_a[0]
    );
    scheduler_a.shutdown().await;

    // Case B: Utterance [19_400, 21_200) has midpoint ~20_300 (>= 20_000) ->
    // MUST be skipped by Tier A and owned & persisted in full by Tier B Chunk 0.
    let scheduler_b = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        Arc::new(SeamSpeechExtractor {
            speech_start_ms: 19_400,
            speech_end_ms: 21_200,
        }),
        tx,
    );
    register_test_media(&cache, "seam_b", Some(60_000), false);
    let resp_b = scheduler_b
        .sync_playback(SyncRequest {
            media_id: "seam_b".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("seam_b sync");
    assert!(
        resp_b.cues.is_empty(),
        "Tier A must skip cue whose midpoint >= 20_000, got {:?}",
        resp_b.cues
    );
    wait_for_background_idle(&scheduler_b, "seam_b", Duration::from_secs(10)).await;
    let cues_b = cache
        .query_cues_async(
            "seam_b".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            60_000,
        )
        .await
        .unwrap();
    assert_eq!(cues_b.len(), 1, "expected 1 cue for seam_b, got {cues_b:?}");
    assert!(
        cues_b[0].start_ms < 20_000 && cues_b[0].end_ms > 20_000,
        "Tier B cue must span 20s seam without truncation: {:?}",
        cues_b[0]
    );
    scheduler_b.shutdown().await;
}
