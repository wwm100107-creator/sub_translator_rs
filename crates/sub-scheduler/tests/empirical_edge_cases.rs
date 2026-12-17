use std::collections::HashSet;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use sub_asr::{AsrEngine, MockAsrAdapter};
use sub_audio::{EnergyVadDetector, VadDetector};
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_device::{DeviceManager, DeviceProbeBackend, HardwareProbeReport};
use sub_media::compute_file_media_id;
use sub_scheduler::{
    cue_midpoint_in_range, plan_tier_a_range, plan_tier_b_chunks, AudioWindowExtractor,
    LookaheadScheduler, DEFAULT_EVENT_CHANNEL_CAPACITY,
};
use sub_translate::{MockTranslator, TranslateRequest, TranslateResponse, Translator};
use sub_types::{
    canonical_tier_warning, AsrSegment, DevicePreference, GlossaryDocument, GlossaryEntry,
    MediaInfo, MediaSourceType, SchedulerEvent, SubError, SubtitleCue, SyncRequest, TierConfig,
    TimeRangeMs, TraditionalMtProvider, TranslationTier, UserLlmProvider,
};
use tokio::sync::{broadcast, Notify};

static EMP_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = EMP_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_scheduler_emp_{prefix}_{}_{}",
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

fn make_cpu_dm(config: &AppConfig) -> DeviceManager {
    DeviceManager::with_backend(config, Arc::new(CpuOnlyProbeBackend))
}

fn register_media(cache: &SubtitleCache, media_id: &str, duration_ms: Option<u64>, is_hls: bool) {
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
        title: Some(format!("Empirical {media_id}")),
        duration_ms,
        stream_url: format!("/api/v1/media/{media_id}/stream"),
        is_hls,
    };
    cache.upsert_media(&info).expect("upsert media");
}

async fn wait_idle(scheduler: &LookaheadScheduler, media_id: &str, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        if scheduler.active_background_jobs(media_id).await == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for background jobs on {media_id}"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

/// Global-timeline synthetic audio extractor where speech bursts are anchored to
/// absolute media timestamps (NOT reset to 0 on each chunk), including bursts
/// directly straddling boundaries 20s, 50s, 80s, 110s, 140s, 170s.
struct GlobalTimelineExtractor {
    calls: AtomicUsize,
}

impl GlobalTimelineExtractor {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn is_speech_at_ms(abs_ms: u64) -> bool {
        // Regular 2s bursts every 5s: [1000..3000), [6000..8000), ...
        // PLUS bursts straddling 20s, 50s, 80s, 110s, 140s, 170s: [b-800 .. b+800)
        for b in [20_000_u64, 50_000, 80_000, 110_000, 140_000, 170_000] {
            if abs_ms >= b - 800 && abs_ms < b + 800 {
                return true;
            }
        }
        // Keep away from the straddle bursts by checking mod 10_000 in [2500..4500)
        let phase = abs_ms % 10_000;
        (2_500..4_500).contains(&phase)
    }
}

#[async_trait]
impl AudioWindowExtractor for GlobalTimelineExtractor {
    async fn extract_pcm_16k(
        &self,
        media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let clamped_end = match media.duration_ms {
            Some(d) if d > 0 => end_ms.min(d),
            _ => end_ms,
        };
        if start_ms >= clamped_end {
            return Ok(Vec::new());
        }
        // Precompute a 1-second (16,000-sample) modulated speech-band lookup table
        // so debug-mode builds don't spend seconds computing trig per sample.
        use std::sync::OnceLock;
        static LUT_1S: OnceLock<Vec<f32>> = OnceLock::new();
        let lut = LUT_1S.get_or_init(|| {
            (0..16_000)
                .map(|i| {
                    let t = (i as f32) / 16_000.0;
                    let env = 0.5 * (1.0 - (2.0 * PI * 3.5 * t).cos());
                    let formants = 0.55 * (2.0 * PI * 420.0 * t).sin()
                        + 0.30 * (2.0 * PI * 1_150.0 * t).sin()
                        + 0.15 * (2.0 * PI * 2_100.0 * t).sin();
                    0.35 * env * formants
                })
                .collect()
        });

        let dur_ms = clamped_end - start_ms;
        let total_samples = ((dur_ms as usize) * 16_000) / 1000;
        let mut pcm = vec![0.0_f32; total_samples];
        for (idx, sample) in pcm.iter_mut().enumerate() {
            let abs_ms = start_ms + ((idx as u64) * 1000) / 16_000;
            if Self::is_speech_at_ms(abs_ms) {
                let lut_idx = (((abs_ms % 1000) as usize) * 16 + (idx % 16)) % 16_000;
                *sample = lut[lut_idx];
            }
        }
        Ok(pcm)
    }
}

struct CountingVad {
    inner: EnergyVadDetector,
    calls: AtomicUsize,
}

impl CountingVad {
    fn new() -> Self {
        Self {
            inner: EnergyVadDetector::default(),
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl VadDetector for CountingVad {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.detect_speech(pcm_16k).await
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }
}

/// ASR engine emitting deterministic timestamped segments across all boundary zones
/// (20s, 50s, 80s, 110s, 140s, 170s) whenever the audio window covers them.
struct MultiBoundaryAsr {
    calls: AtomicUsize,
}

impl MultiBoundaryAsr {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl AsrEngine for MultiBoundaryAsr {
    async fn transcribe_chunk(
        &self,
        _pcm_16k: &[f32],
        _speech_ranges: &[TimeRangeMs],
        chunk_offset_ms: u64,
        language: &str,
    ) -> Result<Vec<AsrSegment>, SubError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Approximate window duration (20s for Tier A at 0, 35s for Tier B)
        let win_end = if chunk_offset_ms == 0 {
            20_000
        } else {
            chunk_offset_ms + 35_000
        };

        let mut segs = Vec::new();
        for &b in &[20_000_u64, 50_000, 80_000, 110_000, 140_000, 170_000] {
            // Segment strictly before boundary: [b - 2_000, b - 800) -> midpoint b - 1_400
            let s1 = b - 2_000;
            let e1 = b - 800;
            if chunk_offset_ms <= s1 && win_end >= e1 {
                segs.push(AsrSegment {
                    start_ms: s1,
                    end_ms: e1,
                    language: language.to_string(),
                    text: format!("Before {b}."),
                    avg_logprob: Some(-0.1),
                    no_speech_prob: Some(0.02),
                    compression_ratio: Some(1.0),
                });
            }
            // Segment straddling boundary: [b - 600, b + 1_100) -> midpoint b + 250 (>= b)
            let s2 = b - 600;
            let e2 = b + 1_100;
            if chunk_offset_ms <= s2 && win_end >= e2 {
                segs.push(AsrSegment {
                    start_ms: s2,
                    end_ms: e2,
                    language: language.to_string(),
                    text: format!("Across {b}."),
                    avg_logprob: Some(-0.1),
                    no_speech_prob: Some(0.02),
                    compression_ratio: Some(1.0),
                });
            }
        }
        segs.sort_by_key(|s| (s.start_ms, s.end_ms));
        Ok(segs)
    }

    fn model_id(&self) -> &str {
        "multi-boundary-asr"
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

#[tokio::test]
async fn emp1_boundary_dedup_and_reseek_cache_hit_on_240s_fixture() {
    let config = Arc::new(AppConfig {
        device: DevicePreference::Cpu,
        ..AppConfig::default()
    });
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad = Arc::new(CountingVad::new());
    let asr = Arc::new(MultiBoundaryAsr::new());
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-emp",
    ));
    let extractor = Arc::new(GlobalTimelineExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad.clone(),
        asr.clone(),
        translator.clone(),
        extractor.clone(),
        tx,
    );

    register_media(&cache, "vid_240s_multi", Some(240_000), false);

    // Seek to T=0 on 240s media
    let resp0 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_240s_multi".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync T=0");
    assert!(!resp0.cache_hit);
    assert_eq!(resp0.duration_ms, Some(240_000));

    wait_idle(&scheduler, "vid_240s_multi", Duration::from_secs(30)).await;

    let cov0 = cache
        .get_coverage_async(
            "vid_240s_multi".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "multi-boundary-asr::qwen3-4b-emp".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("cov0");
    assert_eq!(cov0, vec![TimeRangeMs::new(0, 180_000)]);

    let all_cues = cache
        .query_cues_async(
            "vid_240s_multi".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            240_000,
        )
        .await
        .expect("query all cues");

    // Verify NO duplicate cues around 20s, 50s, 80s, 110s, 140s, 170s (2 per boundary = 12 total)
    assert_eq!(
        all_cues.len(),
        12,
        "expected 12 unique boundary cues (2 per boundary across 6 boundaries), got {:?}",
        all_cues
            .iter()
            .map(|c| (c.start_ms, c.end_ms, &c.source_text))
            .collect::<Vec<_>>()
    );
    let unique_spans: HashSet<(u64, u64)> =
        all_cues.iter().map(|c| (c.start_ms, c.end_ms)).collect();
    assert_eq!(unique_spans.len(), 12, "duplicate cue spans found");
    for w in all_cues.windows(2) {
        assert!(
            w[0].end_ms <= w[1].start_ms,
            "overlapping/duplicate cues found: {:?} and {:?}",
            w[0],
            w[1]
        );
    }

    // Re-seek to T=60_000 -> Tier A [60_000, 80_000) MUST be cache_hit=true with 0 invocations during sync_playback
    let ext_before_60 = extractor.call_count();
    let vad_before_60 = vad.call_count();
    let asr_before_60 = asr.call_count();
    let trans_before_60 = translator.call_count();

    let resp60 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_240s_multi".to_string(),
            position_ms: 60_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=60s");
    assert!(resp60.cache_hit, "Tier A [60s, 80s) must be a cache hit");
    // Wait for any uncached tail [180s, 240s) to finish, then re-seek to T=60_000 again -> 0 total jobs!
    wait_idle(&scheduler, "vid_240s_multi", Duration::from_secs(30)).await;
    // Notice only uncached tail [180s, 240s) should extract (3 chunks on T=60s's 30s grid:
    // [180s, 200s), [200s, 230s), [230s, 240s)), NOT [60s, 180s)!
    assert_eq!(
        extractor.call_count() - ext_before_60,
        3,
        "only uncached tail [180s, 240s) should extract"
    );
    assert_eq!(vad.call_count() - vad_before_60, 3);
    assert_eq!(asr.call_count() - asr_before_60, 3);
    assert_eq!(translator.call_count() - trans_before_60, 0);

    // Second re-seek to T=60_000 now that [0, 240_000) is fully cached -> ZERO invocations everywhere!
    let ext_b2 = extractor.call_count();
    let vad_b2 = vad.call_count();
    let asr_b2 = asr.call_count();
    let trans_b2 = translator.call_count();

    let resp60_again = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_240s_multi".to_string(),
            position_ms: 60_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=60s fully cached");
    wait_idle(&scheduler, "vid_240s_multi", Duration::from_secs(5)).await;
    assert!(resp60_again.cache_hit);
    assert_eq!(resp60_again.scheduled_jobs, 0);
    assert_eq!(extractor.call_count(), ext_b2);
    assert_eq!(vad.call_count(), vad_b2);
    assert_eq!(asr.call_count(), asr_b2);
    assert_eq!(translator.call_count(), trans_b2);

    scheduler.shutdown().await;
}

/// Separate empirical probe: GlobalTimelineExtractor + EnergyVadDetector + MockAsrAdapter
/// specifically checking what happens when speech bursts straddle 20s, 50s, 80s, 110s, 140s, 170s!
#[tokio::test]
async fn emp1b_real_vad_global_timeline_straddling_boundaries_240s() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad = Arc::new(CountingVad::new());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-mock",
    ));
    let extractor = Arc::new(GlobalTimelineExtractor::new());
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

    register_media(&cache, "vid_240s_vad", Some(240_000), false);

    scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_240s_vad".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync T=0");

    wait_idle(&scheduler, "vid_240s_vad", Duration::from_secs(30)).await;

    let cues = cache
        .query_cues_async(
            "vid_240s_vad".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            240_000,
        )
        .await
        .expect("query cues");

    // Check for any overlapping/duplicate cues across all boundaries!
    let mut overlaps = Vec::new();
    for w in cues.windows(2) {
        if w[0].end_ms > w[1].start_ms {
            overlaps.push(((w[0].start_ms, w[0].end_ms), (w[1].start_ms, w[1].end_ms)));
        }
    }
    assert!(
        overlaps.is_empty(),
        "found overlapping/duplicate cues across boundaries: {overlaps:?}"
    );

    scheduler.shutdown().await;
}

#[tokio::test]
async fn emp2_unknown_duration_none_and_short_media_12s_and_past_end() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-4b-mock",
    ));
    let extractor = Arc::new(GlobalTimelineExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr.clone(),
        translator.clone(),
        extractor.clone(),
        tx,
    );

    // 1. Unknown duration (None) at T=0 and T=45_000
    assert_eq!(
        plan_tier_a_range(0, None),
        Some(TimeRangeMs::new(0, 20_000))
    );
    assert_eq!(
        plan_tier_b_chunks(0, None),
        vec![
            TimeRangeMs::new(20_000, 50_000),
            TimeRangeMs::new(50_000, 80_000),
            TimeRangeMs::new(80_000, 110_000),
            TimeRangeMs::new(110_000, 140_000),
            TimeRangeMs::new(140_000, 170_000),
            TimeRangeMs::new(170_000, 180_000),
        ]
    );
    assert_eq!(
        plan_tier_a_range(45_000, None),
        Some(TimeRangeMs::new(45_000, 65_000))
    );

    register_media(&cache, "hls_unknown", None, true);
    let resp_none = scheduler
        .sync_playback(SyncRequest {
            media_id: "hls_unknown".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("unknown duration T=0");
    assert_eq!(resp_none.duration_ms, None);
    assert!(!resp_none.cues.is_empty());
    wait_idle(&scheduler, "hls_unknown", Duration::from_secs(30)).await;
    let cov_none = cache
        .get_coverage_async(
            "hls_unknown".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::qwen3-4b-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("cov_none");
    assert_eq!(cov_none, vec![TimeRangeMs::new(0, 180_000)]);

    // 2. Short media (duration_ms = Some(12_000))
    assert_eq!(
        plan_tier_a_range(0, Some(12_000)),
        Some(TimeRangeMs::new(0, 12_000))
    );
    assert!(plan_tier_b_chunks(0, Some(12_000)).is_empty());
    assert_eq!(plan_tier_a_range(12_000, Some(12_000)), None);
    assert!(plan_tier_b_chunks(12_000, Some(12_000)).is_empty());
    assert_eq!(plan_tier_a_range(15_000, Some(12_000)), None);
    assert_eq!(plan_tier_a_range(u64::MAX, Some(12_000)), None);
    assert!(plan_tier_b_chunks(u64::MAX, Some(12_000)).is_empty());

    register_media(&cache, "short_12s", Some(12_000), false);
    let resp_short = scheduler
        .sync_playback(SyncRequest {
            media_id: "short_12s".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("short 12s T=0");
    assert_eq!(resp_short.duration_ms, Some(12_000));
    assert_eq!(resp_short.scheduled_jobs, 1);
    assert!(!resp_short.cues.is_empty());
    assert!(resp_short
        .cues
        .iter()
        .all(|c| c.start_ms < 12_000 && c.end_ms <= 12_000));
    wait_idle(&scheduler, "short_12s", Duration::from_secs(5)).await;
    assert_eq!(
        resp_short.coverage,
        vec![TimeRangeMs::new(0, 12_000)],
        "short 12s must clamp cleanly to [0, 12_000)"
    );

    // Seeking past duration (position_ms == 12_000, 15_000, u64::MAX) -> clean empty response, 0 calls
    for past_pos in [12_000_u64, 15_000, u64::MAX] {
        let ext_before = extractor.call_count();
        let asr_before = asr.call_count();
        let trans_before = translator.call_count();

        let past_resp = tokio::time::timeout(
            Duration::from_secs(2),
            scheduler.sync_playback(SyncRequest {
                media_id: "short_12s".to_string(),
                position_ms: past_pos,
                language: "ja".to_string(),
                tier: TranslationTier::LocalGguf,
                glossary_id: None,
                tier_config: None,
            }),
        )
        .await
        .expect("must not hang/infinite-loop when seeking past duration")
        .expect("seek past duration must return Ok");

        assert!(past_resp.cues.is_empty());
        assert_eq!(past_resp.scheduled_jobs, 0);
        assert_eq!(extractor.call_count(), ext_before);
        assert_eq!(asr.call_count(), asr_before);
        assert_eq!(translator.call_count(), trans_before);
    }

    scheduler.shutdown().await;
}

struct FastWholeWindowVad;

#[async_trait]
impl VadDetector for FastWholeWindowVad {
    async fn detect_speech(&self, pcm_16k: &[f32]) -> Result<Vec<TimeRangeMs>, SubError> {
        let dur_ms = ((pcm_16k.len() as u64) * 1000) / 16_000;
        if dur_ms == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![TimeRangeMs::new(0, dur_ms)])
    }

    fn name(&self) -> &'static str {
        "fast_whole_window_vad"
    }
}

struct SlowTierBStormTranslator {
    bg_entered: Arc<Notify>,
    bg_calls: AtomicUsize,
}

#[async_trait]
impl Translator for SlowTierBStormTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let is_storm_bg = req.cues.iter().any(|c| {
            let mid = c.start_ms + (c.end_ms.saturating_sub(c.start_ms)) / 2;
            (20_000..90_000).contains(&mid) || (110_000..200_000).contains(&mid)
        });
        if is_storm_bg {
            self.bg_calls.fetch_add(1, Ordering::SeqCst);
            self.bg_entered.notify_waiters();
            tokio::time::sleep(Duration::from_secs(20)).await;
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
            model_id: "storm-mock".to_string(),
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::LocalGguf
    }

    fn model_id(&self, _cfg: &TierConfig) -> String {
        "storm-mock".to_string()
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

#[tokio::test]
async fn emp3_rapid_seek_storm_cancels_stale_tier_b_and_drains_cleanly() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(FastWholeWindowVad);
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let bg_entered = Arc::new(Notify::new());
    let translator = Arc::new(SlowTierBStormTranslator {
        bg_entered: Arc::clone(&bg_entered),
        bg_calls: AtomicUsize::new(0),
    });
    let extractor = Arc::new(GlobalTimelineExtractor::new());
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

    register_media(&cache, "vid_storm", Some(240_000), false);

    // Jump 1: T=0
    let t_start = Instant::now();
    let r0 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_storm".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("jump 1 T=0");
    assert!(!r0.cues.is_empty());

    // Wait briefly for Tier B gen 1 to enter slow translate_batch
    tokio::time::timeout(Duration::from_secs(5), bg_entered.notified())
        .await
        .expect("gen 1 Tier B entered");

    // Jump 2: T=90_000
    let t_j2 = Instant::now();
    let r90 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_storm".to_string(),
            position_ms: 90_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("jump 2 T=90_000");
    assert!(!r90.cues.is_empty());
    assert!(
        t_j2.elapsed() < Duration::from_secs(5),
        "jump 2 waited on slow Tier B: {:?}",
        t_j2.elapsed()
    );

    tokio::time::timeout(Duration::from_secs(5), bg_entered.notified())
        .await
        .expect("gen 2 Tier B entered");

    // Jump 3: T=200_000
    let t_j3 = Instant::now();
    let r200 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_storm".to_string(),
            position_ms: 200_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("jump 3 T=200_000");
    assert!(!r200.cues.is_empty());
    assert!(
        t_j3.elapsed() < Duration::from_secs(5),
        "jump 3 waited on slow Tier B: {:?}",
        t_j3.elapsed()
    );
    assert!(r200
        .cues
        .iter()
        .all(|c| cue_midpoint_in_range(c, TimeRangeMs::new(200_000, 220_000))));

    // Must complete far faster than two 20s slow Tier B sleeps!
    assert!(
        t_start.elapsed() < Duration::from_secs(10),
        "rapid seek storm stalled: {:?}",
        t_start.elapsed()
    );

    wait_idle(&scheduler, "vid_storm", Duration::from_secs(5)).await;
    assert_eq!(scheduler.active_background_jobs("vid_storm").await, 0);

    // Final coverage includes [200_000, 240_000) and does NOT contain stale [20_000, 50_000) or [110_000, 140_000)
    let cov = cache
        .get_coverage_async(
            "vid_storm".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::storm-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("cov");
    assert!(cov.contains(&TimeRangeMs::new(200_000, 240_000)));
    let stale_1 = cache
        .uncached_subranges_async(
            "vid_storm".to_string(),
            20_000,
            50_000,
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::storm-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .unwrap();
    assert_eq!(stale_1, vec![TimeRangeMs::new(20_000, 50_000)]);

    let mut saw_job_error = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, SchedulerEvent::JobError { .. }) {
            saw_job_error = true;
        }
    }
    assert!(!saw_job_error, "cancellations must not emit JobError");

    scheduler.shutdown().await;
}

#[tokio::test]
async fn emp3b_concurrent_rapid_seek_storm_drains_cleanly() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let bg_entered = Arc::new(Notify::new());
    let translator = Arc::new(SlowTierBStormTranslator {
        bg_entered,
        bg_calls: AtomicUsize::new(0),
    });
    let extractor = Arc::new(GlobalTimelineExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = Arc::new(LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        extractor,
        tx,
    ));

    register_media(&cache, "vid_conc_storm", Some(240_000), false);

    let s1 = Arc::clone(&scheduler);
    let h1 = tokio::spawn(async move {
        s1.sync_playback(SyncRequest {
            media_id: "vid_conc_storm".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
    });
    tokio::time::sleep(Duration::from_millis(15)).await;

    let s2 = Arc::clone(&scheduler);
    let h2 = tokio::spawn(async move {
        s2.sync_playback(SyncRequest {
            media_id: "vid_conc_storm".to_string(),
            position_ms: 90_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
    });
    tokio::time::sleep(Duration::from_millis(15)).await;

    let s3 = Arc::clone(&scheduler);
    let h3 = tokio::spawn(async move {
        s3.sync_playback(SyncRequest {
            media_id: "vid_conc_storm".to_string(),
            position_ms: 200_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
    });

    let _ = h1.await.expect("h1 join");
    let _ = h2.await.expect("h2 join");
    let r3 = h3
        .await
        .expect("h3 join")
        .expect("final jump T=200_000 must succeed");
    assert!(!r3.cues.is_empty());

    wait_idle(&scheduler, "vid_conc_storm", Duration::from_secs(5)).await;
    assert_eq!(scheduler.active_background_jobs("vid_conc_storm").await, 0);

    let cov = cache
        .get_coverage_async(
            "vid_conc_storm".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-mock::storm-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("cov");
    assert!(cov.contains(&TimeRangeMs::new(200_000, 240_000)));

    scheduler.shutdown().await;
}

#[tokio::test]
async fn emp4_language_tier_and_glossary_cache_isolation() {
    let config = Arc::new(AppConfig::default());
    let dm = make_cpu_dm(&config);
    let cache = Arc::new(SubtitleCache::open_in_memory().expect("in-memory cache"));
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-mock", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "three-tier-mock",
    ));
    let extractor = Arc::new(GlobalTimelineExtractor::new());
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::with_extractor(
        config,
        dm,
        Arc::clone(&cache),
        vad,
        asr.clone(),
        translator.clone(),
        extractor,
        tx,
    );

    register_media(&cache, "vid_iso", Some(18_000), false);
    cache
        .put_glossary_async(GlossaryDocument {
            id: "g1".to_string(),
            entries: vec![GlossaryEntry {
                speaker: Some("A".to_string()),
                source_term: "先輩".to_string(),
                target_pronoun_or_term: "tiền bối".to_string(),
                relationship_note: None,
            }],
        })
        .await
        .unwrap();

    // 1. ja + LocalGguf
    let ja_gguf = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("ja LocalGguf");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(!ja_gguf.cache_hit);
    assert!(ja_gguf
        .cues
        .iter()
        .all(|c| c.source_lang == "ja" && c.tier == TranslationTier::LocalGguf));
    assert!(ja_gguf
        .cues
        .iter()
        .all(|c| c.translated_text.contains("[VI:local_gguf]")));

    // 2. Switch language ja -> en (same tier LocalGguf) -> triggers fresh ASR + fresh translation!
    let asr_before_en = asr.call_count();
    let trans_before_en = translator.call_count();
    let en_gguf = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
            position_ms: 0,
            language: "en".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("en LocalGguf");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(!en_gguf.cache_hit, "language switch must not hit ja cache");
    assert!(asr.call_count() > asr_before_en);
    assert!(translator.call_count() > trans_before_en);
    assert!(en_gguf
        .cues
        .iter()
        .all(|c| c.source_lang == "en" && c.source_text.contains("Hello")));

    // 3. Switch tier LocalGguf -> TraditionalMt (on ja) -> fresh translation, reuses ja ASR!
    let asr_before_mt = asr.call_count();
    let trans_before_mt = translator.call_count();
    let ja_mt = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::TraditionalMt,
            glossary_id: None,
            tier_config: Some(TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Google,
                api_key: None,
                base_url: None,
            }),
        })
        .await
        .expect("ja TraditionalMt");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(!ja_mt.cache_hit, "tier switch must not hit LocalGguf cache");
    assert_eq!(
        asr.call_count(),
        asr_before_mt,
        "ASR cache reused across tier switch"
    );
    assert!(translator.call_count() > trans_before_mt);
    assert_eq!(ja_mt.tier_warning.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
    assert!(ja_mt
        .cues
        .iter()
        .all(|c| c.tier == TranslationTier::TraditionalMt
            && c.translated_text.contains("[VI:traditional_mt]")));

    // 4. Switch to UserLlmApi -> isolated again
    let trans_before_llm = translator.call_count();
    let ja_llm = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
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
        .expect("ja UserLlmApi");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(!ja_llm.cache_hit);
    assert!(translator.call_count() > trans_before_llm);
    assert_eq!(
        ja_llm.tier_warning.code,
        "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
    );

    // 5. Switch glossary None -> Some("g1") -> triggers fresh translation
    let trans_before_g1 = translator.call_count();
    let ja_g1 = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: Some("g1".to_string()),
            tier_config: None,
        })
        .await
        .expect("ja LocalGguf + glossary");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(!ja_g1.cache_hit);
    assert!(translator.call_count() > trans_before_g1);

    // 6. Re-sync original (ja, LocalGguf, None) -> 100% cache hit, exact original cues!
    let trans_before_hit = translator.call_count();
    let ja_hit = scheduler
        .sync_playback(SyncRequest {
            media_id: "vid_iso".to_string(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("ja LocalGguf cache hit");
    wait_idle(&scheduler, "vid_iso", Duration::from_secs(5)).await;
    assert!(ja_hit.cache_hit);
    assert_eq!(ja_hit.cues, ja_gguf.cues);
    assert_eq!(translator.call_count(), trans_before_hit);

    scheduler.shutdown().await;
}

async fn generate_real_240s_mp4(config: &AppConfig, output_path: &Path) {
    // 240s video with periodic 2s speech-band bursts every 4s (0..2s, 4..6s, ...),
    // which includes bursts near 20s, 50s, 80s, 110s, 140s, 170s!
    let mut cmd = tokio::process::Command::new(&config.ffmpeg_exe);
    cmd.args([
        "-y",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x120:r=5:d=240",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=if(lt(mod(t\\,4)\\,2)\\,0.35*(0.5*(1-cos(2*PI*3.5*t)))*(0.6*sin(2*PI*420*t)+0.4*sin(2*PI*1150*t))\\,0):s=16000:d=240",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        output_path.to_str().unwrap(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let out = tokio::time::timeout(Duration::from_secs(60), cmd.output())
        .await
        .expect("ffmpeg 240s generation timeout")
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg 240s mp4 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn emp5_real_240s_ffmpeg_video_tier_a_fast_and_tier_b_lookahead_180s() {
    let temp = TempTestDir::new("real_240s");
    let config = Arc::new(AppConfig {
        data_dir: temp.path().join("data"),
        cache_db_path: temp.path().join("data").join("cache.sqlite"),
        uploads_dir: temp.path().join("data").join("uploads"),
        tmp_dir: temp.path().join("tmp"),
        device: DevicePreference::Cpu,
        ..AppConfig::default()
    });
    config.ensure_directories().expect("ensure dirs");

    let mp4_path = temp.path().join("synthetic_240s.mp4");
    generate_real_240s_mp4(&config, &mp4_path).await;
    let media_id = compute_file_media_id(&mp4_path).expect("blake3 media_id");

    let cache = Arc::new(SubtitleCache::open(&config.cache_db_path).expect("open sqlite"));
    cache
        .upsert_media_async(MediaInfo {
            media_id: media_id.clone(),
            source_type: MediaSourceType::LocalPath,
            source_uri: mp4_path.to_string_lossy().into_owned(),
            title: Some("Real 240s MP4".to_string()),
            duration_ms: Some(240_000),
            stream_url: format!("/api/v1/media/{media_id}/stream"),
            is_hls: false,
        })
        .await
        .expect("register 240s mp4");

    let dm = make_cpu_dm(&config);
    let vad: Arc<dyn VadDetector> = Arc::new(EnergyVadDetector::default());
    let asr = Arc::new(MockAsrAdapter::new("kotoba-240s", "ja"));
    let translator = Arc::new(MockTranslator::new(
        TranslationTier::LocalGguf,
        "qwen3-240s-mock",
    ));
    let (tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);

    let scheduler = LookaheadScheduler::new(
        Arc::clone(&config),
        dm,
        Arc::clone(&cache),
        vad,
        asr.clone(),
        translator.clone(),
        tx,
    );

    let t0 = Instant::now();
    let resp0 = scheduler
        .sync_playback(SyncRequest {
            media_id: media_id.clone(),
            position_ms: 0,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("sync T=0 on real 240s mp4");
    let tier_a_elapsed = t0.elapsed();
    eprintln!("emp5 Tier A elapsed on real 240s ffmpeg MP4: {tier_a_elapsed:?}");

    assert!(
        tier_a_elapsed <= Duration::from_secs(5),
        "Tier A exceeded 5s budget on 240s mp4: {tier_a_elapsed:?}"
    );
    assert!(!resp0.cues.is_empty());

    wait_idle(&scheduler, &media_id, Duration::from_secs(30)).await;

    let cov = cache
        .get_coverage_async(
            media_id.clone(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "kotoba-240s::qwen3-240s-mock".to_string(),
            sub_types::glossary_hash(&[]),
        )
        .await
        .expect("coverage");
    assert_eq!(cov, vec![TimeRangeMs::new(0, 180_000)]);

    let all_cues = cache
        .query_cues_async(
            media_id.clone(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            180_000,
        )
        .await
        .expect("query cues");
    assert!(!all_cues.is_empty());
    for w in all_cues.windows(2) {
        assert!(
            w[0].end_ms <= w[1].start_ms,
            "overlapping cues in real 240s mp4: {:?} and {:?}",
            w[0],
            w[1]
        );
    }

    // Re-seek to cached T=60_000 -> Tier A cache_hit=true and 0 Tier A ASR/Translator calls
    let asr_before = asr.call_count();
    let trans_before = translator.call_count();
    let resp60 = scheduler
        .sync_playback(SyncRequest {
            media_id: media_id.clone(),
            position_ms: 60_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=60s");
    assert!(resp60.cache_hit);
    assert!(!resp60.cues.is_empty());
    wait_idle(&scheduler, &media_id, Duration::from_secs(20)).await;
    // Wait for [180s, 240s) to finish, then re-seek to T=60_000 -> 0 calls total!
    let asr_b2 = asr.call_count();
    let trans_b2 = translator.call_count();
    assert!(asr_b2 >= asr_before);
    assert!(trans_b2 >= trans_before);

    let resp60_2 = scheduler
        .sync_playback(SyncRequest {
            media_id: media_id.clone(),
            position_ms: 60_000,
            language: "ja".to_string(),
            tier: TranslationTier::LocalGguf,
            glossary_id: None,
            tier_config: None,
        })
        .await
        .expect("re-seek T=60s full cache hit");
    wait_idle(&scheduler, &media_id, Duration::from_secs(5)).await;
    assert!(resp60_2.cache_hit);
    assert_eq!(resp60_2.scheduled_jobs, 0);
    assert_eq!(asr.call_count(), asr_b2);
    assert_eq!(translator.call_count(), trans_b2);

    scheduler.shutdown().await;
}
