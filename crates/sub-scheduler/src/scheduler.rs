use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use sub_asr::AsrEngine;
use sub_audio::{isolate_and_detect_speech, VadDetector};
use sub_cache::{subtract_ranges, SubtitleCache};
use sub_config::AppConfig;
use sub_device::{DeviceManager, EngineKind};
use sub_translate::{MovieContextAnalysis, TranslateRequest, Translator};
use sub_types::{
    canonical_tier_warning, glossary_hash, ActiveDevice, AsrSegment, EngineHealth, GlossaryEntry,
    MediaInfo, SchedulerEvent, SubError, SubtitleCue, SyncRequest, SyncResponse, TierConfig,
    TimeRangeMs, TraditionalMtProvider, TranslationTier,
};
use tokio::sync::{broadcast, Mutex, Notify};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::extractor::{AudioWindowExtractor, FfmpegAudioExtractor};
use crate::full_movie::FullMovieJobEntry;
use crate::priority::{JobPriority, PriorityGate};

pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 1024;
pub const TIER_A_WINDOW_MS: u64 = 20_000;
pub const TIER_B_LOOKAHEAD_MS: u64 = 180_000;
pub const TIER_B_STEP_MS: u64 = 30_000;
pub const TIER_B_OVERLAP_PAD_MS: u64 = 2_500;
pub const SEEK_KEEP_BEHIND_MS: u64 = 5_000;
pub const SEEK_KEEP_AHEAD_MS: u64 = 25_000;
pub const MAX_SLIDING_CONTEXT_CUES: usize = 4;

/// Clamps `target_ms` against `duration_ms` ONLY when `duration_ms` is `Some(d)` with `d > 0`.
/// Unknown/live durations (`None` or `Some(0)`) are never collapsed to 0.
pub fn clamp_end_ms(target_ms: u64, duration_ms: Option<u64>) -> u64 {
    match duration_ms {
        Some(d) if d > 0 => target_ms.min(d),
        _ => target_ms,
    }
}

/// Computes the Tier A hot window `[T_ms, clamp(T_ms + 20_000))`.
pub fn plan_tier_a_range(position_ms: u64, duration_ms: Option<u64>) -> Option<TimeRangeMs> {
    let start_ms = position_ms;
    let end_ms = clamp_end_ms(position_ms.saturating_add(TIER_A_WINDOW_MS), duration_ms);
    (start_ms < end_ms).then_some(TimeRangeMs::new(start_ms, end_ms))
}

/// Computes the Tier B owned 30s chunk intervals from `T_ms + 20_000` through `clamp(T_ms + 180_000)`.
pub fn plan_tier_b_chunks(position_ms: u64, duration_ms: Option<u64>) -> Vec<TimeRangeMs> {
    let tier_b_start = position_ms.saturating_add(TIER_A_WINDOW_MS);
    let tier_b_end = clamp_end_ms(position_ms.saturating_add(TIER_B_LOOKAHEAD_MS), duration_ms);
    if tier_b_start >= tier_b_end {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut chunk_start = tier_b_start;
    while chunk_start < tier_b_end {
        let owned_end = chunk_start.saturating_add(TIER_B_STEP_MS).min(tier_b_end);
        if owned_end > chunk_start {
            chunks.push(TimeRangeMs::new(chunk_start, owned_end));
        }
        chunk_start = owned_end;
    }
    chunks
}

/// Expands an owned interval `[start, end)` by `2_500ms` on each side (35s window for 30s Tier B
/// chunks; up to 25s window for 20s Tier A chunks) so utterances straddling chunk boundaries are
/// transcribed without truncation while `midpoint_ms` ownership prevents duplicates.
pub fn padded_audio_window(owned: TimeRangeMs, duration_ms: Option<u64>) -> TimeRangeMs {
    let start_ms = owned.start_ms.saturating_sub(TIER_B_OVERLAP_PAD_MS);
    let end_ms = clamp_end_ms(
        owned.end_ms.saturating_add(TIER_B_OVERLAP_PAD_MS),
        duration_ms,
    );
    TimeRangeMs::new(start_ms, end_ms)
}

/// Expands a Tier A owned interval `[start, end)` by `2_500ms` overlap padding on each side
/// (clamped to `[0, duration_ms]`) so cues straddling the Tier A -> Tier B `20s` seam are never
/// truncated.
pub fn tier_a_audio_window(owned: TimeRangeMs, duration_ms: Option<u64>) -> TimeRangeMs {
    padded_audio_window(owned, duration_ms)
}

/// Expands a Tier B owned interval `[start, end)` by `2_500ms` on each side (35s window for 30s chunks)
/// for 5s inter-chunk sentence/pronoun overlap context.
pub fn tier_b_audio_window(owned: TimeRangeMs, duration_ms: Option<u64>) -> TimeRangeMs {
    padded_audio_window(owned, duration_ms)
}

/// Checks whether a `SubtitleCue`'s midpoint lies inside half-open `[owned.start_ms, owned.end_ms)`.
pub fn cue_midpoint_in_range(cue: &SubtitleCue, owned: TimeRangeMs) -> bool {
    let mid = TimeRangeMs::new(cue.start_ms, cue.end_ms).midpoint_ms();
    mid >= owned.start_ms && mid < owned.end_ms
}

/// Checks whether an `AsrSegment`'s midpoint lies inside half-open `[owned.start_ms, owned.end_ms)`.
pub fn asr_midpoint_in_range(seg: &AsrSegment, owned: TimeRangeMs) -> bool {
    let mid = TimeRangeMs::new(seg.start_ms, seg.end_ms).midpoint_ms();
    mid >= owned.start_ms && mid < owned.end_ms
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AsrCoverageEntry {
    range: TimeRangeMs,
    had_segments: bool,
}

#[derive(Debug, Clone)]
struct TierBJob {
    owned: TimeRangeMs,
    audio_window: TimeRangeMs,
    media: MediaInfo,
    language: String,
    tier: TranslationTier,
    tier_config: TierConfig,
    asr_model_id: String,
    cache_model_id: String,
    glossary: Arc<Vec<GlossaryEntry>>,
    glossary_hash: String,
}

struct GenerationQueue {
    jobs: BTreeMap<(u64, u64), TierBJob>,
    in_flight: HashSet<(u64, u64)>,
}

struct GenerationState {
    generation: u64,
    queue: Mutex<GenerationQueue>,
    notify: Notify,
    pending_count: AtomicUsize,
}

impl GenerationState {
    fn new(generation: u64) -> Arc<Self> {
        Arc::new(Self {
            generation,
            queue: Mutex::new(GenerationQueue {
                jobs: BTreeMap::new(),
                in_flight: HashSet::new(),
            }),
            notify: Notify::new(),
            pending_count: AtomicUsize::new(0),
        })
    }
}

struct MediaSession {
    active_generation: u64,
    anchor_ms: u64,
    language: String,
    tier: TranslationTier,
    model_id: String,
    glossary_hash: String,
    cancel_token: CancellationToken,
    gen_state: Arc<GenerationState>,
    worker_handle: Option<JoinHandle<()>>,
}

pub(crate) struct SchedulerShared {
    pub(crate) config: Arc<AppConfig>,
    pub(crate) device_manager: DeviceManager,
    pub(crate) cache: Arc<SubtitleCache>,
    pub(crate) vad: Arc<dyn VadDetector>,
    pub(crate) asr: Arc<dyn AsrEngine>,
    pub(crate) translator: Arc<dyn Translator>,
    pub(crate) extractor: Arc<dyn AudioWindowExtractor>,
    pub(crate) events_tx: broadcast::Sender<SchedulerEvent>,
    pub(crate) priority_gate: Arc<PriorityGate>,
    pub(crate) shutdown_token: CancellationToken,
    sessions: Mutex<HashMap<String, MediaSession>>,
    asr_covered: Mutex<HashMap<(String, String, String), Vec<AsrCoverageEntry>>>,
    pub(crate) full_movie_jobs: Mutex<HashMap<String, FullMovieJobEntry>>,
    pub(crate) movie_context: Mutex<HashMap<String, MovieContextAnalysis>>,
}

pub(crate) enum PipelineAbort {
    Cancelled,
    Failed(SubError),
}

/// Two-tier progressive lookahead scheduler (`Tier A` hot 20s window + `Tier B` >= 3-minute
/// overlapping 35s background chunks) with priority preemption, seek cancellation, and SQLite
/// cache deduplication.
pub struct LookaheadScheduler {
    pub(crate) inner: Arc<SchedulerShared>,
}

impl Drop for LookaheadScheduler {
    fn drop(&mut self) {
        self.inner.shutdown_token.cancel();
    }
}

impl LookaheadScheduler {
    pub fn new(
        config: Arc<AppConfig>,
        device_manager: DeviceManager,
        cache: Arc<SubtitleCache>,
        vad: Arc<dyn VadDetector>,
        asr: Arc<dyn AsrEngine>,
        translator: Arc<dyn Translator>,
        events_tx: broadcast::Sender<SchedulerEvent>,
    ) -> Self {
        let extractor: Arc<dyn AudioWindowExtractor> = Arc::new(FfmpegAudioExtractor::with_cache(
            Arc::clone(&config),
            Arc::clone(&cache),
        ));
        Self::with_extractor(
            config,
            device_manager,
            cache,
            vad,
            asr,
            translator,
            extractor,
            events_tx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_extractor(
        config: Arc<AppConfig>,
        device_manager: DeviceManager,
        cache: Arc<SubtitleCache>,
        vad: Arc<dyn VadDetector>,
        asr: Arc<dyn AsrEngine>,
        translator: Arc<dyn Translator>,
        extractor: Arc<dyn AudioWindowExtractor>,
        events_tx: broadcast::Sender<SchedulerEvent>,
    ) -> Self {
        Self {
            inner: Arc::new(SchedulerShared {
                config,
                device_manager,
                cache,
                vad,
                asr,
                translator,
                extractor,
                events_tx,
                priority_gate: PriorityGate::new(),
                shutdown_token: CancellationToken::new(),
                sessions: Mutex::new(HashMap::new()),
                asr_covered: Mutex::new(HashMap::new()),
                full_movie_jobs: Mutex::new(HashMap::new()),
                movie_context: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<SchedulerEvent> {
        self.inner.events_tx.subscribe()
    }

    pub fn event_sender(&self) -> &broadcast::Sender<SchedulerEvent> {
        &self.inner.events_tx
    }

    pub fn config(&self) -> &Arc<AppConfig> {
        &self.inner.config
    }

    pub fn device_manager(&self) -> &DeviceManager {
        &self.inner.device_manager
    }

    pub fn cache(&self) -> &Arc<SubtitleCache> {
        &self.inner.cache
    }

    /// Pre-warms `VadDetector`, `AsrEngine`, and `Translator` concurrently and marks
    /// `DeviceManager::set_warmed_up(true)` once all three are ready.
    pub async fn warmup(&self) -> Result<(), SubError> {
        let vad_probe = vec![0.0_f32; 1600];
        let vad_fut = self.inner.vad.detect_speech(&vad_probe);
        let asr_fut = self.inner.asr.warmup();
        let trans_fut = self.inner.translator.warmup();

        let (vad_res, asr_res, trans_res) = tokio::join!(vad_fut, asr_fut, trans_fut);

        match vad_res {
            Ok(_) => {
                self.inner.device_manager.set_engine_health(
                    EngineKind::Vad,
                    EngineHealth {
                        ready: true,
                        active_device: ActiveDevice::Cpu,
                        detail: Some(format!("backend={}", self.inner.vad.name())),
                    },
                );
            }
            Err(err) => {
                self.inner.device_manager.set_engine_health(
                    EngineKind::Vad,
                    EngineHealth {
                        ready: false,
                        active_device: ActiveDevice::Cpu,
                        detail: Some(err.to_string()),
                    },
                );
                return Err(err);
            }
        }

        asr_res?;
        trans_res?;

        self.inner.device_manager.set_warmed_up(true);
        info!("LookaheadScheduler warmup completed for VAD, ASR, and Translator");
        Ok(())
    }

    /// Returns the number of queued or running Tier B background jobs for `media_id`.
    pub async fn active_background_jobs(&self, media_id: &str) -> usize {
        let gen_state = {
            let sessions = self.inner.sessions.lock().await;
            sessions.get(media_id).map(|s| Arc::clone(&s.gen_state))
        };
        let Some(state) = gen_state else {
            return 0;
        };
        state.pending_count.load(Ordering::SeqCst)
    }

    /// Cancels all active Tier A/Tier B work for `media_id` while retaining `asr_covered` metadata
    /// unless `invalidate_media` is called.
    pub async fn cancel_media(&self, media_id: &str) {
        let handle = {
            let mut sessions = self.inner.sessions.lock().await;
            if let Some(session) = sessions.get_mut(media_id) {
                session.cancel_token.cancel();
                session.active_generation = session.active_generation.saturating_add(1);
                session.cancel_token = self.inner.shutdown_token.child_token();
                session.gen_state = GenerationState::new(session.active_generation);
                session.worker_handle.take()
            } else {
                None
            }
        };

        if let Some(h) = handle {
            let _ = h.await;
        }
    }

    /// Cancels all active jobs for `media_id` and clears its in-memory ASR coverage state
    /// (for example after `/api/v1/cache/clear`).
    pub async fn invalidate_media(&self, media_id: Option<&str>) {
        match media_id {
            Some(id) => {
                let handle = {
                    let mut sessions = self.inner.sessions.lock().await;
                    sessions.remove(id).and_then(|mut s| {
                        s.cancel_token.cancel();
                        s.worker_handle.take()
                    })
                };
                let fm_handle = {
                    let mut jobs = self.inner.full_movie_jobs.lock().await;
                    jobs.remove(id).and_then(|mut j| {
                        j.cancel_token.cancel();
                        j.handle.take()
                    })
                };
                {
                    let mut asr_map = self.inner.asr_covered.lock().await;
                    asr_map.retain(|(m, _, _), _| m != id);
                }
                {
                    let mut ctx_map = self.inner.movie_context.lock().await;
                    ctx_map.remove(id);
                }
                if let Some(h) = handle {
                    let _ = h.await;
                }
                if let Some(h) = fm_handle {
                    let _ = h.await;
                }
            }
            None => {
                let handles: Vec<JoinHandle<()>> = {
                    let mut sessions = self.inner.sessions.lock().await;
                    sessions
                        .drain()
                        .filter_map(|(_, mut s)| {
                            s.cancel_token.cancel();
                            s.worker_handle.take()
                        })
                        .collect()
                };
                let fm_handles: Vec<JoinHandle<()>> = {
                    let mut jobs = self.inner.full_movie_jobs.lock().await;
                    jobs.drain()
                        .filter_map(|(_, mut j)| {
                            j.cancel_token.cancel();
                            j.handle.take()
                        })
                        .collect()
                };
                self.inner.asr_covered.lock().await.clear();
                self.inner.movie_context.lock().await.clear();
                for h in handles {
                    let _ = h.await;
                }
                for h in fm_handles {
                    let _ = h.await;
                }
            }
        }
    }

    /// Cancels all background lookahead tasks across all media and awaits clean termination.
    pub async fn shutdown(&self) {
        self.inner.shutdown_token.cancel();
        let handles: Vec<JoinHandle<()>> = {
            let mut sessions = self.inner.sessions.lock().await;
            sessions
                .drain()
                .filter_map(|(_, mut s)| {
                    s.cancel_token.cancel();
                    s.worker_handle.take()
                })
                .collect()
        };
        let fm_handles: Vec<JoinHandle<()>> = {
            let mut jobs = self.inner.full_movie_jobs.lock().await;
            jobs.drain()
                .filter_map(|(_, mut j)| {
                    j.cancel_token.cancel();
                    j.handle.take()
                })
                .collect()
        };
        for h in handles {
            let _ = h.await;
        }
        for h in fm_handles {
            let _ = h.await;
        }
    }

    /// Synchronizes playback/seek position `req.position_ms`:
    /// 1. Validates media & resolves tier config, glossary, and cache keys.
    /// 2. Cancels stale Tier B jobs if seeking outside `[anchor - 5s, anchor + 25s]` or changing profile.
    /// 3. Processes uncached Tier A `[T, clamp(T+20s))` immediately with `High` priority.
    /// 4. Queues uncached Tier B `[T+20s, clamp(T+180s))` 30s/35s-overlap background chunks.
    pub async fn sync_playback(&self, req: SyncRequest) -> Result<SyncResponse, SubError> {
        let media_id = req.media_id.trim().to_string();
        if media_id.is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }

        let media = self
            .inner
            .cache
            .get_media_async(media_id.clone())
            .await?
            .ok_or_else(|| {
                SubError::not_found(
                    "MEDIA_NOT_FOUND",
                    format!("media_id '{media_id}' is not registered"),
                )
            })?;

        let language = {
            let trimmed = req.language.trim();
            if trimmed.is_empty() {
                "ja".to_string()
            } else {
                trimmed.to_string()
            }
        };

        let tier_config = self.resolve_tier_config(req.tier, req.tier_config)?;
        let (glossary_entries, glossary_hash_val) =
            self.load_glossary(req.glossary_id.as_deref()).await?;
        let glossary_arc = Arc::new(glossary_entries);

        let asr_model_id = self.inner.asr.model_id().to_string();
        let trans_model_id = self.inner.translator.model_id(&tier_config);
        let cache_model_id = format!("{asr_model_id}::{trans_model_id}");
        let tier_warning = canonical_tier_warning(req.tier);

        let (generation, cancel_token, gen_state, stale_handle) = self
            .prepare_session(
                &media_id,
                req.position_ms,
                &language,
                req.tier,
                &cache_model_id,
                &glossary_hash_val,
            )
            .await;

        if let Some(h) = stale_handle {
            // Stale worker's cancel_token is already cancelled; wait briefly or detach cleanly
            // without blocking Tier A if an external driver isn't cancel-cooperative.
            tokio::spawn(async move {
                let _ = h.await;
            });
        }

        self.inner.emit_event(SchedulerEvent::TierWarningEmitted {
            media_id: media_id.clone(),
            warning: tier_warning.clone(),
        });

        let mut scheduled_jobs: usize = 0;

        // ---------------------------------------------------------------------
        // Tier A (Hot Window): [T_ms, clamp(T_ms + 20_000))
        // ---------------------------------------------------------------------
        let tier_a_range = plan_tier_a_range(req.position_ms, media.duration_ms);
        let cache_hit = if let Some(range_a) = tier_a_range {
            let uncached_a = self
                .inner
                .cache
                .uncached_subranges_async(
                    media_id.clone(),
                    range_a.start_ms,
                    range_a.end_ms,
                    language.clone(),
                    req.tier,
                    cache_model_id.clone(),
                    glossary_hash_val.clone(),
                )
                .await?;

            if uncached_a.is_empty() {
                true
            } else {
                for sub in uncached_a {
                    scheduled_jobs += 1;
                    let audio_window = tier_a_audio_window(sub, media.duration_ms);
                    match self
                        .inner
                        .execute_window_job(
                            &media,
                            sub,
                            audio_window,
                            &language,
                            req.tier,
                            &tier_config,
                            &asr_model_id,
                            &cache_model_id,
                            &glossary_arc,
                            &glossary_hash_val,
                            JobPriority::High,
                            &cancel_token,
                        )
                        .await
                    {
                        Ok(()) => {}
                        Err(PipelineAbort::Cancelled) => {
                            return Err(SubError::unavailable(
                                "SYNC_CANCELLED",
                                "playback sync was superseded by a newer seek or shutdown",
                                true,
                            ));
                        }
                        Err(PipelineAbort::Failed(err)) => {
                            let (_, env) = err.to_http_status_and_envelope();
                            self.inner.emit_event(SchedulerEvent::JobError {
                                media_id: media_id.clone(),
                                code: env.error.code,
                                message: env.error.message,
                                retryable: env.error.retryable,
                            });
                            return Err(err);
                        }
                    }
                }
                false
            }
        } else {
            false
        };

        // ---------------------------------------------------------------------
        // Tier B (Deep Lookahead >= 3 Minutes): [T_ms + 20_000, clamp(T_ms + 180_000))
        // ---------------------------------------------------------------------
        let tier_b_chunks = plan_tier_b_chunks(req.position_ms, media.duration_ms);
        if !tier_b_chunks.is_empty() && !cancel_token.is_cancelled() {
            let mut queued_jobs: Vec<TierBJob> = Vec::new();
            for chunk in tier_b_chunks {
                let uncached_subs = self
                    .inner
                    .cache
                    .uncached_subranges_async(
                        media_id.clone(),
                        chunk.start_ms,
                        chunk.end_ms,
                        language.clone(),
                        req.tier,
                        cache_model_id.clone(),
                        glossary_hash_val.clone(),
                    )
                    .await?;

                for sub in uncached_subs {
                    let audio_window = tier_b_audio_window(sub, media.duration_ms);
                    queued_jobs.push(TierBJob {
                        owned: sub,
                        audio_window,
                        media: media.clone(),
                        language: language.clone(),
                        tier: req.tier,
                        tier_config: tier_config.clone(),
                        asr_model_id: asr_model_id.clone(),
                        cache_model_id: cache_model_id.clone(),
                        glossary: Arc::clone(&glossary_arc),
                        glossary_hash: glossary_hash_val.clone(),
                    });
                }
            }

            if !queued_jobs.is_empty() {
                let mut added_ranges: Vec<TimeRangeMs> = Vec::new();
                {
                    let mut q_guard = gen_state.queue.lock().await;
                    if gen_state.generation == generation && !cancel_token.is_cancelled() {
                        for job in queued_jobs {
                            let key = (job.owned.start_ms, job.owned.end_ms);
                            if !q_guard.jobs.contains_key(&key) && !q_guard.in_flight.contains(&key)
                            {
                                let range = job.owned;
                                q_guard.jobs.insert(key, job);
                                gen_state.pending_count.fetch_add(1, Ordering::SeqCst);
                                added_ranges.push(range);
                            }
                        }
                        if !added_ranges.is_empty() {
                            gen_state.notify.notify_one();
                        }
                    }
                }

                for range in added_ranges {
                    scheduled_jobs += 1;
                    self.inner.emit_event(SchedulerEvent::WindowProgress {
                        media_id: media_id.clone(),
                        priority: JobPriority::Background.as_str().to_string(),
                        range,
                        status: "queued".to_string(),
                    });
                }
            }
        }

        // Fetch Tier A cues and full coverage from SQLite cache
        let cues = if let Some(range_a) = tier_a_range {
            self.inner
                .cache
                .query_cues_async(
                    media_id.clone(),
                    language.clone(),
                    req.tier,
                    Some(cache_model_id.clone()),
                    Some(glossary_hash_val.clone()),
                    range_a.start_ms,
                    range_a.end_ms,
                )
                .await?
        } else {
            Vec::new()
        };

        let coverage = self
            .inner
            .cache
            .get_coverage_async(
                media_id.clone(),
                language,
                req.tier,
                cache_model_id,
                glossary_hash_val,
            )
            .await?;

        Ok(SyncResponse {
            media_id,
            position_ms: req.position_ms,
            duration_ms: media.duration_ms,
            cues,
            coverage,
            tier_warning,
            scheduled_jobs,
            cache_hit,
        })
    }

    pub(crate) fn resolve_tier_config(
        &self,
        tier: TranslationTier,
        provided: Option<TierConfig>,
    ) -> Result<TierConfig, SubError> {
        match (tier, provided) {
            (req_tier, Some(cfg)) => {
                if cfg.tier() != req_tier {
                    return Err(SubError::invalid_input(
                        "TIER_CONFIG_MISMATCH",
                        format!(
                            "sync request tier '{}' does not match tier_config '{}'",
                            req_tier.as_str(),
                            cfg.tier().as_str()
                        ),
                    ));
                }
                if let TierConfig::UserLlmApi { model, api_key, .. } = &cfg {
                    if model.trim().is_empty() || api_key.trim().is_empty() {
                        return Err(SubError::invalid_input(
                            "INVALID_USER_LLM_CONFIG",
                            "user_llm_api tier_config requires non-empty model and api_key",
                        ));
                    }
                }
                Ok(cfg)
            }
            (TranslationTier::LocalGguf, None) => Ok(TierConfig::LocalGguf {
                model_id: None,
                model_path: self
                    .inner
                    .config
                    .gguf_model_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                context_size: Some(self.inner.config.gguf_context_size),
                system_prompt_override: None,
            }),
            (TranslationTier::UserLlmApi, None) => Err(SubError::invalid_input(
                "MISSING_USER_LLM_CONFIG",
                "user_llm_api requires tier_config with provider, model, and api_key",
            )),
            (TranslationTier::TraditionalMt, None) => Ok(TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Google,
                api_key: None,
                base_url: None,
            }),
        }
    }

    pub(crate) async fn load_glossary(
        &self,
        glossary_id: Option<&str>,
    ) -> Result<(Vec<GlossaryEntry>, String), SubError> {
        let Some(gid) = glossary_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok((Vec::new(), glossary_hash(&[])));
        };

        let gid_owned = gid.to_string();
        let found = self
            .inner
            .cache
            .run_blocking(move |c| c.get_glossary_with_hash(&gid_owned))
            .await?;

        match found {
            Some((doc, hash)) => Ok((doc.entries, hash)),
            None if gid.eq_ignore_ascii_case("default") => Ok((Vec::new(), glossary_hash(&[]))),
            None => Err(SubError::not_found(
                "GLOSSARY_NOT_FOUND",
                format!("glossary '{gid}' not found"),
            )),
        }
    }

    async fn prepare_session(
        &self,
        media_id: &str,
        position_ms: u64,
        language: &str,
        tier: TranslationTier,
        model_id: &str,
        glossary_hash_val: &str,
    ) -> (
        u64,
        CancellationToken,
        Arc<GenerationState>,
        Option<JoinHandle<()>>,
    ) {
        let mut sessions = self.inner.sessions.lock().await;
        if let Some(session) = sessions.get_mut(media_id) {
            let min_keep = session.anchor_ms.saturating_sub(SEEK_KEEP_BEHIND_MS);
            let max_keep = session.anchor_ms.saturating_add(SEEK_KEEP_AHEAD_MS);
            let in_window = position_ms >= min_keep && position_ms <= max_keep;
            let same_profile = session.language == language
                && session.tier == tier
                && session.model_id == model_id
                && session.glossary_hash == glossary_hash_val;

            if in_window && same_profile && !session.cancel_token.is_cancelled() {
                if position_ms > session.anchor_ms {
                    session.anchor_ms = position_ms;
                }
                if session.worker_handle.is_none() {
                    let handle = spawn_tier_b_worker(
                        Arc::clone(&self.inner),
                        media_id.to_string(),
                        session.cancel_token.clone(),
                        Arc::clone(&session.gen_state),
                    );
                    session.worker_handle = Some(handle);
                }
                return (
                    session.active_generation,
                    session.cancel_token.clone(),
                    Arc::clone(&session.gen_state),
                    None,
                );
            }

            // Seek jumped outside active window or profile changed -> cancel stale Tier B
            session.cancel_token.cancel();
            let old_handle = session.worker_handle.take();
            session.active_generation = session.active_generation.saturating_add(1);
            session.anchor_ms = position_ms;
            session.language = language.to_string();
            session.tier = tier;
            session.model_id = model_id.to_string();
            session.glossary_hash = glossary_hash_val.to_string();
            session.cancel_token = self.inner.shutdown_token.child_token();
            let gen_id = session.active_generation;
            let gen_state = GenerationState::new(gen_id);
            session.gen_state = Arc::clone(&gen_state);
            let handle = spawn_tier_b_worker(
                Arc::clone(&self.inner),
                media_id.to_string(),
                session.cancel_token.clone(),
                Arc::clone(&gen_state),
            );
            session.worker_handle = Some(handle);
            return (gen_id, session.cancel_token.clone(), gen_state, old_handle);
        }

        let cancel_token = self.inner.shutdown_token.child_token();
        let gen_state = GenerationState::new(1);
        let handle = spawn_tier_b_worker(
            Arc::clone(&self.inner),
            media_id.to_string(),
            cancel_token.clone(),
            Arc::clone(&gen_state),
        );
        sessions.insert(
            media_id.to_string(),
            MediaSession {
                active_generation: 1,
                anchor_ms: position_ms,
                language: language.to_string(),
                tier,
                model_id: model_id.to_string(),
                glossary_hash: glossary_hash_val.to_string(),
                cancel_token: cancel_token.clone(),
                gen_state: Arc::clone(&gen_state),
                worker_handle: Some(handle),
            },
        );
        (1, cancel_token, gen_state, None)
    }
}

fn spawn_tier_b_worker(
    inner: Arc<SchedulerShared>,
    media_id: String,
    cancel_token: CancellationToken,
    gen_state: Arc<GenerationState>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            if cancel_token.is_cancelled() {
                break;
            }

            let next_job = {
                let mut q = gen_state.queue.lock().await;
                if let Some((&key, _)) = q.jobs.iter().next() {
                    let job = q.jobs.remove(&key).expect("key exists");
                    q.in_flight.insert(key);
                    Some((key, job))
                } else {
                    None
                }
            };

            let Some((key, job)) = next_job else {
                // Register waiter BEFORE checking queue so no notify_one() is ever missed
                let notified = gen_state.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                {
                    let q = gen_state.queue.lock().await;
                    if !q.jobs.is_empty() {
                        continue;
                    }
                }
                tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => break,
                    _ = &mut notified => continue,
                }
            };

            // Re-check uncached subranges inside `job.owned` right before running,
            // in case Tier A or an earlier call already filled part/all of it.
            let subranges_res = inner
                .cache
                .uncached_subranges_async(
                    media_id.clone(),
                    job.owned.start_ms,
                    job.owned.end_ms,
                    job.language.clone(),
                    job.tier,
                    job.cache_model_id.clone(),
                    job.glossary_hash.clone(),
                )
                .await;

            match subranges_res {
                Ok(subs) if subs.is_empty() => {
                    debug!(
                        media_id = %media_id,
                        range = ?job.owned,
                        "Tier B chunk already cached; skipping"
                    );
                }
                Ok(subs) => {
                    for sub in subs {
                        if cancel_token.is_cancelled() {
                            break;
                        }
                        let audio_win = if sub == job.owned {
                            job.audio_window
                        } else {
                            tier_b_audio_window(sub, job.media.duration_ms)
                        };
                        match inner
                            .execute_window_job(
                                &job.media,
                                sub,
                                audio_win,
                                &job.language,
                                job.tier,
                                &job.tier_config,
                                &job.asr_model_id,
                                &job.cache_model_id,
                                &job.glossary,
                                &job.glossary_hash,
                                JobPriority::Background,
                                &cancel_token,
                            )
                            .await
                        {
                            Ok(()) => {}
                            Err(PipelineAbort::Cancelled) => break,
                            Err(PipelineAbort::Failed(err)) => {
                                warn!(
                                    media_id = %media_id,
                                    range = ?sub,
                                    error = %err,
                                    "Tier B background chunk failed"
                                );
                                let (_, env) = err.to_http_status_and_envelope();
                                inner.emit_event(SchedulerEvent::JobError {
                                    media_id: media_id.clone(),
                                    code: env.error.code,
                                    message: env.error.message,
                                    retryable: env.error.retryable,
                                });
                            }
                        }
                    }
                }
                Err(err) => {
                    warn!(
                        media_id = %media_id,
                        error = %err,
                        "Tier B failed querying uncached_subranges"
                    );
                    let (_, env) = err.to_http_status_and_envelope();
                    inner.emit_event(SchedulerEvent::JobError {
                        media_id: media_id.clone(),
                        code: env.error.code,
                        message: env.error.message,
                        retryable: env.error.retryable,
                    });
                }
            }

            {
                let mut q = gen_state.queue.lock().await;
                q.in_flight.remove(&key);
                gen_state.pending_count.fetch_sub(1, Ordering::SeqCst);
            }
        }

        // Clean up remaining count if cancelled
        let mut q = gen_state.queue.lock().await;
        q.jobs.clear();
        q.in_flight.clear();
        gen_state.pending_count.store(0, Ordering::SeqCst);
    })
}

impl SchedulerShared {
    pub(crate) fn emit_event(&self, event: SchedulerEvent) {
        let _ = self.events_tx.send(event);
    }

    pub(crate) async fn run_cancellable<F, T>(
        &self,
        cancel_token: &CancellationToken,
        fut: F,
    ) -> Result<T, PipelineAbort>
    where
        F: std::future::Future<Output = Result<T, SubError>>,
    {
        tokio::select! {
            biased;
            _ = cancel_token.cancelled() => Err(PipelineAbort::Cancelled),
            res = fut => res.map_err(PipelineAbort::Failed),
        }
    }

    pub(crate) async fn acquire_gate_cancellable(
        &self,
        priority: JobPriority,
        cancel_token: &CancellationToken,
    ) -> Result<crate::priority::PriorityPermit, PipelineAbort> {
        self.priority_gate
            .acquire(priority, cancel_token)
            .await
            .ok_or(PipelineAbort::Cancelled)
    }

    pub(crate) async fn is_asr_range_covered(
        &self,
        media_id: &str,
        language: &str,
        asr_model_id: &str,
        range: TimeRangeMs,
    ) -> Option<bool> {
        let map = self.asr_covered.lock().await;
        let key = (
            media_id.to_string(),
            language.to_string(),
            asr_model_id.to_string(),
        );
        let entries = map.get(&key)?;
        let covered_ranges: Vec<TimeRangeMs> = entries.iter().map(|e| e.range).collect();
        if subtract_ranges(range, &covered_ranges).is_empty() {
            let had_segments = entries
                .iter()
                .any(|e| e.range.overlaps(&range) && e.had_segments);
            Some(had_segments)
        } else {
            None
        }
    }

    pub(crate) async fn record_asr_covered(
        &self,
        media_id: &str,
        language: &str,
        asr_model_id: &str,
        range: TimeRangeMs,
        had_segments: bool,
    ) {
        if range.is_empty() {
            return;
        }
        let mut map = self.asr_covered.lock().await;
        let key = (
            media_id.to_string(),
            language.to_string(),
            asr_model_id.to_string(),
        );
        map.entry(key).or_default().push(AsrCoverageEntry {
            range,
            had_segments,
        });
    }

    async fn clear_asr_covered_range(&self, media_id: &str, language: &str, asr_model_id: &str) {
        let mut map = self.asr_covered.lock().await;
        let key = (
            media_id.to_string(),
            language.to_string(),
            asr_model_id.to_string(),
        );
        map.remove(&key);
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_window_job(
        &self,
        media: &MediaInfo,
        owned_range: TimeRangeMs,
        audio_window: TimeRangeMs,
        language: &str,
        tier: TranslationTier,
        tier_config: &TierConfig,
        asr_model_id: &str,
        cache_model_id: &str,
        glossary: &Arc<Vec<GlossaryEntry>>,
        glossary_hash_val: &str,
        priority: JobPriority,
        cancel_token: &CancellationToken,
    ) -> Result<(), PipelineAbort> {
        if owned_range.is_empty() || audio_window.is_empty() {
            return Ok(());
        }
        if cancel_token.is_cancelled() {
            return Err(PipelineAbort::Cancelled);
        }

        self.emit_event(SchedulerEvent::WindowProgress {
            media_id: media.media_id.clone(),
            priority: priority.as_str().to_string(),
            range: owned_range,
            status: "running".to_string(),
        });

        let result = self
            .execute_window_job_inner(
                media,
                owned_range,
                audio_window,
                language,
                tier,
                tier_config,
                asr_model_id,
                cache_model_id,
                glossary,
                glossary_hash_val,
                priority,
                cancel_token,
            )
            .await;

        match &result {
            Ok(()) => {
                self.emit_event(SchedulerEvent::WindowProgress {
                    media_id: media.media_id.clone(),
                    priority: priority.as_str().to_string(),
                    range: owned_range,
                    status: "completed".to_string(),
                });
            }
            Err(PipelineAbort::Cancelled) => {
                self.emit_event(SchedulerEvent::WindowProgress {
                    media_id: media.media_id.clone(),
                    priority: priority.as_str().to_string(),
                    range: owned_range,
                    status: "cancelled".to_string(),
                });
            }
            Err(PipelineAbort::Failed(_)) => {
                self.emit_event(SchedulerEvent::WindowProgress {
                    media_id: media.media_id.clone(),
                    priority: priority.as_str().to_string(),
                    range: owned_range,
                    status: "failed".to_string(),
                });
            }
        }

        result
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_window_job_inner(
        &self,
        media: &MediaInfo,
        owned_range: TimeRangeMs,
        audio_window: TimeRangeMs,
        language: &str,
        tier: TranslationTier,
        tier_config: &TierConfig,
        asr_model_id: &str,
        cache_model_id: &str,
        glossary: &Arc<Vec<GlossaryEntry>>,
        glossary_hash_val: &str,
        priority: JobPriority,
        cancel_token: &CancellationToken,
    ) -> Result<(), PipelineAbort> {
        // 1. Obtain ASR segments (reusing SQLite ASR cache if this range was already transcribed)
        let mut asr_segments: Option<Vec<AsrSegment>> = None;
        if let Some(had_segments) = self
            .is_asr_range_covered(&media.media_id, language, asr_model_id, owned_range)
            .await
        {
            let cached = self
                .run_cancellable(
                    cancel_token,
                    self.cache.query_asr_segments_async(
                        media.media_id.clone(),
                        language.to_string(),
                        asr_model_id.to_string(),
                        audio_window.start_ms,
                        audio_window.end_ms,
                    ),
                )
                .await?;
            if !had_segments || !cached.is_empty() {
                asr_segments = Some(cached);
            } else {
                // External clear_cache wiped SQLite while in-memory map stayed -> reset and re-run.
                self.clear_asr_covered_range(&media.media_id, language, asr_model_id)
                    .await;
            }
        }

        let segments = match asr_segments {
            Some(segs) => segs,
            None => {
                // If Tier B and Tier A is waiting, yield BEFORE starting ffmpeg extraction
                if priority == JobPriority::Background && self.priority_gate.has_high_waiters() {
                    let permit = self
                        .acquire_gate_cancellable(priority, cancel_token)
                        .await?;
                    drop(permit);
                }

                let raw_pcm = self
                    .run_cancellable(
                        cancel_token,
                        self.extractor.extract_pcm_16k(
                            media,
                            audio_window.start_ms,
                            audio_window.end_ms,
                        ),
                    )
                    .await?;

                if raw_pcm.is_empty() {
                    self.record_asr_covered(
                        &media.media_id,
                        language,
                        asr_model_id,
                        owned_range,
                        false,
                    )
                    .await;
                    Vec::new()
                } else {
                    // Phase 2: DSP speech isolation + VAD (releases gate after phase)
                    let vad_permit = self
                        .acquire_gate_cancellable(priority, cancel_token)
                        .await?;
                    let (clean_pcm, speech_ranges) = self
                        .run_cancellable(
                            cancel_token,
                            isolate_and_detect_speech(&*self.vad, &raw_pcm),
                        )
                        .await?;
                    drop(vad_permit);

                    if speech_ranges.is_empty() {
                        self.record_asr_covered(
                            &media.media_id,
                            language,
                            asr_model_id,
                            owned_range,
                            false,
                        )
                        .await;
                        Vec::new()
                    } else {
                        // Phase 3: ASR (releases gate after phase so Tier A can preempt before translation)
                        let asr_permit = self
                            .acquire_gate_cancellable(priority, cancel_token)
                            .await?;
                        let segs = self
                            .run_cancellable(
                                cancel_token,
                                self.asr.transcribe_chunk(
                                    &clean_pcm,
                                    &speech_ranges,
                                    audio_window.start_ms,
                                    language,
                                ),
                            )
                            .await?;
                        drop(asr_permit);

                        let owned_asr: Vec<AsrSegment> = segs
                            .iter()
                            .filter(|s| asr_midpoint_in_range(s, owned_range))
                            .cloned()
                            .collect();

                        if !owned_asr.is_empty() {
                            self.run_cancellable(
                                cancel_token,
                                self.cache.upsert_asr_segments_async(
                                    media.media_id.clone(),
                                    language.to_string(),
                                    asr_model_id.to_string(),
                                    owned_asr,
                                ),
                            )
                            .await?;
                            self.record_asr_covered(
                                &media.media_id,
                                language,
                                asr_model_id,
                                owned_range,
                                true,
                            )
                            .await;
                        } else {
                            self.record_asr_covered(
                                &media.media_id,
                                language,
                                asr_model_id,
                                owned_range,
                                false,
                            )
                            .await;
                        }

                        segs
                    }
                }
            }
        };

        // 2. Translate if non-empty ASR segments exist; otherwise mark silence/non-speech covered
        let owned_cues = if segments.is_empty() {
            Vec::new()
        } else {
            let context_before = if owned_range.start_ms > 0 {
                let mut prior = self
                    .run_cancellable(
                        cancel_token,
                        self.cache.query_cues_async(
                            media.media_id.clone(),
                            language.to_string(),
                            tier,
                            Some(cache_model_id.to_string()),
                            Some(glossary_hash_val.to_string()),
                            0,
                            owned_range.start_ms,
                        ),
                    )
                    .await?;
                prior.retain(|c| {
                    TimeRangeMs::new(c.start_ms, c.end_ms).midpoint_ms() < owned_range.start_ms
                });
                if prior.len() > MAX_SLIDING_CONTEXT_CUES {
                    prior.split_off(prior.len() - MAX_SLIDING_CONTEXT_CUES)
                } else {
                    prior
                }
            } else {
                Vec::new()
            };

            let (effective_glossary, effective_tier_config) = {
                let maybe_ctx = self
                    .movie_context
                    .lock()
                    .await
                    .get(&media.media_id)
                    .cloned();
                if let Some(ctx) = maybe_ctx {
                    let merged = sub_translate::merge_glossaries(glossary.as_ref(), &ctx.glossary);
                    let summary_opt =
                        (!ctx.summary.trim().is_empty()).then_some(ctx.summary.as_str());
                    let cfg = match tier_config {
                        TierConfig::LocalGguf {
                            model_id,
                            model_path,
                            context_size,
                            system_prompt_override,
                        } => TierConfig::LocalGguf {
                            model_id: model_id.clone(),
                            model_path: model_path.clone(),
                            context_size: *context_size,
                            system_prompt_override: sub_translate::build_enriched_system_prompt(
                                system_prompt_override.as_deref(),
                                summary_opt,
                            )
                            .or_else(|| system_prompt_override.clone()),
                        },
                        other => other.clone(),
                    };
                    (merged, cfg)
                } else {
                    (glossary.as_ref().clone(), tier_config.clone())
                }
            };

            let translate_permit = self
                .acquire_gate_cancellable(priority, cancel_token)
                .await?;
            let resp = self
                .run_cancellable(
                    cancel_token,
                    self.translator.translate_batch(TranslateRequest {
                        media_id: media.media_id.clone(),
                        cues: segments,
                        context_before,
                        glossary: effective_glossary,
                        source_lang: language.to_string(),
                        target_lang: "vi".to_string(),
                        tier_config: effective_tier_config,
                    }),
                )
                .await?;
            drop(translate_permit);

            // Overlap deduplication: persist/emit ONLY cues whose midpoint lies inside owned_range
            resp.cues
                .into_iter()
                .filter(|cue| cue_midpoint_in_range(cue, owned_range))
                .collect()
        };

        if cancel_token.is_cancelled() {
            return Err(PipelineAbort::Cancelled);
        }

        // 3. Persist cues (superseding any overlapping partial boundary cues) + coverage atomically
        self.cache
            .upsert_cues_and_coverage_async(
                media.media_id.clone(),
                language.to_string(),
                tier,
                cache_model_id.to_string(),
                glossary_hash_val.to_string(),
                owned_cues.clone(),
                Some(owned_range),
            )
            .await
            .map_err(PipelineAbort::Failed)?;

        for cue in owned_cues {
            self.emit_event(SchedulerEvent::CueReady {
                media_id: media.media_id.clone(),
                cue,
            });
        }

        let updated_coverage = self
            .cache
            .get_coverage_async(
                media.media_id.clone(),
                language.to_string(),
                tier,
                cache_model_id.to_string(),
                glossary_hash_val.to_string(),
            )
            .await
            .map_err(PipelineAbort::Failed)?;

        self.emit_event(SchedulerEvent::CoverageUpdated {
            media_id: media.media_id.clone(),
            tier,
            language: language.to_string(),
            coverage: updated_coverage,
        });

        Ok(())
    }
}
