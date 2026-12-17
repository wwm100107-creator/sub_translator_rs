use std::sync::Arc;

use sub_audio::isolate_and_detect_speech;
use sub_translate::{
    build_enriched_system_prompt, coalesce_asr_segments, merge_glossaries, MovieContextAnalysis,
    TranslateRequest, DEFAULT_COALESCE_MAX_GAP_MS,
};
use sub_types::{
    AsrSegment, FullMoviePhase, FullMovieStartRequest, FullMovieStatus, GlossaryEntry, MediaInfo,
    SchedulerEvent, SubError, SubtitleCue, TierConfig, TimeRangeMs, TranslationTier,
};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::priority::JobPriority;
use crate::scheduler::{
    asr_midpoint_in_range, padded_audio_window, LookaheadScheduler, PipelineAbort, SchedulerShared,
    MAX_SLIDING_CONTEXT_CUES,
};

pub const FULL_MOVIE_ASR_CHUNK_MS: u64 = 60_000;
pub const FULL_MOVIE_TRANSLATE_BATCH_SIZE: usize = 4;

pub(crate) struct FullMovieJobEntry {
    pub(crate) status: FullMovieStatus,
    pub(crate) language: String,
    pub(crate) tier: TranslationTier,
    pub(crate) cache_model_id: String,
    pub(crate) glossary_hash: String,
    pub(crate) cancel_token: CancellationToken,
    pub(crate) handle: Option<JoinHandle<()>>,
}

impl LookaheadScheduler {
    /// Starts (or resumes) the two-phase Full-Movie background pipeline for `req.media_id`:
    /// Phase 1: Full-movie 60s chunked VAD + ASR persisted to SQLite (resumable, preemptible).
    /// Phase 2: Whole-movie context/pronoun analysis using representative transcript samples.
    /// Phase 3: Full sequential 4-sentence Vietnamese translation & emotional polish saved under
    /// the same cache key as `sync_playback` so any seek returns in ~0ms.
    pub async fn start_full_movie(
        &self,
        req: FullMovieStartRequest,
    ) -> Result<FullMovieStatus, SubError> {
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

        let duration_ms = match media.duration_ms {
            Some(d) if d > 0 => d,
            _ => {
                return Err(SubError::invalid_input(
                    "UNKNOWN_MEDIA_DURATION",
                    "full-movie translation requires a finite video/HLS duration (live unbounded streams are not supported)",
                ));
            }
        };

        let language = {
            let trimmed = req.language.trim();
            if trimmed.is_empty() {
                "ja".to_string()
            } else {
                trimmed.to_string()
            }
        };

        let tier_config = self.resolve_tier_config(req.tier, req.tier_config)?;
        let (user_glossary, glossary_hash_val) =
            self.load_glossary(req.glossary_id.as_deref()).await?;

        let asr_model_id = self.inner.asr.model_id().to_string();
        let trans_model_id = self.inner.translator.model_id(&tier_config);
        let cache_model_id = format!("{asr_model_id}::{trans_model_id}");

        // Check if already completely cached in SQLite!
        let missing_full = self
            .inner
            .cache
            .uncached_subranges_async(
                media_id.clone(),
                0,
                duration_ms,
                language.clone(),
                req.tier,
                cache_model_id.clone(),
                glossary_hash_val.clone(),
            )
            .await?;

        if missing_full.is_empty() {
            let existing_ctx = {
                let map = self.inner.movie_context.lock().await;
                map.get(&media_id)
                    .map(|c| c.summary.clone())
                    .filter(|s| !s.is_empty())
            };
            let cues = self
                .inner
                .cache
                .query_cues_async(
                    media_id.clone(),
                    language.clone(),
                    req.tier,
                    Some(cache_model_id.clone()),
                    Some(glossary_hash_val.clone()),
                    0,
                    duration_ms,
                )
                .await?;
            let done_status = FullMovieStatus {
                media_id: media_id.clone(),
                phase: FullMoviePhase::Completed,
                active: false,
                duration_ms: Some(duration_ms),
                asr_done_ms: duration_ms,
                translated_done_ms: duration_ms,
                total_segments: cues.len(),
                translated_segments: cues.len(),
                auto_context_summary: existing_ctx,
                error: None,
                percent_complete: 100,
            };
            {
                let mut jobs = self.inner.full_movie_jobs.lock().await;
                jobs.insert(
                    media_id.clone(),
                    FullMovieJobEntry {
                        status: done_status.clone(),
                        language,
                        tier: req.tier,
                        cache_model_id,
                        glossary_hash: glossary_hash_val,
                        cancel_token: self.inner.shutdown_token.child_token(),
                        handle: None,
                    },
                );
            }
            self.inner.emit_event(SchedulerEvent::FullMovieProgress {
                media_id,
                status: done_status.clone(),
            });
            return Ok(done_status);
        }

        // If an identical job is already actively running, return its current status idempotently
        let old_handle = {
            let mut jobs = self.inner.full_movie_jobs.lock().await;
            if let Some(existing) = jobs.get(&media_id) {
                if existing.status.active
                    && existing.language == language
                    && existing.tier == req.tier
                    && existing.cache_model_id == cache_model_id
                    && existing.glossary_hash == glossary_hash_val
                    && !existing.cancel_token.is_cancelled()
                {
                    return Ok(existing.status.clone());
                }
            }
            jobs.remove(&media_id).and_then(|mut old| {
                old.cancel_token.cancel();
                old.handle.take()
            })
        };

        if let Some(h) = old_handle {
            tokio::spawn(async move {
                let _ = h.await;
            });
        }

        let cancel_token = self.inner.shutdown_token.child_token();
        let initial_status = FullMovieStatus {
            media_id: media_id.clone(),
            phase: FullMoviePhase::Transcribing,
            active: true,
            duration_ms: Some(duration_ms),
            asr_done_ms: 0,
            translated_done_ms: 0,
            total_segments: 0,
            translated_segments: 0,
            auto_context_summary: None,
            error: None,
            percent_complete: 0,
        };

        let shared = Arc::clone(&self.inner);
        let worker_cancel = cancel_token.clone();
        let worker_media_id = media_id.clone();
        let worker_lang = language.clone();
        let worker_cache_model = cache_model_id.clone();
        let worker_ghash = glossary_hash_val.clone();

        let handle = tokio::spawn(async move {
            run_full_movie_pipeline(
                shared,
                media,
                duration_ms,
                worker_lang,
                req.tier,
                tier_config,
                asr_model_id,
                worker_cache_model,
                user_glossary,
                worker_ghash,
                worker_cancel,
            )
            .await;
            debug!(media_id = %worker_media_id, "Full-movie background worker exited");
        });

        {
            let mut jobs = self.inner.full_movie_jobs.lock().await;
            jobs.insert(
                media_id.clone(),
                FullMovieJobEntry {
                    status: initial_status.clone(),
                    language,
                    tier: req.tier,
                    cache_model_id,
                    glossary_hash: glossary_hash_val,
                    cancel_token,
                    handle: Some(handle),
                },
            );
        }

        self.inner.emit_event(SchedulerEvent::FullMovieProgress {
            media_id,
            status: initial_status.clone(),
        });
        Ok(initial_status)
    }

    /// Pauses an active full-movie background worker cleanly while preserving all
    /// SQLite ASR segments and translated cues so resuming picks up seamlessly.
    pub async fn pause_full_movie(&self, media_id: &str) -> Result<FullMovieStatus, SubError> {
        let media_id = media_id.trim().to_string();
        if media_id.is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }

        let (handle, status) = {
            let mut jobs = self.inner.full_movie_jobs.lock().await;
            if let Some(entry) = jobs.get_mut(&media_id) {
                entry.cancel_token.cancel();
                let h = entry.handle.take();
                if entry.status.active {
                    entry.status.active = false;
                    entry.status.phase = FullMoviePhase::Paused;
                }
                (h, Some(entry.status.clone()))
            } else {
                (None, None)
            }
        };

        if let Some(h) = handle {
            tokio::spawn(async move {
                let _ = h.await;
            });
        }

        if let Some(st) = status {
            self.inner.emit_event(SchedulerEvent::FullMovieProgress {
                media_id,
                status: st.clone(),
            });
            return Ok(st);
        }

        self.full_movie_status(&media_id).await
    }

    /// Returns the latest `FullMovieStatus` for `media_id`.
    pub async fn full_movie_status(&self, media_id: &str) -> Result<FullMovieStatus, SubError> {
        let media_id = media_id.trim().to_string();
        if media_id.is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }

        {
            let jobs = self.inner.full_movie_jobs.lock().await;
            if let Some(entry) = jobs.get(&media_id) {
                return Ok(entry.status.clone());
            }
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

        Ok(FullMovieStatus::idle(media_id, media.duration_ms))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_full_movie_pipeline(
    shared: Arc<SchedulerShared>,
    media: MediaInfo,
    duration_ms: u64,
    language: String,
    tier: TranslationTier,
    tier_config: TierConfig,
    asr_model_id: String,
    cache_model_id: String,
    user_glossary: Vec<GlossaryEntry>,
    glossary_hash_val: String,
    cancel_token: CancellationToken,
) {
    let media_id = media.media_id.clone();

    let res = run_full_movie_pipeline_inner(
        &shared,
        &media,
        duration_ms,
        &language,
        tier,
        &tier_config,
        &asr_model_id,
        &cache_model_id,
        &user_glossary,
        &glossary_hash_val,
        &cancel_token,
    )
    .await;

    match res {
        Ok(()) => {
            update_full_movie_status(&shared, &media_id, |st| {
                st.phase = FullMoviePhase::Completed;
                st.active = false;
                st.asr_done_ms = duration_ms;
                st.translated_done_ms = duration_ms;
                st.percent_complete = 100;
                st.error = None;
            })
            .await;
            info!(media_id = %media_id, duration_ms, "Full-movie 2-phase translation completed 100%");
        }
        Err(PipelineAbort::Cancelled) => {
            update_full_movie_status(&shared, &media_id, |st| {
                if st.phase != FullMoviePhase::Completed {
                    st.phase = FullMoviePhase::Paused;
                    st.active = false;
                }
            })
            .await;
            info!(media_id = %media_id, "Full-movie background worker paused/cancelled");
        }
        Err(PipelineAbort::Failed(err)) => {
            let msg = err.to_string();
            warn!(media_id = %media_id, error = %msg, "Full-movie background worker failed");
            update_full_movie_status(&shared, &media_id, |st| {
                st.phase = FullMoviePhase::Failed;
                st.active = false;
                st.error = Some(msg.clone());
            })
            .await;
            let (_, env) = err.to_http_status_and_envelope();
            shared.emit_event(SchedulerEvent::JobError {
                media_id,
                code: env.error.code,
                message: env.error.message,
                retryable: env.error.retryable,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_full_movie_pipeline_inner(
    shared: &Arc<SchedulerShared>,
    media: &MediaInfo,
    duration_ms: u64,
    language: &str,
    tier: TranslationTier,
    tier_config: &TierConfig,
    asr_model_id: &str,
    cache_model_id: &str,
    user_glossary: &[GlossaryEntry],
    glossary_hash_val: &str,
    cancel_token: &CancellationToken,
) -> Result<(), PipelineAbort> {
    let media_id = &media.media_id;

    // =========================================================================
    // PHASE 1: Full-Movie Chunked VAD + ASR (60s chunks, 0..duration_ms)
    // =========================================================================
    let mut cursor_ms: u64 = 0;
    while cursor_ms < duration_ms {
        if cancel_token.is_cancelled() {
            return Err(PipelineAbort::Cancelled);
        }

        let chunk_end = cursor_ms
            .saturating_add(FULL_MOVIE_ASR_CHUNK_MS)
            .min(duration_ms);
        let owned = TimeRangeMs::new(cursor_ms, chunk_end);

        // Skip extraction/ASR if this range is already covered in ASR memory OR already cached in SQLite
        let already_transcribed = shared
            .is_asr_range_covered(media_id, language, asr_model_id, owned)
            .await
            .is_some();
        let already_translated = if !already_transcribed {
            shared
                .run_cancellable(
                    cancel_token,
                    shared.cache.uncached_subranges_async(
                        media_id.clone(),
                        owned.start_ms,
                        owned.end_ms,
                        language.to_string(),
                        tier,
                        cache_model_id.to_string(),
                        glossary_hash_val.to_string(),
                    ),
                )
                .await?
                .is_empty()
        } else {
            false
        };

        if !already_transcribed && !already_translated {
            // Yield cleanly if a live user seek (Tier A) is waiting for GPU
            if shared.priority_gate.has_high_waiters() {
                let p = shared
                    .acquire_gate_cancellable(JobPriority::Background, cancel_token)
                    .await?;
                drop(p);
            }

            let audio_win = padded_audio_window(owned, Some(duration_ms));
            let raw_pcm = shared
                .run_cancellable(
                    cancel_token,
                    shared
                        .extractor
                        .extract_pcm_16k(media, audio_win.start_ms, audio_win.end_ms),
                )
                .await?;

            if raw_pcm.is_empty() {
                shared
                    .record_asr_covered(media_id, language, asr_model_id, owned, false)
                    .await;
            } else {
                let vad_permit = shared
                    .acquire_gate_cancellable(JobPriority::Background, cancel_token)
                    .await?;
                let (clean_pcm, speech_ranges) = shared
                    .run_cancellable(
                        cancel_token,
                        isolate_and_detect_speech(&*shared.vad, &raw_pcm),
                    )
                    .await?;
                drop(vad_permit);

                if speech_ranges.is_empty() {
                    shared
                        .record_asr_covered(media_id, language, asr_model_id, owned, false)
                        .await;
                } else {
                    let asr_permit = shared
                        .acquire_gate_cancellable(JobPriority::Background, cancel_token)
                        .await?;
                    let segs = shared
                        .run_cancellable(
                            cancel_token,
                            shared.asr.transcribe_chunk(
                                &clean_pcm,
                                &speech_ranges,
                                audio_win.start_ms,
                                language,
                            ),
                        )
                        .await?;
                    drop(asr_permit);

                    let owned_asr: Vec<AsrSegment> = segs
                        .into_iter()
                        .filter(|s| asr_midpoint_in_range(s, owned))
                        .collect();

                    let had_segs = !owned_asr.is_empty();
                    if had_segs {
                        shared
                            .run_cancellable(
                                cancel_token,
                                shared.cache.upsert_asr_segments_async(
                                    media_id.clone(),
                                    language.to_string(),
                                    asr_model_id.to_string(),
                                    owned_asr,
                                ),
                            )
                            .await?;
                    }
                    shared
                        .record_asr_covered(media_id, language, asr_model_id, owned, had_segs)
                        .await;
                }
            }
        }

        cursor_ms = chunk_end;
        let asr_pct = (((cursor_ms as f64) / (duration_ms as f64)) * 45.0)
            .round()
            .clamp(0.0, 45.0) as u8;
        update_full_movie_status(shared, media_id, |st| {
            st.phase = FullMoviePhase::Transcribing;
            st.asr_done_ms = cursor_ms;
            st.percent_complete = asr_pct;
        })
        .await;
    }

    if cancel_token.is_cancelled() {
        return Err(PipelineAbort::Cancelled);
    }

    // =========================================================================
    // PHASE 2: Whole-Movie Context & Pronoun/Relationship Analysis
    // =========================================================================
    let all_asr = shared
        .run_cancellable(
            cancel_token,
            shared.cache.query_asr_segments_async(
                media_id.clone(),
                language.to_string(),
                asr_model_id.to_string(),
                0,
                duration_ms,
            ),
        )
        .await?;

    let coalesced = coalesce_asr_segments(&all_asr, DEFAULT_COALESCE_MAX_GAP_MS);
    let total_segments = coalesced.len();

    update_full_movie_status(shared, media_id, |st| {
        st.phase = FullMoviePhase::AnalyzingContext;
        st.asr_done_ms = duration_ms;
        st.total_segments = total_segments;
        st.percent_complete = 48;
    })
    .await;

    let mut analysis = MovieContextAnalysis::default();
    if !coalesced.is_empty() && tier != TranslationTier::TraditionalMt {
        let permit = shared
            .acquire_gate_cancellable(JobPriority::Background, cancel_token)
            .await?;
        match shared
            .run_cancellable(
                cancel_token,
                shared
                    .translator
                    .analyze_movie_context(&coalesced, language, tier_config),
            )
            .await
        {
            Ok(parsed) => {
                analysis = parsed;
            }
            Err(PipelineAbort::Cancelled) => {
                drop(permit);
                return Err(PipelineAbort::Cancelled);
            }
            Err(PipelineAbort::Failed(err)) => {
                warn!(
                    media_id = %media_id,
                    error = %err,
                    "Full-movie context analysis failed (non-fatal); proceeding with base prompt"
                );
            }
        }
        drop(permit);
    }

    let summary_opt = (!analysis.summary.trim().is_empty()).then(|| analysis.summary.clone());
    if summary_opt.is_some() || !analysis.glossary.is_empty() {
        let mut ctx_map = shared.movie_context.lock().await;
        ctx_map.insert(media_id.clone(), analysis.clone());
    }

    let effective_glossary = merge_glossaries(user_glossary, &analysis.glossary);
    let effective_tier_config =
        enrich_tier_config_with_summary(tier_config, summary_opt.as_deref());

    update_full_movie_status(shared, media_id, |st| {
        st.phase = FullMoviePhase::Translating;
        st.auto_context_summary = summary_opt.clone();
        st.percent_complete = 50;
    })
    .await;

    // =========================================================================
    // PHASE 3: Sequential Polished Translation (4 sentences/batch + sliding ctx)
    // =========================================================================
    if coalesced.is_empty() {
        // Silent film: mark entire duration covered so seeks hit cache immediately
        shared
            .cache
            .upsert_cues_and_coverage_async(
                media_id.clone(),
                language.to_string(),
                tier,
                cache_model_id.to_string(),
                glossary_hash_val.to_string(),
                Vec::new(),
                Some(TimeRangeMs::new(0, duration_ms)),
            )
            .await
            .map_err(PipelineAbort::Failed)?;
        emit_latest_coverage(
            shared,
            media_id,
            language,
            tier,
            cache_model_id,
            glossary_hash_val,
        )
        .await?;
        return Ok(());
    }

    let mut rolling_context: Vec<SubtitleCue> = Vec::new();
    let mut covered_cursor_ms: u64 = 0;
    let mut translated_segments: usize = 0;

    let batches: Vec<&[AsrSegment]> = coalesced.chunks(FULL_MOVIE_TRANSLATE_BATCH_SIZE).collect();
    let batch_count = batches.len();

    for (batch_idx, batch) in batches.iter().enumerate() {
        if cancel_token.is_cancelled() {
            return Err(PipelineAbort::Cancelled);
        }

        let batch_start_ms = batch
            .first()
            .map(|s| s.start_ms)
            .unwrap_or(covered_cursor_ms);
        let batch_end_ms = batch
            .last()
            .map(|s| s.end_ms)
            .unwrap_or(batch_start_ms.saturating_add(1))
            .min(duration_ms);

        // Extend coverage end up to the midpoint before the next batch (or duration_ms on last batch)
        // so silent pauses between dialogue lines are ALSO covered contiguously in SQLite!
        let cov_end_ms = if batch_idx + 1 < batch_count {
            let next_start = batches[batch_idx + 1]
                .first()
                .map(|s| s.start_ms)
                .unwrap_or(duration_ms);
            batch_end_ms.max(next_start).min(duration_ms)
        } else {
            duration_ms
        };
        let cov_range = TimeRangeMs::new(covered_cursor_ms.min(cov_end_ms), cov_end_ms);

        // Check whether this batch's dialogue span is already translated in SQLite
        let missing = shared
            .run_cancellable(
                cancel_token,
                shared.cache.uncached_subranges_async(
                    media_id.clone(),
                    batch_start_ms,
                    batch_end_ms.max(batch_start_ms.saturating_add(1)),
                    language.to_string(),
                    tier,
                    cache_model_id.to_string(),
                    glossary_hash_val.to_string(),
                ),
            )
            .await?;

        if missing.is_empty() {
            // Already cached (e.g. from Tier A seek or prior paused run): pull into rolling context
            let existing = shared
                .run_cancellable(
                    cancel_token,
                    shared.cache.query_cues_async(
                        media_id.clone(),
                        language.to_string(),
                        tier,
                        Some(cache_model_id.to_string()),
                        Some(glossary_hash_val.to_string()),
                        batch_start_ms,
                        batch_end_ms.max(batch_start_ms.saturating_add(1)),
                    ),
                )
                .await?;
            extend_rolling_context(&mut rolling_context, &existing);

            // Still ensure any inter-dialogue gap up to cov_end_ms is marked covered
            if !cov_range.is_empty() {
                shared
                    .cache
                    .upsert_cues_and_coverage_async(
                        media_id.clone(),
                        language.to_string(),
                        tier,
                        cache_model_id.to_string(),
                        glossary_hash_val.to_string(),
                        Vec::new(),
                        Some(cov_range),
                    )
                    .await
                    .map_err(PipelineAbort::Failed)?;
            }
        } else {
            let translate_permit = shared
                .acquire_gate_cancellable(JobPriority::Background, cancel_token)
                .await?;
            let resp = shared
                .run_cancellable(
                    cancel_token,
                    shared.translator.translate_batch(TranslateRequest {
                        media_id: media_id.clone(),
                        cues: batch.to_vec(),
                        context_before: rolling_context.clone(),
                        glossary: effective_glossary.clone(),
                        source_lang: language.to_string(),
                        target_lang: "vi".to_string(),
                        tier_config: effective_tier_config.clone(),
                    }),
                )
                .await?;
            drop(translate_permit);

            if cancel_token.is_cancelled() {
                return Err(PipelineAbort::Cancelled);
            }

            let new_cues = resp.cues;
            shared
                .cache
                .upsert_cues_and_coverage_async(
                    media_id.clone(),
                    language.to_string(),
                    tier,
                    cache_model_id.to_string(),
                    glossary_hash_val.to_string(),
                    new_cues.clone(),
                    (!cov_range.is_empty()).then_some(cov_range),
                )
                .await
                .map_err(PipelineAbort::Failed)?;

            for cue in &new_cues {
                shared.emit_event(SchedulerEvent::CueReady {
                    media_id: media_id.clone(),
                    cue: cue.clone(),
                });
            }
            extend_rolling_context(&mut rolling_context, &new_cues);
        }

        covered_cursor_ms = cov_end_ms;
        translated_segments = translated_segments.saturating_add(batch.len());

        emit_latest_coverage(
            shared,
            media_id,
            language,
            tier,
            cache_model_id,
            glossary_hash_val,
        )
        .await?;

        let trans_pct = 50
            + (((translated_segments as f64) / (total_segments.max(1) as f64)) * 50.0)
                .round()
                .clamp(0.0, 50.0) as u8;
        update_full_movie_status(shared, media_id, |st| {
            st.phase = FullMoviePhase::Translating;
            st.translated_done_ms = covered_cursor_ms;
            st.translated_segments = translated_segments;
            st.percent_complete = trans_pct.min(99);
        })
        .await;
    }

    if covered_cursor_ms < duration_ms {
        shared
            .cache
            .upsert_cues_and_coverage_async(
                media_id.clone(),
                language.to_string(),
                tier,
                cache_model_id.to_string(),
                glossary_hash_val.to_string(),
                Vec::new(),
                Some(TimeRangeMs::new(covered_cursor_ms, duration_ms)),
            )
            .await
            .map_err(PipelineAbort::Failed)?;
        emit_latest_coverage(
            shared,
            media_id,
            language,
            tier,
            cache_model_id,
            glossary_hash_val,
        )
        .await?;
    }

    Ok(())
}

fn enrich_tier_config_with_summary(cfg: &TierConfig, summary: Option<&str>) -> TierConfig {
    match cfg {
        TierConfig::LocalGguf {
            model_id,
            model_path,
            context_size,
            system_prompt_override,
        } => {
            let enriched = build_enriched_system_prompt(system_prompt_override.as_deref(), summary);
            TierConfig::LocalGguf {
                model_id: model_id.clone(),
                model_path: model_path.clone(),
                context_size: *context_size,
                system_prompt_override: enriched.or_else(|| system_prompt_override.clone()),
            }
        }
        other => other.clone(),
    }
}

fn extend_rolling_context(ctx: &mut Vec<SubtitleCue>, new_cues: &[SubtitleCue]) {
    ctx.extend(new_cues.iter().cloned());
    if ctx.len() > MAX_SLIDING_CONTEXT_CUES {
        let drop_n = ctx.len() - MAX_SLIDING_CONTEXT_CUES;
        ctx.drain(0..drop_n);
    }
}

async fn emit_latest_coverage(
    shared: &Arc<SchedulerShared>,
    media_id: &str,
    language: &str,
    tier: TranslationTier,
    cache_model_id: &str,
    glossary_hash_val: &str,
) -> Result<(), PipelineAbort> {
    let updated_coverage = shared
        .cache
        .get_coverage_async(
            media_id.to_string(),
            language.to_string(),
            tier,
            cache_model_id.to_string(),
            glossary_hash_val.to_string(),
        )
        .await
        .map_err(PipelineAbort::Failed)?;
    shared.emit_event(SchedulerEvent::CoverageUpdated {
        media_id: media_id.to_string(),
        tier,
        language: language.to_string(),
        coverage: updated_coverage,
    });
    Ok(())
}

async fn update_full_movie_status<F>(shared: &Arc<SchedulerShared>, media_id: &str, mut f: F)
where
    F: FnMut(&mut FullMovieStatus),
{
    let snapshot = {
        let mut jobs = shared.full_movie_jobs.lock().await;
        if let Some(entry) = jobs.get_mut(media_id) {
            f(&mut entry.status);
            Some(entry.status.clone())
        } else {
            None
        }
    };
    if let Some(status) = snapshot {
        shared.emit_event(SchedulerEvent::FullMovieProgress {
            media_id: media_id.to_string(),
            status,
        });
    }
}
