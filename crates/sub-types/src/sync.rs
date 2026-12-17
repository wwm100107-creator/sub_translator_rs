use serde::{Deserialize, Serialize};

use crate::subtitle::{SubtitleCue, TimeRangeMs};
use crate::tier::{TierConfig, TierWarning, TranslationTier};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncRequest {
    pub media_id: String,
    pub position_ms: u64,
    pub language: String,
    pub tier: TranslationTier,
    pub glossary_id: Option<String>,
    pub tier_config: Option<TierConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncResponse {
    pub media_id: String,
    pub position_ms: u64,
    pub duration_ms: Option<u64>,
    pub cues: Vec<SubtitleCue>,
    pub coverage: Vec<TimeRangeMs>,
    pub tier_warning: TierWarning,
    pub scheduled_jobs: usize,
    pub cache_hit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleQueryParams {
    pub media_id: String,
    pub language: Option<String>,
    pub from_ms: Option<u64>,
    pub to_ms: Option<u64>,
    pub tier: Option<TranslationTier>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FullMoviePhase {
    #[default]
    Idle,
    Transcribing,
    AnalyzingContext,
    Translating,
    Completed,
    Paused,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullMovieStartRequest {
    pub media_id: String,
    #[serde(default = "default_ja_lang")]
    pub language: String,
    #[serde(default = "default_local_gguf_tier")]
    pub tier: TranslationTier,
    #[serde(default)]
    pub glossary_id: Option<String>,
    #[serde(default)]
    pub tier_config: Option<TierConfig>,
}

fn default_ja_lang() -> String {
    "ja".to_string()
}

fn default_local_gguf_tier() -> TranslationTier {
    TranslationTier::LocalGguf
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullMovieControlRequest {
    pub media_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullMovieStatus {
    pub media_id: String,
    pub phase: FullMoviePhase,
    pub active: bool,
    pub duration_ms: Option<u64>,
    pub asr_done_ms: u64,
    pub translated_done_ms: u64,
    pub total_segments: usize,
    pub translated_segments: usize,
    pub auto_context_summary: Option<String>,
    pub error: Option<String>,
    pub percent_complete: u8,
}

impl FullMovieStatus {
    pub fn idle(media_id: String, duration_ms: Option<u64>) -> Self {
        Self {
            media_id,
            phase: FullMoviePhase::Idle,
            active: false,
            duration_ms,
            asr_done_ms: 0,
            translated_done_ms: 0,
            total_segments: 0,
            translated_segments: 0,
            auto_context_summary: None,
            error: None,
            percent_complete: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SchedulerEvent {
    CueReady {
        media_id: String,
        cue: SubtitleCue,
    },
    WindowProgress {
        media_id: String,
        priority: String,
        range: TimeRangeMs,
        status: String,
    },
    CoverageUpdated {
        media_id: String,
        tier: TranslationTier,
        language: String,
        coverage: Vec<TimeRangeMs>,
    },
    TierWarningEmitted {
        media_id: String,
        warning: TierWarning,
    },
    FullMovieProgress {
        media_id: String,
        status: FullMovieStatus,
    },
    JobError {
        media_id: String,
        code: String,
        message: String,
        retryable: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsClientMessage {
    Sync(SyncRequest),
    Ping,
}
