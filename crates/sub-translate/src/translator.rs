use async_trait::async_trait;
use sub_types::{
    AsrSegment, GlossaryEntry, SubError, SubtitleCue, TierConfig, TierWarning, TranslationTier,
};

use crate::context::MovieContextAnalysis;

#[derive(Debug, Clone)]
pub struct TranslateRequest {
    pub media_id: String,
    pub cues: Vec<AsrSegment>,
    pub context_before: Vec<SubtitleCue>,
    pub glossary: Vec<GlossaryEntry>,
    pub source_lang: String,
    pub target_lang: String,
    pub tier_config: TierConfig,
}

#[derive(Debug, Clone)]
pub struct TranslateResponse {
    pub cues: Vec<SubtitleCue>,
    pub warning: TierWarning,
    pub model_id: String,
}

#[async_trait]
pub trait Translator: Send + Sync {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError>;
    fn tier(&self) -> TranslationTier;
    fn model_id(&self, cfg: &TierConfig) -> String;
    async fn warmup(&self) -> Result<(), SubError>;

    /// Analyzes a full-movie transcript sample to infer setting, character relationships,
    /// and consistent Vietnamese pronouns before whole-movie translation.
    async fn analyze_movie_context(
        &self,
        _segments: &[AsrSegment],
        _source_lang: &str,
        _tier_config: &TierConfig,
    ) -> Result<MovieContextAnalysis, SubError> {
        Ok(MovieContextAnalysis::default())
    }
}

/// Maps coalesced ASR segments and their aligned translated lines into `SubtitleCue` DTOs
/// with deterministic BLAKE3 IDs and the canonical tier warning code.
pub fn build_subtitle_cues(
    media_id: &str,
    req_source_lang: &str,
    tier: TranslationTier,
    warning: &TierWarning,
    segments: &[AsrSegment],
    translations: Vec<String>,
) -> Vec<SubtitleCue> {
    let req_lang_trimmed = req_source_lang.trim();
    let use_segment_lang =
        req_lang_trimmed.is_empty() || req_lang_trimmed.eq_ignore_ascii_case("auto");

    segments
        .iter()
        .zip(translations)
        .map(|(seg, translated)| {
            let source_lang = if use_segment_lang && !seg.language.trim().is_empty() {
                seg.language.trim().to_string()
            } else if !req_lang_trimmed.is_empty() {
                req_lang_trimmed.to_string()
            } else {
                "ja".to_string()
            };

            SubtitleCue {
                id: SubtitleCue::compute_id(media_id, seg.start_ms, seg.end_ms, tier),
                media_id: media_id.to_string(),
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                source_lang,
                source_text: seg.text.trim().to_string(),
                translated_text: translated.trim().to_string(),
                tier,
                warning_code: Some(warning.code.clone()),
                is_partial: false,
            }
        })
        .collect()
}
