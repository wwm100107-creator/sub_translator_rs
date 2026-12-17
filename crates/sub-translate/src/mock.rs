use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use sub_types::{canonical_tier_warning, SubError, TierConfig, TranslationTier};

use crate::coalesce::{coalesce_asr_segments, DEFAULT_COALESCE_MAX_GAP_MS};
use crate::translator::{build_subtitle_cues, TranslateRequest, TranslateResponse, Translator};

pub struct MockTranslator {
    default_tier: TranslationTier,
    model_name: String,
    calls: AtomicUsize,
    queued: Mutex<VecDeque<Result<Vec<String>, SubError>>>,
    requests: Mutex<Vec<TranslateRequest>>,
}

impl MockTranslator {
    pub fn new(default_tier: TranslationTier, model_name: impl Into<String>) -> Self {
        Self {
            default_tier,
            model_name: model_name.into(),
            calls: AtomicUsize::new(0),
            queued: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
        }
    }

    pub fn push_response(&self, resp: Result<Vec<String>, SubError>) {
        self.queued
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(resp);
    }

    pub fn call_count(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn recorded_requests(&self) -> Vec<TranslateRequest> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[async_trait]
impl Translator for MockTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let tier = req.tier_config.tier();
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(req.clone());

        let warning = canonical_tier_warning(tier);
        let model_id = self.model_id(&req.tier_config);
        let coalesced = coalesce_asr_segments(&req.cues, DEFAULT_COALESCE_MAX_GAP_MS);

        if coalesced.is_empty() {
            return Ok(TranslateResponse {
                cues: Vec::new(),
                warning,
                model_id,
            });
        }

        let maybe_queued = self
            .queued
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();

        let translations = match maybe_queued {
            Some(Ok(lines)) => {
                if lines.len() != coalesced.len() {
                    return Err(SubError::internal(
                        "MOCK_TRANSLATOR_LEN_MISMATCH",
                        format!(
                            "queued {} mock translations for {} coalesced segments",
                            lines.len(),
                            coalesced.len()
                        ),
                    ));
                }
                lines
            }
            Some(Err(err)) => return Err(err),
            None => coalesced
                .iter()
                .map(|seg| format!("[VI:{}] {}", tier.as_str(), seg.text.trim()))
                .collect(),
        };

        let cues = build_subtitle_cues(
            &req.media_id,
            &req.source_lang,
            tier,
            &warning,
            &coalesced,
            translations,
        );

        Ok(TranslateResponse {
            cues,
            warning,
            model_id,
        })
    }

    fn tier(&self) -> TranslationTier {
        self.default_tier
    }

    fn model_id(&self, _cfg: &TierConfig) -> String {
        self.model_name.clone()
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}
