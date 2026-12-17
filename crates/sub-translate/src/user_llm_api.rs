use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sub_types::{
    canonical_tier_warning, SubError, SubtitleCue, TierConfig, TranslationTier, UserLlmProvider,
};

use crate::coalesce::{coalesce_asr_segments, DEFAULT_COALESCE_MAX_GAP_MS};
use crate::prompt::{build_translation_prompts, parse_translation_response};
use crate::translator::{build_subtitle_cues, TranslateRequest, TranslateResponse, Translator};

pub const DEFAULT_USER_LLM_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com";
pub const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const MAX_BATCH_CUES: usize = 12;

#[derive(Debug, Clone)]
pub struct UserLlmApiConfig {
    pub timeout: Duration,
    pub coalesce_max_gap_ms: u64,
}

impl Default for UserLlmApiConfig {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_USER_LLM_TIMEOUT,
            coalesce_max_gap_ms: DEFAULT_COALESCE_MAX_GAP_MS,
        }
    }
}

pub struct UserLlmApiTranslator {
    config: UserLlmApiConfig,
    http: reqwest::Client,
}

impl UserLlmApiTranslator {
    pub fn new(config: UserLlmApiConfig) -> Result<Self, SubError> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|err| {
                SubError::internal(
                    "HTTP_CLIENT_INIT_FAILED",
                    format!("failed to build reqwest client for user LLM API: {err}"),
                )
            })?;
        Ok(Self { config, http })
    }

    pub fn with_defaults() -> Result<Self, SubError> {
        Self::new(UserLlmApiConfig::default())
    }

    async fn call_openai(
        &self,
        base_url: &str,
        api_key: &str,
        model: &str,
        system: &str,
        user: &str,
    ) -> Result<String, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let endpoint = if trimmed_base.ends_with("/v1") {
            format!("{trimmed_base}/chat/completions")
        } else {
            format!("{trimmed_base}/v1/chat/completions")
        };

        #[derive(Serialize)]
        struct OpenAiReq<'a> {
            model: &'a str,
            messages: Vec<OpenAiMsg<'a>>,
            temperature: f32,
        }
        #[derive(Serialize)]
        struct OpenAiMsg<'a> {
            role: &'a str,
            content: &'a str,
        }
        #[derive(Deserialize)]
        struct OpenAiResp {
            #[serde(default)]
            choices: Vec<OpenAiChoice>,
        }
        #[derive(Deserialize)]
        struct OpenAiChoice {
            finish_reason: Option<String>,
            message: Option<OpenAiRespMsg>,
        }
        #[derive(Deserialize)]
        struct OpenAiRespMsg {
            content: Option<String>,
            refusal: Option<String>,
        }

        let payload = OpenAiReq {
            model,
            messages: vec![
                OpenAiMsg {
                    role: "system",
                    content: system,
                },
                OpenAiMsg {
                    role: "user",
                    content: user,
                },
            ],
            temperature: 0.3,
        };

        let resp = tokio::time::timeout(
            self.config.timeout,
            self.http
                .post(&endpoint)
                .bearer_auth(api_key)
                .json(&payload)
                .send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "USER_LLM_TIMEOUT",
                format!(
                    "OpenAI API request timed out after {}s",
                    self.config.timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "USER_LLM_NETWORK_ERROR",
                format!("OpenAI API request failed: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_http_error("OpenAI", status, &body));
        }

        let parsed: OpenAiResp = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "USER_LLM_BAD_JSON",
                format!("invalid OpenAI response JSON: {err}"),
                true,
            )
        })?;

        let choice = parsed.choices.into_iter().next().ok_or_else(|| {
            SubError::upstream(
                "USER_LLM_EMPTY_RESPONSE",
                "OpenAI returned no choices",
                true,
            )
        })?;

        if let Some(reason) = choice.finish_reason.as_deref() {
            if reason.eq_ignore_ascii_case("content_filter") {
                return Err(SubError::upstream(
                    "USER_LLM_SAFETY_REFUSAL",
                    "OpenAI blocked the dialogue due to safety/content_filter policy",
                    false,
                ));
            }
        }

        if let Some(refusal) = choice
            .message
            .as_ref()
            .and_then(|m| m.refusal.as_deref())
            .filter(|s| !s.trim().is_empty())
        {
            return Err(SubError::upstream(
                "USER_LLM_SAFETY_REFUSAL",
                format!("OpenAI refused translation: {refusal}"),
                false,
            ));
        }

        choice
            .message
            .and_then(|m| m.content)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                SubError::upstream(
                    "USER_LLM_EMPTY_RESPONSE",
                    "OpenAI returned empty message content",
                    true,
                )
            })
    }

    async fn call_anthropic(
        &self,
        base_url: &str,
        api_key: &str,
        model: &str,
        system: &str,
        user: &str,
    ) -> Result<String, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let endpoint = if trimmed_base.ends_with("/v1") {
            format!("{trimmed_base}/messages")
        } else {
            format!("{trimmed_base}/v1/messages")
        };

        #[derive(Serialize)]
        struct AnthropicReq<'a> {
            model: &'a str,
            max_tokens: u32,
            system: &'a str,
            messages: Vec<AnthropicMsg<'a>>,
            temperature: f32,
        }
        #[derive(Serialize)]
        struct AnthropicMsg<'a> {
            role: &'a str,
            content: &'a str,
        }
        #[derive(Deserialize)]
        struct AnthropicResp {
            stop_reason: Option<String>,
            #[serde(default)]
            content: Vec<AnthropicBlock>,
        }
        #[derive(Deserialize)]
        struct AnthropicBlock {
            #[serde(rename = "type")]
            kind: Option<String>,
            text: Option<String>,
        }

        let payload = AnthropicReq {
            model,
            max_tokens: 2048,
            system,
            messages: vec![AnthropicMsg {
                role: "user",
                content: user,
            }],
            temperature: 0.3,
        };

        let resp = tokio::time::timeout(
            self.config.timeout,
            self.http
                .post(&endpoint)
                .header("x-api-key", api_key)
                .header("anthropic-version", ANTHROPIC_API_VERSION)
                .json(&payload)
                .send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "USER_LLM_TIMEOUT",
                format!(
                    "Anthropic API request timed out after {}s",
                    self.config.timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "USER_LLM_NETWORK_ERROR",
                format!("Anthropic API request failed: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_http_error("Anthropic", status, &body));
        }

        let parsed: AnthropicResp = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "USER_LLM_BAD_JSON",
                format!("invalid Anthropic response JSON: {err}"),
                true,
            )
        })?;

        if parsed
            .stop_reason
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("refusal"))
        {
            return Err(SubError::upstream(
                "USER_LLM_SAFETY_REFUSAL",
                "Anthropic refused the dialogue due to safety policy",
                false,
            ));
        }

        let text: String = parsed
            .content
            .into_iter()
            .filter(|b| b.kind.as_deref().is_none_or(|k| k == "text"))
            .filter_map(|b| b.text)
            .collect::<Vec<_>>()
            .join("\n");

        if text.trim().is_empty() {
            return Err(SubError::upstream(
                "USER_LLM_EMPTY_RESPONSE",
                "Anthropic returned empty content",
                true,
            ));
        }

        Ok(text)
    }

    async fn call_gemini(
        &self,
        base_url: &str,
        api_key: &str,
        model: &str,
        system: &str,
        user: &str,
    ) -> Result<String, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let encoded_key =
            url::form_urlencoded::byte_serialize(api_key.as_bytes()).collect::<String>();
        let endpoint =
            format!("{trimmed_base}/v1beta/models/{model}:generateContent?key={encoded_key}");

        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct GeminiReq<'a> {
            system_instruction: GeminiContent<'a>,
            contents: Vec<GeminiContent<'a>>,
            generation_config: GeminiGenCfg,
        }
        #[derive(Serialize)]
        struct GeminiContent<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            role: Option<&'a str>,
            parts: Vec<GeminiPart<'a>>,
        }
        #[derive(Serialize)]
        struct GeminiPart<'a> {
            text: &'a str,
        }
        #[derive(Serialize)]
        struct GeminiGenCfg {
            temperature: f32,
        }

        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GeminiResp {
            prompt_feedback: Option<GeminiPromptFeedback>,
            #[serde(default)]
            candidates: Vec<GeminiCandidate>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GeminiPromptFeedback {
            block_reason: Option<String>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GeminiCandidate {
            finish_reason: Option<String>,
            content: Option<GeminiRespContent>,
        }
        #[derive(Deserialize)]
        struct GeminiRespContent {
            #[serde(default)]
            parts: Vec<GeminiRespPart>,
        }
        #[derive(Deserialize)]
        struct GeminiRespPart {
            text: Option<String>,
        }

        let payload = GeminiReq {
            system_instruction: GeminiContent {
                role: None,
                parts: vec![GeminiPart { text: system }],
            },
            contents: vec![GeminiContent {
                role: Some("user"),
                parts: vec![GeminiPart { text: user }],
            }],
            generation_config: GeminiGenCfg { temperature: 0.3 },
        };

        let resp = tokio::time::timeout(
            self.config.timeout,
            self.http.post(&endpoint).json(&payload).send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "USER_LLM_TIMEOUT",
                format!(
                    "Gemini API request timed out after {}s",
                    self.config.timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "USER_LLM_NETWORK_ERROR",
                format!("Gemini API request failed: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_http_error("Gemini", status, &body));
        }

        let parsed: GeminiResp = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "USER_LLM_BAD_JSON",
                format!("invalid Gemini response JSON: {err}"),
                true,
            )
        })?;

        if let Some(reason) = parsed
            .prompt_feedback
            .and_then(|f| f.block_reason)
            .filter(|r| !r.trim().is_empty())
        {
            return Err(SubError::upstream(
                "USER_LLM_SAFETY_REFUSAL",
                format!("Gemini blocked prompt with blockReason={reason}"),
                false,
            ));
        }

        let cand = parsed.candidates.into_iter().next().ok_or_else(|| {
            SubError::upstream(
                "USER_LLM_EMPTY_RESPONSE",
                "Gemini returned no candidates",
                true,
            )
        })?;

        if let Some(finish) = cand.finish_reason.as_deref() {
            let upper = finish.to_ascii_uppercase();
            if matches!(
                upper.as_str(),
                "SAFETY" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" | "RECITATION"
            ) {
                return Err(SubError::upstream(
                    "USER_LLM_SAFETY_REFUSAL",
                    format!("Gemini blocked translation output (finishReason={finish})"),
                    false,
                ));
            }
        }

        let text: String = cand
            .content
            .map(|c| {
                c.parts
                    .into_iter()
                    .filter_map(|p| p.text)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();

        if text.trim().is_empty() {
            return Err(SubError::upstream(
                "USER_LLM_EMPTY_RESPONSE",
                "Gemini returned empty candidate text",
                true,
            ));
        }

        Ok(text)
    }
}

#[async_trait]
impl Translator for UserLlmApiTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let (provider, model, api_key, base_url_opt) = match &req.tier_config {
            TierConfig::UserLlmApi {
                provider,
                model,
                api_key,
                base_url,
            } => (*provider, model.trim(), api_key.trim(), base_url.as_deref()),
            other => {
                return Err(SubError::invalid_input(
                    "TIER_MISMATCH",
                    format!(
                        "UserLlmApiTranslator received incompatible tier {:?}",
                        other.tier()
                    ),
                ));
            }
        };

        if model.is_empty() {
            return Err(SubError::invalid_input(
                "USER_LLM_MISSING_MODEL",
                "user LLM API model name must not be empty",
            ));
        }
        if api_key.is_empty() {
            return Err(SubError::invalid_input(
                "USER_LLM_MISSING_API_KEY",
                "user LLM API key must not be empty",
            ));
        }

        let base_url = resolve_provider_base_url(provider, base_url_opt)?;
        let warning = canonical_tier_warning(TranslationTier::UserLlmApi);
        let model_id = format!("{}:{model}", provider_slug(provider));

        let coalesced = coalesce_asr_segments(&req.cues, self.config.coalesce_max_gap_ms);
        if coalesced.is_empty() {
            return Ok(TranslateResponse {
                cues: Vec::new(),
                warning,
                model_id,
            });
        }

        let mut all_cues: Vec<SubtitleCue> = Vec::with_capacity(coalesced.len());
        let mut rolling_context = req.context_before.clone();

        for chunk in coalesced.chunks(MAX_BATCH_CUES) {
            let prompts = build_translation_prompts(
                chunk,
                &rolling_context,
                &req.glossary,
                &req.source_lang,
                &req.target_lang,
                None,
            );

            let raw_text = match provider {
                UserLlmProvider::OpenAi => {
                    self.call_openai(&base_url, api_key, model, &prompts.system, &prompts.user)
                        .await?
                }
                UserLlmProvider::Anthropic => {
                    self.call_anthropic(&base_url, api_key, model, &prompts.system, &prompts.user)
                        .await?
                }
                UserLlmProvider::Gemini => {
                    self.call_gemini(&base_url, api_key, model, &prompts.system, &prompts.user)
                        .await?
                }
            };

            let translated_lines = parse_translation_response(&raw_text, chunk.len())?;
            let batch_cues = build_subtitle_cues(
                &req.media_id,
                &req.source_lang,
                TranslationTier::UserLlmApi,
                &warning,
                chunk,
                translated_lines,
            );

            rolling_context.extend(batch_cues.iter().cloned());
            all_cues.extend(batch_cues);
        }

        Ok(TranslateResponse {
            cues: all_cues,
            warning,
            model_id,
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::UserLlmApi
    }

    fn model_id(&self, cfg: &TierConfig) -> String {
        match cfg {
            TierConfig::UserLlmApi {
                provider, model, ..
            } => format!("{}:{}", provider_slug(*provider), model.trim()),
            _ => "user-llm-api".to_string(),
        }
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

fn provider_slug(provider: UserLlmProvider) -> &'static str {
    match provider {
        UserLlmProvider::OpenAi => "openai",
        UserLlmProvider::Anthropic => "anthropic",
        UserLlmProvider::Gemini => "gemini",
    }
}

fn resolve_provider_base_url(
    provider: UserLlmProvider,
    override_url: Option<&str>,
) -> Result<String, SubError> {
    let default = match provider {
        UserLlmProvider::OpenAi => DEFAULT_OPENAI_BASE_URL,
        UserLlmProvider::Anthropic => DEFAULT_ANTHROPIC_BASE_URL,
        UserLlmProvider::Gemini => DEFAULT_GEMINI_BASE_URL,
    };

    match override_url.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => {
            let parsed = url::Url::parse(custom).map_err(|err| {
                SubError::invalid_input(
                    "INVALID_BASE_URL",
                    format!("invalid user LLM base_url '{custom}': {err}"),
                )
            })?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return Err(SubError::invalid_input(
                    "INVALID_BASE_URL",
                    format!("user LLM base_url must use http or https scheme: '{custom}'"),
                ));
            }
            Ok(custom.trim_end_matches('/').to_string())
        }
        None => Ok(default.to_string()),
    }
}

fn map_http_error(provider: &str, status: reqwest::StatusCode, body: &str) -> SubError {
    let code_u16 = status.as_u16();
    let lower = body.to_ascii_lowercase();

    if code_u16 == 429 {
        return SubError::upstream(
            "USER_LLM_RATE_LIMITED",
            format!("{provider} API rate limit exceeded (HTTP 429): {body}"),
            true,
        );
    }

    if matches!(code_u16, 401 | 403) {
        return SubError::upstream(
            "USER_LLM_AUTH_ERROR",
            format!("{provider} API authentication/authorization failed (HTTP {code_u16}): {body}"),
            false,
        );
    }

    if lower.contains("safety")
        || lower.contains("content_filter")
        || lower.contains("content management policy")
        || lower.contains("prohibited")
        || lower.contains("policy violation")
    {
        return SubError::upstream(
            "USER_LLM_SAFETY_REFUSAL",
            format!("{provider} safety filter rejected request (HTTP {code_u16}): {body}"),
            false,
        );
    }

    if status.is_server_error() {
        return SubError::upstream(
            "USER_LLM_UPSTREAM_ERROR",
            format!("{provider} API server error (HTTP {code_u16}): {body}"),
            true,
        );
    }

    SubError::upstream(
        "USER_LLM_HTTP_ERROR",
        format!("{provider} API rejected request (HTTP {code_u16}): {body}"),
        false,
    )
}
