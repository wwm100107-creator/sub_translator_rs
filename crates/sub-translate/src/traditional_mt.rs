use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sub_types::{
    canonical_tier_warning, AsrSegment, SubError, TierConfig, TraditionalMtProvider,
    TranslationTier,
};

use crate::coalesce::{coalesce_asr_segments, DEFAULT_COALESCE_MAX_GAP_MS};
use crate::translator::{build_subtitle_cues, TranslateRequest, TranslateResponse, Translator};

pub const DEFAULT_TRADITIONAL_MT_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_GOOGLE_GTX_BASE_URL: &str = "https://translate.googleapis.com";
pub const DEFAULT_GOOGLE_V2_BASE_URL: &str = "https://translation.googleapis.com";
pub const DEFAULT_DEEPL_FREE_BASE_URL: &str = "https://api-free.deepl.com";
pub const DEFAULT_DEEPL_PRO_BASE_URL: &str = "https://api.deepl.com";

#[derive(Debug, Clone)]
pub struct TraditionalMtConfig {
    pub timeout: Duration,
    pub coalesce_max_gap_ms: u64,
}

impl Default for TraditionalMtConfig {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_TRADITIONAL_MT_TIMEOUT,
            coalesce_max_gap_ms: DEFAULT_COALESCE_MAX_GAP_MS,
        }
    }
}

pub struct TraditionalMtTranslator {
    config: TraditionalMtConfig,
    http: reqwest::Client,
}

impl TraditionalMtTranslator {
    pub fn new(config: TraditionalMtConfig) -> Result<Self, SubError> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|err| {
                SubError::internal(
                    "HTTP_CLIENT_INIT_FAILED",
                    format!("failed to build reqwest client for traditional MT: {err}"),
                )
            })?;
        Ok(Self { config, http })
    }

    pub fn with_defaults() -> Result<Self, SubError> {
        Self::new(TraditionalMtConfig::default())
    }

    async fn translate_google_keyless(
        &self,
        base_url: &str,
        segments: &[AsrSegment],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let sl = normalize_google_source_lang(source_lang);
        let tl = normalize_target_lang_lower(target_lang);

        let mut results = Vec::with_capacity(segments.len());
        for seg in segments {
            let mut url =
                url::Url::parse(&format!("{trimmed_base}/translate_a/single")).map_err(|err| {
                    SubError::invalid_input(
                        "INVALID_BASE_URL",
                        format!("invalid Google Translate base_url '{base_url}': {err}"),
                    )
                })?;

            url.query_pairs_mut()
                .append_pair("client", "gtx")
                .append_pair("sl", sl)
                .append_pair("tl", &tl)
                .append_pair("dt", "t")
                .append_pair("q", seg.text.trim());

            let resp = tokio::time::timeout(self.config.timeout, self.http.get(url).send())
                .await
                .map_err(|_| {
                    SubError::timeout(
                        "TRADITIONAL_MT_TIMEOUT",
                        format!(
                            "Google Translate keyless request timed out after {}s",
                            self.config.timeout.as_secs()
                        ),
                    )
                })?
                .map_err(|err| {
                    SubError::upstream(
                        "TRADITIONAL_MT_NETWORK_ERROR",
                        format!("Google Translate request failed: {err}"),
                        true,
                    )
                })?;

            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                return Err(map_mt_http_error("Google Translate", status, &body));
            }

            let val: serde_json::Value = serde_json::from_str(&body).map_err(|err| {
                SubError::upstream(
                    "TRADITIONAL_MT_BAD_JSON",
                    format!("invalid Google gtx JSON response: {err}"),
                    true,
                )
            })?;

            let translated = extract_google_gtx_text(&val).ok_or_else(|| {
                SubError::upstream(
                    "TRADITIONAL_MT_PARSE_ERROR",
                    format!("unexpected Google gtx payload shape: {body}"),
                    true,
                )
            })?;
            results.push(translated);
        }

        Ok(results)
    }

    async fn translate_google_v2(
        &self,
        base_url: &str,
        api_key: &str,
        segments: &[AsrSegment],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let encoded_key: String =
            url::form_urlencoded::byte_serialize(api_key.as_bytes()).collect();
        let endpoint = format!("{trimmed_base}/language/translate/v2?key={encoded_key}");

        #[derive(Serialize)]
        struct GoogleV2Req<'a> {
            q: Vec<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            source: Option<&'a str>,
            target: &'a str,
            format: &'static str,
        }
        #[derive(Deserialize)]
        struct GoogleV2Resp {
            data: GoogleV2Data,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GoogleV2Data {
            translations: Vec<GoogleV2Item>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GoogleV2Item {
            translated_text: String,
        }

        let source_opt = {
            let s = source_lang.trim();
            if s.is_empty() || s.eq_ignore_ascii_case("auto") {
                None
            } else {
                Some(s)
            }
        };
        let tl = normalize_target_lang_lower(target_lang);
        let texts: Vec<&str> = segments.iter().map(|s| s.text.trim()).collect();

        let payload = GoogleV2Req {
            q: texts,
            source: source_opt,
            target: &tl,
            format: "text",
        };

        let resp = tokio::time::timeout(
            self.config.timeout,
            self.http.post(&endpoint).json(&payload).send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "TRADITIONAL_MT_TIMEOUT",
                format!(
                    "Google Translate v2 request timed out after {}s",
                    self.config.timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "TRADITIONAL_MT_NETWORK_ERROR",
                format!("Google Translate v2 request failed: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_mt_http_error("Google Translate v2", status, &body));
        }

        let parsed: GoogleV2Resp = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "TRADITIONAL_MT_BAD_JSON",
                format!("invalid Google Translate v2 JSON: {err}"),
                true,
            )
        })?;

        let out: Vec<String> = parsed
            .data
            .translations
            .into_iter()
            .map(|t| t.translated_text)
            .collect();

        if out.len() != segments.len() {
            return Err(SubError::upstream(
                "TRADITIONAL_MT_COUNT_MISMATCH",
                format!(
                    "Google Translate v2 returned {} items for {} inputs",
                    out.len(),
                    segments.len()
                ),
                true,
            ));
        }

        Ok(out)
    }

    async fn translate_deepl(
        &self,
        base_url: &str,
        api_key: &str,
        segments: &[AsrSegment],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>, SubError> {
        let trimmed_base = base_url.trim_end_matches('/');
        let endpoint = format!("{trimmed_base}/v2/translate");

        #[derive(Serialize)]
        struct DeeplReq<'a> {
            text: Vec<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            source_lang: Option<String>,
            target_lang: String,
        }
        #[derive(Deserialize)]
        struct DeeplResp {
            translations: Vec<DeeplItem>,
        }
        #[derive(Deserialize)]
        struct DeeplItem {
            text: String,
        }

        let source_opt = {
            let s = source_lang.trim();
            if s.is_empty() || s.eq_ignore_ascii_case("auto") {
                None
            } else {
                Some(s.to_ascii_uppercase())
            }
        };
        let target_upper = normalize_target_lang_lower(target_lang).to_ascii_uppercase();
        let texts: Vec<&str> = segments.iter().map(|s| s.text.trim()).collect();

        let payload = DeeplReq {
            text: texts,
            source_lang: source_opt,
            target_lang: target_upper,
        };

        let auth_header = format!("DeepL-Auth-Key {api_key}");
        let resp = tokio::time::timeout(
            self.config.timeout,
            self.http
                .post(&endpoint)
                .header("Authorization", auth_header)
                .json(&payload)
                .send(),
        )
        .await
        .map_err(|_| {
            SubError::timeout(
                "TRADITIONAL_MT_TIMEOUT",
                format!(
                    "DeepL request timed out after {}s",
                    self.config.timeout.as_secs()
                ),
            )
        })?
        .map_err(|err| {
            SubError::upstream(
                "TRADITIONAL_MT_NETWORK_ERROR",
                format!("DeepL request failed: {err}"),
                true,
            )
        })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_mt_http_error("DeepL", status, &body));
        }

        let parsed: DeeplResp = serde_json::from_str(&body).map_err(|err| {
            SubError::upstream(
                "TRADITIONAL_MT_BAD_JSON",
                format!("invalid DeepL JSON response: {err}"),
                true,
            )
        })?;

        let out: Vec<String> = parsed.translations.into_iter().map(|t| t.text).collect();
        if out.len() != segments.len() {
            return Err(SubError::upstream(
                "TRADITIONAL_MT_COUNT_MISMATCH",
                format!(
                    "DeepL returned {} items for {} inputs",
                    out.len(),
                    segments.len()
                ),
                true,
            ));
        }

        Ok(out)
    }
}

#[async_trait]
impl Translator for TraditionalMtTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        let (provider, api_key_opt, base_url_opt) = match &req.tier_config {
            TierConfig::TraditionalMt {
                provider,
                api_key,
                base_url,
            } => (
                *provider,
                api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()),
                base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()),
            ),
            other => {
                return Err(SubError::invalid_input(
                    "TIER_MISMATCH",
                    format!(
                        "TraditionalMtTranslator received incompatible tier {:?}",
                        other.tier()
                    ),
                ));
            }
        };

        let warning = canonical_tier_warning(TranslationTier::TraditionalMt);
        let model_id = self.model_id(&req.tier_config);

        if let Some(custom) = base_url_opt {
            validate_http_base_url(custom)?;
        }

        let coalesced = coalesce_asr_segments(&req.cues, self.config.coalesce_max_gap_ms);
        if coalesced.is_empty() {
            return Ok(TranslateResponse {
                cues: Vec::new(),
                warning,
                model_id,
            });
        }

        let translated = match provider {
            TraditionalMtProvider::Google => match api_key_opt {
                None => {
                    let base = base_url_opt.unwrap_or(DEFAULT_GOOGLE_GTX_BASE_URL);
                    self.translate_google_keyless(
                        base,
                        &coalesced,
                        &req.source_lang,
                        &req.target_lang,
                    )
                    .await?
                }
                Some(key) => {
                    let base = base_url_opt.unwrap_or(DEFAULT_GOOGLE_V2_BASE_URL);
                    self.translate_google_v2(
                        base,
                        key,
                        &coalesced,
                        &req.source_lang,
                        &req.target_lang,
                    )
                    .await?
                }
            },
            TraditionalMtProvider::Deepl => {
                let key = api_key_opt.ok_or_else(|| {
                    SubError::invalid_input(
                        "TRADITIONAL_MT_MISSING_API_KEY",
                        "DeepL requires an API key (free `:fx` or pro key)",
                    )
                })?;
                let default_base = if key.ends_with(":fx") {
                    DEFAULT_DEEPL_FREE_BASE_URL
                } else {
                    DEFAULT_DEEPL_PRO_BASE_URL
                };
                let base = base_url_opt.unwrap_or(default_base);
                self.translate_deepl(base, key, &coalesced, &req.source_lang, &req.target_lang)
                    .await?
            }
        };

        let cues = build_subtitle_cues(
            &req.media_id,
            &req.source_lang,
            TranslationTier::TraditionalMt,
            &warning,
            &coalesced,
            translated,
        );

        Ok(TranslateResponse {
            cues,
            warning,
            model_id,
        })
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::TraditionalMt
    }

    fn model_id(&self, cfg: &TierConfig) -> String {
        match cfg {
            TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Google,
                api_key,
                ..
            } => {
                if api_key
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|k| !k.is_empty())
                {
                    "google-translate-v2".to_string()
                } else {
                    "google-translate-gtx".to_string()
                }
            }
            TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Deepl,
                ..
            } => "deepl-v2".to_string(),
            _ => "traditional-mt".to_string(),
        }
    }

    async fn warmup(&self) -> Result<(), SubError> {
        Ok(())
    }
}

fn extract_google_gtx_text(val: &serde_json::Value) -> Option<String> {
    let outer = val.as_array()?;
    let sentences = outer.first()?.as_array()?;
    let mut joined = String::new();
    for chunk in sentences {
        if let Some(part) = chunk
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
        {
            joined.push_str(part);
        }
    }
    let trimmed = joined.trim().to_string();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn normalize_google_source_lang(source_lang: &str) -> &str {
    let s = source_lang.trim();
    if s.is_empty() {
        "auto"
    } else {
        s
    }
}

fn normalize_target_lang_lower(target_lang: &str) -> String {
    let t = target_lang.trim();
    if t.is_empty() {
        "vi".to_string()
    } else {
        t.to_ascii_lowercase()
    }
}

fn validate_http_base_url(raw: &str) -> Result<(), SubError> {
    let parsed = url::Url::parse(raw).map_err(|err| {
        SubError::invalid_input(
            "INVALID_BASE_URL",
            format!("invalid traditional MT base_url '{raw}': {err}"),
        )
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(SubError::invalid_input(
            "INVALID_BASE_URL",
            format!("traditional MT base_url must use http or https scheme: '{raw}'"),
        ));
    }
    Ok(())
}

fn map_mt_http_error(provider: &str, status: reqwest::StatusCode, body: &str) -> SubError {
    let code_u16 = status.as_u16();
    if code_u16 == 429 {
        return SubError::upstream(
            "TRADITIONAL_MT_RATE_LIMITED",
            format!("{provider} rate limit exceeded (HTTP 429): {body}"),
            true,
        );
    }
    if matches!(code_u16, 401 | 403 | 456) {
        return SubError::upstream(
            "TRADITIONAL_MT_AUTH_OR_QUOTA",
            format!("{provider} auth or quota error (HTTP {code_u16}): {body}"),
            false,
        );
    }
    if status.is_server_error() {
        return SubError::upstream(
            "TRADITIONAL_MT_UPSTREAM_ERROR",
            format!("{provider} server error (HTTP {code_u16}): {body}"),
            true,
        );
    }
    SubError::upstream(
        "TRADITIONAL_MT_HTTP_ERROR",
        format!("{provider} rejected request (HTTP {code_u16}): {body}"),
        false,
    )
}
