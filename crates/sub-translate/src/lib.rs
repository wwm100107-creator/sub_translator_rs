pub mod coalesce;
pub mod context;
pub mod local_gguf;
pub mod mock;
pub mod prompt;
pub mod traditional_mt;
pub mod translator;
pub mod user_llm_api;

use std::sync::Arc;

use async_trait::async_trait;
use sub_config::AppConfig;
use sub_device::DeviceManager;
use sub_types::{
    all_tier_warnings, canonical_tier_warning, SubError, TierConfig, TierWarning, TranslationTier,
};

pub use coalesce::{
    coalesce_asr_segments, coalesce_asr_segments_with_limits, ends_mid_clause,
    has_sentence_terminator, DEFAULT_COALESCE_MAX_CHARS, DEFAULT_COALESCE_MAX_DURATION_MS,
    DEFAULT_COALESCE_MAX_GAP_MS,
};
pub use context::{
    build_context_analysis_prompts, build_enriched_system_prompt, merge_glossaries,
    parse_context_analysis_response, sample_transcript_for_context, MovieContextAnalysis,
};
pub use local_gguf::{
    LocalGgufConfig, LocalGgufTranslator, DEFAULT_CUDA_GPU_LAYERS, DEFAULT_LLAMA_STARTUP_TIMEOUT,
    DEFAULT_LOCAL_GGUF_TIMEOUT,
};
pub use mock::MockTranslator;
pub use prompt::{
    build_translation_prompts, parse_translation_response, strip_thinking_and_fences,
    TranslationPrompts, DEFAULT_UNCENSORED_SYSTEM_PROMPT, MAX_SLIDING_WINDOW_CONTEXT,
};
pub use traditional_mt::{
    TraditionalMtConfig, TraditionalMtTranslator, DEFAULT_DEEPL_FREE_BASE_URL,
    DEFAULT_DEEPL_PRO_BASE_URL, DEFAULT_GOOGLE_GTX_BASE_URL, DEFAULT_GOOGLE_V2_BASE_URL,
    DEFAULT_TRADITIONAL_MT_TIMEOUT,
};
pub use translator::{build_subtitle_cues, TranslateRequest, TranslateResponse, Translator};
pub use user_llm_api::{
    UserLlmApiConfig, UserLlmApiTranslator, ANTHROPIC_API_VERSION, DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_GEMINI_BASE_URL, DEFAULT_OPENAI_BASE_URL, DEFAULT_USER_LLM_TIMEOUT,
};

/// Unified three-tier translator dispatcher routing requests to Tier 1 (`LocalGguf`),
/// Tier 2 (`UserLlmApi`), or Tier 3 (`TraditionalMt`) while preserving canonical warnings.
pub struct ThreeTierTranslator {
    local_gguf: Arc<LocalGgufTranslator>,
    user_llm_api: Arc<UserLlmApiTranslator>,
    traditional_mt: Arc<TraditionalMtTranslator>,
}

impl ThreeTierTranslator {
    pub fn new(
        local_gguf: Arc<LocalGgufTranslator>,
        user_llm_api: Arc<UserLlmApiTranslator>,
        traditional_mt: Arc<TraditionalMtTranslator>,
    ) -> Self {
        Self {
            local_gguf,
            user_llm_api,
            traditional_mt,
        }
    }

    pub fn from_app_config(
        config: &AppConfig,
        device_manager: DeviceManager,
    ) -> Result<Self, SubError> {
        let gguf_cfg = LocalGgufConfig::from_app_config(config);
        let local_gguf = Arc::new(LocalGgufTranslator::new(gguf_cfg, device_manager)?);
        let user_llm_api = Arc::new(UserLlmApiTranslator::with_defaults()?);
        let traditional_mt = Arc::new(TraditionalMtTranslator::with_defaults()?);
        Ok(Self::new(local_gguf, user_llm_api, traditional_mt))
    }

    pub fn local_gguf(&self) -> &Arc<LocalGgufTranslator> {
        &self.local_gguf
    }

    pub fn user_llm_api(&self) -> &Arc<UserLlmApiTranslator> {
        &self.user_llm_api
    }

    pub fn traditional_mt(&self) -> &Arc<TraditionalMtTranslator> {
        &self.traditional_mt
    }

    pub fn warning_for_tier(&self, tier: TranslationTier) -> TierWarning {
        canonical_tier_warning(tier)
    }

    pub fn all_warnings(&self) -> Vec<TierWarning> {
        all_tier_warnings()
    }

    pub async fn translate(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        match req.tier_config.tier() {
            TranslationTier::LocalGguf => self.local_gguf.translate_batch(req).await,
            TranslationTier::UserLlmApi => self.user_llm_api.translate_batch(req).await,
            TranslationTier::TraditionalMt => self.traditional_mt.translate_batch(req).await,
        }
    }

    pub async fn shutdown(&self) {
        self.local_gguf.shutdown().await;
    }
}

#[async_trait]
impl Translator for ThreeTierTranslator {
    async fn translate_batch(&self, req: TranslateRequest) -> Result<TranslateResponse, SubError> {
        self.translate(req).await
    }

    fn tier(&self) -> TranslationTier {
        TranslationTier::LocalGguf
    }

    fn model_id(&self, cfg: &TierConfig) -> String {
        match cfg.tier() {
            TranslationTier::LocalGguf => self.local_gguf.model_id(cfg),
            TranslationTier::UserLlmApi => self.user_llm_api.model_id(cfg),
            TranslationTier::TraditionalMt => self.traditional_mt.model_id(cfg),
        }
    }

    async fn warmup(&self) -> Result<(), SubError> {
        self.local_gguf.warmup().await
    }

    async fn analyze_movie_context(
        &self,
        segments: &[sub_types::AsrSegment],
        source_lang: &str,
        tier_config: &TierConfig,
    ) -> Result<MovieContextAnalysis, SubError> {
        match tier_config.tier() {
            TranslationTier::LocalGguf => {
                self.local_gguf
                    .analyze_movie_context(segments, source_lang, tier_config)
                    .await
            }
            TranslationTier::UserLlmApi | TranslationTier::TraditionalMt => {
                Ok(MovieContextAnalysis::default())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use sub_device::{
        CudaRuntimeProbe, DeviceProbeBackend, EngineKind, GpuInfo, HardwareProbeReport,
    };
    use sub_types::{
        ActiveDevice, AsrSegment, DevicePreference, GlossaryEntry, SubtitleCue,
        TraditionalMtProvider, UserLlmProvider, WarningSeverity,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn make_seg(start_ms: u64, end_ms: u64, lang: &str, text: &str) -> AsrSegment {
        AsrSegment {
            start_ms,
            end_ms,
            language: lang.to_string(),
            text: text.to_string(),
            avg_logprob: Some(-0.2),
            no_speech_prob: Some(0.05),
            compression_ratio: Some(1.1),
        }
    }

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(1);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sub_translate_{prefix}_{}_{}",
                std::process::id(),
                n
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

    struct MockProbeBackend {
        report: HardwareProbeReport,
    }

    impl DeviceProbeBackend for MockProbeBackend {
        fn probe(&self, _runtime_dir: &Path) -> HardwareProbeReport {
            self.report.clone()
        }
    }

    struct RecordedHttpRequest {
        method: String,
        path_and_query: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    async fn spawn_mock_http_server<F>(
        handler: F,
    ) -> (
        String,
        Arc<tokio::sync::Mutex<Vec<RecordedHttpRequest>>>,
        tokio::task::JoinHandle<()>,
    )
    where
        F: Fn(&RecordedHttpRequest) -> (u16, &'static str, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock http listener");
        let addr = listener.local_addr().expect("mock listener local_addr");
        let base_url = format!("http://127.0.0.1:{}", addr.port());
        let recorded = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let recorded_clone = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let recorded_req = Arc::clone(&recorded_clone);
                let handler_fn = Arc::clone(&handler);

                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(4096);
                    let mut tmp = [0_u8; 2048];
                    let header_end;
                    loop {
                        let Ok(n) = socket.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }

                    let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                    let mut lines = header_text.split("\r\n");
                    let request_line = lines.next().unwrap_or("");
                    let mut parts = request_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET").to_string();
                    let path_and_query = parts.next().unwrap_or("/").to_string();

                    let mut headers = Vec::new();
                    let mut content_length = 0usize;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            let key = k.trim().to_ascii_lowercase();
                            let val = v.trim().to_string();
                            if key == "content-length" {
                                content_length = val.parse().unwrap_or(0);
                            }
                            headers.push((key, val));
                        }
                    }

                    while buf.len() < header_end + content_length {
                        let Ok(n) = socket.read(&mut tmp).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }

                    let body_end = (header_end + content_length).min(buf.len());
                    let body = String::from_utf8_lossy(&buf[header_end..body_end]).into_owned();

                    let req = RecordedHttpRequest {
                        method,
                        path_and_query,
                        headers,
                        body,
                    };
                    let (status, content_type, resp_body) = handler_fn(&req);
                    recorded_req.lock().await.push(req);

                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        429 => "Too Many Requests",
                        500 => "Internal Server Error",
                        _ => "Status",
                    };
                    let raw_resp = format!(
                        "HTTP/1.1 {status} {reason}\r\n\
                         Content-Type: {content_type}\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n\
                         {resp_body}",
                        resp_body.len()
                    );
                    let _ = socket.write_all(raw_resp.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        (base_url, recorded, handle)
    }

    #[test]
    fn sentence_coalescing_japanese_particles_gaps_and_terminators() {
        let input = vec![
            // Merged: ends with Japanese continuative 'て', gap 200ms <= 600ms
            make_seg(0, 1_000, "ja", "先輩、ちょっと待って"),
            // Merged: ends with 'けど', gap 150ms <= 600ms
            make_seg(1_150, 2_200, "ja", "言いたいことがあるんですけど"),
            // Ends sentence with '。' -> next segment MUST NOT merge even with 100ms gap
            make_seg(2_350, 3_600, "ja", "今夜話せますか。"),
            // Separate sentence; next segment has gap 900ms > 600ms -> MUST NOT merge
            make_seg(3_700, 4_500, "ja", "明日の朝は早いのに"),
            make_seg(5_400, 6_500, "ja", "まだ準備できてない。"),
            // English fragment without terminator merged with next within 400ms
            make_seg(7_000, 8_000, "en", "Wait a second,"),
            make_seg(8_300, 9_500, "en", "we need to go now!"),
            // Empty whitespace segment ignored
            make_seg(9_600, 9_900, "ja", "   "),
        ];

        let out = coalesce_asr_segments(&input, DEFAULT_COALESCE_MAX_GAP_MS);
        assert_eq!(out.len(), 4);

        assert_eq!(out[0].start_ms, 0);
        assert_eq!(out[0].end_ms, 3_600);
        assert_eq!(
            out[0].text,
            "先輩、ちょっと待って言いたいことがあるんですけど今夜話せますか。"
        );

        assert_eq!(out[1].start_ms, 3_700);
        assert_eq!(out[1].end_ms, 4_500);
        assert_eq!(out[1].text, "明日の朝は早いのに");

        assert_eq!(out[2].start_ms, 5_400);
        assert_eq!(out[2].end_ms, 6_500);
        assert_eq!(out[2].text, "まだ準備できてない。");

        assert_eq!(out[3].start_ms, 7_000);
        assert_eq!(out[3].end_ms, 9_500);
        assert_eq!(out[3].text, "Wait a second, we need to go now!");
    }

    #[test]
    fn sentence_coalescing_respects_duration_and_char_limits() {
        let long_a = "あ".repeat(100);
        let long_b = "い".repeat(100);
        let segs = vec![
            make_seg(0, 3_000, "ja", &long_a),
            make_seg(3_100, 6_000, "ja", &long_b),
        ];
        let out = coalesce_asr_segments(&segs, 600);
        assert_eq!(out.len(), 2, "must not exceed 160 chars when coalescing");

        let long_dur = vec![
            make_seg(0, 7_000, "ja", "これはとても長くて"),
            make_seg(7_200, 13_000, "ja", "時間が超えるテスト。"),
        ];
        let out_dur = coalesce_asr_segments(&long_dur, 600);
        assert_eq!(
            out_dur.len(),
            2,
            "must not exceed 12_000ms combined duration"
        );
    }

    #[test]
    fn prompt_builder_includes_glossary_and_sliding_window_and_parses_think_tags() {
        let glossary = vec![GlossaryEntry {
            speaker: Some("後輩".to_string()),
            source_term: "先輩".to_string(),
            target_pronoun_or_term: "tiền bối / anh".to_string(),
            relationship_note: Some("junior->senior male, warm polite".to_string()),
        }];

        let context_before: Vec<SubtitleCue> = (0..6)
            .map(|i| SubtitleCue {
                id: format!("c{i}"),
                media_id: "m1".to_string(),
                start_ms: i * 1000,
                end_ms: (i + 1) * 1000,
                source_lang: "ja".to_string(),
                source_text: format!("前のセリフ{i}"),
                translated_text: format!("Câu trước {i}"),
                tier: TranslationTier::LocalGguf,
                warning_code: None,
                is_partial: false,
            })
            .collect();

        let segs = vec![
            make_seg(10_000, 12_000, "ja", "先輩、待ってください！"),
            make_seg(12_200, 14_000, "ja", "そんな無茶なことを言わないで。"),
        ];

        let prompts =
            build_translation_prompts(&segs, &context_before, &glossary, "ja", "vi", None);
        assert!(prompts.system.contains("NEVER censor"));
        assert!(prompts.user.contains("tiền bối / anh"));
        assert!(prompts.user.contains("junior->senior male"));
        // Only up to 4 prior lines (indices 2..6) should appear in sliding window
        assert!(!prompts.user.contains("前のセリフ0"));
        assert!(!prompts.user.contains("前のセリフ1"));
        assert!(prompts.user.contains("前のセリフ2"));
        assert!(prompts.user.contains("前のセリフ5"));

        // Parse output wrapped with <think>...</think> and markdown fences
        let noisy_raw = r#"<think>
Let me think carefully about the Vietnamese pronouns.
</think>
```json
[
  {"idx": 1, "vi": "Đừng có nói những điều vô lý như vậy chứ."},
  {"idx": 0, "vi": "Tiền bối ơi, xin anh đợi chút đã!"}
]
```"#;

        let parsed = parse_translation_response(noisy_raw, 2).expect("parse noisy response");
        assert_eq!(parsed[0], "Tiền bối ơi, xin anh đợi chút đã!");
        assert_eq!(parsed[1], "Đừng có nói những điều vô lý như vậy chứ.");

        // Fallback indexed line parser
        let line_raw = "0: Tiền bối, đợi em với!\n1: Đừng làm liều như thế.";
        let parsed_lines = parse_translation_response(line_raw, 2).expect("parse fallback lines");
        assert_eq!(parsed_lines[0], "Tiền bối, đợi em với!");
        assert_eq!(parsed_lines[1], "Đừng làm liều như thế.");

        // Bracketed indexed lines still work
        let bracket_lines = "[0] Tiền bối ơi!\n[1] Đợi em chút!";
        let parsed_bracket =
            parse_translation_response(bracket_lines, 2).expect("parse bracketed lines");
        assert_eq!(parsed_bracket[0], "Tiền bối ơi!");
        assert_eq!(parsed_bracket[1], "Đợi em chút!");

        // Malformed/empty JSON payloads must NEVER fall back as plain lines
        for bad_json in [
            "[]",
            "{}",
            r#"[{"idx": 0, "vi": "Xin chào""#,
            "[\n  {\"idx\": 0, \"vi\": \"Mot\"},\n  {\"idx\": 1, \"vi\":",
            "{\"translations\": [{\"idx\": 0, \"vi\": \"Mot\"",
            "Here is JSON:\n[{\"idx\": 0, \"vi\":",
        ] {
            let expected = if bad_json.contains("Mot") { 2 } else { 1 };
            let res = parse_translation_response(bad_json, expected);
            assert!(
                res.is_err(),
                "malformed/empty JSON must return Err, got {res:?} for {bad_json:?}"
            );
        }
    }

    #[tokio::test]
    async fn user_llm_api_openai_anthropic_gemini_and_error_handling() {
        // 1. OpenAI mock
        let (openai_url, openai_reqs, openai_task) = spawn_mock_http_server(|req| {
            if req.body.contains("trigger_429") {
                return (
                    429,
                    "application/json",
                    r#"{"error":{"message":"rate limit exceeded"}}"#.to_string(),
                );
            }
            if req.body.contains("trigger_safety") {
                return (
                    200,
                    "application/json",
                    r#"{"choices":[{"finish_reason":"content_filter","message":{"content":null}}]}"#
                        .to_string(),
                );
            }
            (
                200,
                "application/json",
                r#"{"choices":[{"finish_reason":"stop","message":{"content":"[{\"idx\":0,\"vi\":\"Chào anh, hôm nay anh thế nào?\"}]"}}]}"#.to_string(),
            )
        })
        .await;

        let user_llm = UserLlmApiTranslator::with_defaults().expect("build UserLlmApiTranslator");
        let resp_openai = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid1".to_string(),
                cues: vec![make_seg(0, 2_000, "ja", "お兄さん、元気？")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-test-123".to_string(),
                    base_url: Some(openai_url.clone()),
                },
            })
            .await
            .expect("OpenAI translation");

        assert_eq!(
            resp_openai.warning.code,
            "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
        );
        assert_eq!(resp_openai.warning.severity, WarningSeverity::Warning);
        assert!(!resp_openai.warning.blocks_selection);
        assert_eq!(resp_openai.cues.len(), 1);
        assert_eq!(
            resp_openai.cues[0].translated_text,
            "Chào anh, hôm nay anh thế nào?"
        );
        {
            let reqs = openai_reqs.lock().await;
            assert_eq!(reqs[0].path_and_query, "/v1/chat/completions");
            assert!(reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer sk-test-123"));
        }

        // 429 rate limit surfaces as retryable UpstreamFailure
        let err_429 = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid1".to_string(),
                cues: vec![make_seg(0, 1_000, "ja", "trigger_429")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-test-123".to_string(),
                    base_url: Some(openai_url.clone()),
                },
            })
            .await
            .expect_err("429 must return error");
        assert!(matches!(
            err_429,
            SubError::UpstreamFailure {
                ref code,
                retryable: true,
                ..
            } if code == "USER_LLM_RATE_LIMITED"
        ));

        // content_filter surfaces as USER_LLM_SAFETY_REFUSAL
        let err_safety = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid1".to_string(),
                cues: vec![make_seg(0, 1_000, "ja", "trigger_safety")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-test-123".to_string(),
                    base_url: Some(openai_url),
                },
            })
            .await
            .expect_err("content_filter must return refusal error");
        assert!(matches!(
            err_safety,
            SubError::UpstreamFailure {
                ref code,
                retryable: false,
                ..
            } if code == "USER_LLM_SAFETY_REFUSAL"
        ));
        openai_task.abort();

        // 2. Anthropic mock
        let (anthropic_url, anthropic_reqs, anthropic_task) = spawn_mock_http_server(|_req| {
            (
                200,
                "application/json",
                r#"{"stop_reason":"end_turn","content":[{"type":"text","text":"[{\"idx\":0,\"vi\":\"Chúng ta đi thôi.\"}]"}]}"#.to_string(),
            )
        })
        .await;

        let resp_anth = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid2".to_string(),
                cues: vec![make_seg(100, 1_500, "ja", "行きましょう。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Anthropic,
                    model: "claude-3-5-sonnet-latest".to_string(),
                    api_key: "ant-key-999".to_string(),
                    base_url: Some(anthropic_url),
                },
            })
            .await
            .expect("Anthropic translation");
        assert_eq!(resp_anth.cues[0].translated_text, "Chúng ta đi thôi.");
        assert_eq!(
            resp_anth.warning.code,
            "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
        );
        {
            let reqs = anthropic_reqs.lock().await;
            assert_eq!(reqs[0].path_and_query, "/v1/messages");
            assert!(reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "x-api-key" && v == "ant-key-999"));
            assert!(reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "anthropic-version" && v == ANTHROPIC_API_VERSION));
        }
        anthropic_task.abort();

        // 3. Gemini mock (including SAFETY block case)
        let (gemini_url, gemini_reqs, gemini_task) = spawn_mock_http_server(|req| {
            if req.body.contains("trigger_gemini_safety") {
                return (
                    200,
                    "application/json",
                    r#"{"candidates":[{"finishReason":"SAFETY"}]}"#.to_string(),
                );
            }
            (
                200,
                "application/json",
                r#"{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"[{\"idx\":0,\"vi\":\"Cảm ơn tiền bối rất nhiều!\"}]"}]}}]}"#.to_string(),
            )
        })
        .await;

        let resp_gem = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid3".to_string(),
                cues: vec![make_seg(500, 2_500, "ja", "先輩、ありがとうございます！")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Gemini,
                    model: "gemini-2.5-flash".to_string(),
                    api_key: "gem-key".to_string(),
                    base_url: Some(gemini_url.clone()),
                },
            })
            .await
            .expect("Gemini translation");
        assert_eq!(
            resp_gem.cues[0].translated_text,
            "Cảm ơn tiền bối rất nhiều!"
        );
        {
            let reqs = gemini_reqs.lock().await;
            assert_eq!(
                reqs[0].path_and_query,
                "/v1beta/models/gemini-2.5-flash:generateContent?key=gem-key"
            );
        }

        let err_gem_safety = user_llm
            .translate_batch(TranslateRequest {
                media_id: "vid3".to_string(),
                cues: vec![make_seg(0, 1_000, "ja", "trigger_gemini_safety")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Gemini,
                    model: "gemini-2.5-flash".to_string(),
                    api_key: "gem-key".to_string(),
                    base_url: Some(gemini_url),
                },
            })
            .await
            .expect_err("Gemini SAFETY finishReason must error");
        assert!(matches!(
            err_gem_safety,
            SubError::UpstreamFailure { ref code, .. } if code == "USER_LLM_SAFETY_REFUSAL"
        ));
        gemini_task.abort();
    }

    #[tokio::test]
    async fn traditional_mt_google_keyless_keyed_deepl_and_never_blocked_warning() {
        let mt = TraditionalMtTranslator::with_defaults().expect("build TraditionalMtTranslator");

        // 1. Google keyless (/translate_a/single)
        let (gtx_url, gtx_reqs, gtx_task) = spawn_mock_http_server(|_req| {
            (
                200,
                "application/json",
                r#"[[["Xin chào thế giới.", "こんにちは世界。", null, null, 1]], null, "ja"]"#
                    .to_string(),
            )
        })
        .await;

        let gtx_resp = mt
            .translate_batch(TranslateRequest {
                media_id: "m_mt".to_string(),
                cues: vec![make_seg(0, 1_500, "ja", "こんにちは世界。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Google,
                    api_key: None,
                    base_url: Some(gtx_url),
                },
            })
            .await
            .expect("Google keyless translation");

        assert_eq!(gtx_resp.warning.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
        assert_eq!(gtx_resp.warning.severity, WarningSeverity::Warning);
        assert!(!gtx_resp.warning.blocks_selection);
        assert!(gtx_resp.warning.message_vi.contains("KHÔNG bị chặn"));
        assert_eq!(gtx_resp.cues[0].translated_text, "Xin chào thế giới.");
        {
            let reqs = gtx_reqs.lock().await;
            assert_eq!(reqs[0].method, "GET");
            assert!(reqs[0]
                .path_and_query
                .starts_with("/translate_a/single?client=gtx&sl=ja&tl=vi&dt=t&q="));
        }
        gtx_task.abort();

        // 2. Google keyed v2
        let (gv2_url, gv2_reqs, gv2_task) = spawn_mock_http_server(|_req| {
            (
                200,
                "application/json",
                r#"{"data":{"translations":[{"translatedText":"Tôi hiểu rồi."}]}}"#.to_string(),
            )
        })
        .await;

        let gv2_resp = mt
            .translate_batch(TranslateRequest {
                media_id: "m_mt".to_string(),
                cues: vec![make_seg(1_500, 3_000, "ja", "分かりました。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Google,
                    api_key: Some("gkey-abc".to_string()),
                    base_url: Some(gv2_url),
                },
            })
            .await
            .expect("Google v2 translation");
        assert_eq!(gv2_resp.cues[0].translated_text, "Tôi hiểu rồi.");
        assert!(!gv2_resp.warning.blocks_selection);
        {
            let reqs = gv2_reqs.lock().await;
            assert_eq!(reqs[0].method, "POST");
            assert_eq!(
                reqs[0].path_and_query,
                "/language/translate/v2?key=gkey-abc"
            );
        }
        gv2_task.abort();

        // 3. DeepL
        let (deepl_url, deepl_reqs, deepl_task) = spawn_mock_http_server(|_req| {
            (
                200,
                "application/json",
                r#"{"translations":[{"text":"Đợi một chút."}]}"#.to_string(),
            )
        })
        .await;

        let deepl_resp = mt
            .translate_batch(TranslateRequest {
                media_id: "m_mt".to_string(),
                cues: vec![make_seg(3_000, 4_200, "ja", "ちょっと待って。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Deepl,
                    api_key: Some("dl-test-key:fx".to_string()),
                    base_url: Some(deepl_url),
                },
            })
            .await
            .expect("DeepL translation");
        assert_eq!(deepl_resp.cues[0].translated_text, "Đợi một chút.");
        assert!(!deepl_resp.warning.blocks_selection);
        {
            let reqs = deepl_reqs.lock().await;
            assert_eq!(reqs[0].method, "POST");
            assert_eq!(reqs[0].path_and_query, "/v2/translate");
            assert!(reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "DeepL-Auth-Key dl-test-key:fx"));
        }
        deepl_task.abort();
    }

    #[tokio::test]
    async fn local_gguf_runtime_cuda_oom_fallback_to_cpu() {
        let temp = TempTestDir::new("cuda_oom_fallback");
        let root = temp.path();
        let runtime_dir = root.join("runtime");
        std::fs::create_dir_all(runtime_dir.join("cuda")).unwrap();
        std::fs::create_dir_all(runtime_dir.join("llama_cuda")).unwrap();
        std::fs::create_dir_all(runtime_dir.join("llama_cpu")).unwrap();
        std::fs::write(runtime_dir.join("cuda").join("cublas64_12.dll"), b"dll").unwrap();
        std::fs::write(runtime_dir.join("cuda").join("cudart64_12.dll"), b"dll").unwrap();

        let dummy_gguf = root.join("dummy.gguf");
        std::fs::write(&dummy_gguf, b"GGUF").unwrap();

        let mock_cuda_py = runtime_dir.join("llama_cuda").join("mock_llama_cuda.py");
        let mock_cpu_py = runtime_dir.join("llama_cpu").join("mock_llama_cpu.py");

        // CUDA mock server starts, then fails inference with HTTP 500 CUDA out of memory!
        let cuda_py_code = r#"import http.server, json, sys
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
ngl = int(args[args.index("-ngl") + 1])
assert ngl > 0, f"expected cuda ngl > 0, got {ngl}"

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(500)
        self.end_headers()
        self.wfile.write(b'{"error":"CUDA out of memory during kv cache alloc"}')

http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;
        std::fs::write(&mock_cuda_py, cuda_py_code).unwrap();

        // CPU mock server checks --ngl 0 and returns valid Vietnamese JSON translation!
        let cpu_py_code = r#"import http.server, json, sys
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
ngl = int(args[args.index("-ngl") + 1])
assert ngl == 0, f"expected cpu ngl == 0, got {ngl}"

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        resp = {
            "choices": [{
                "message": {
                    "content": "[{\"idx\": 0, \"vi\": \"Fallback sang CPU thành công rồi.\"}]"
                }
            }]
        }
        raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;
        std::fs::write(&mock_cpu_py, cpu_py_code).unwrap();

        let report = HardwareProbeReport {
            gpu: Some(GpuInfo {
                name: "Mock RTX 2000 Ada".to_string(),
                vram_mb: Some(8188),
                driver_version: Some("621.47".to_string()),
            }),
            nvidia_smi_detail: None,
            nvcuda_loadable: true,
            nvcuda_detail: None,
            cuda_runtime: CudaRuntimeProbe {
                cuda_dll_dir: Some(runtime_dir.join("cuda")),
                cublas_loadable: true,
                cudart_loadable: true,
                detail: None,
            },
            llama_cuda_exe: Some(mock_cuda_py),
            llama_cpu_exe: Some(mock_cpu_py),
        };

        let app_cfg = AppConfig {
            device: DevicePreference::Auto,
            runtime_dir,
            gguf_model_path: Some(dummy_gguf.clone()),
            ..AppConfig::default()
        };
        let dm = DeviceManager::with_backend(&app_cfg, Arc::new(MockProbeBackend { report }));
        assert_eq!(dm.active_device(), ActiveDevice::Cuda);

        let mut gguf_cfg = LocalGgufConfig::from_app_config(&app_cfg);
        gguf_cfg.startup_timeout = Duration::from_secs(10);
        gguf_cfg.request_timeout = Duration::from_secs(10);
        let translator = LocalGgufTranslator::new(gguf_cfg, dm.clone()).unwrap();

        let resp = translator
            .translate_batch(TranslateRequest {
                media_id: "oom_test".to_string(),
                cues: vec![make_seg(0, 1_500, "ja", "CPUフォールバックのテストです。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::LocalGguf {
                    model_id: Some("mock-gguf".to_string()),
                    model_path: Some(dummy_gguf.to_string_lossy().into_owned()),
                    context_size: Some(4096),
                    system_prompt_override: None,
                },
            })
            .await
            .expect("CUDA OOM must fall back to CPU and succeed");

        assert_eq!(resp.cues.len(), 1);
        assert_eq!(
            resp.cues[0].translated_text,
            "Fallback sang CPU thành công rồi."
        );
        assert_eq!(dm.active_device(), ActiveDevice::Cpu);
        assert!(dm
            .status()
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("CUDA out of memory")));
        assert_eq!(
            translator.active_server_device().await,
            Some(ActiveDevice::Cpu)
        );
        assert_eq!(
            dm.engine_health(EngineKind::Gguf).active_device,
            ActiveDevice::Cpu
        );

        translator.shutdown().await;
        assert_eq!(translator.active_port().await, None);
    }

    #[tokio::test]
    async fn real_local_gguf_llama_server_japanese_dialogue_glossary_and_uncensored_integration() {
        let mut config = AppConfig::default();
        if !config.runtime_dir.is_dir() {
            let workspace_runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("runtime");
            if workspace_runtime.is_dir() {
                config.runtime_dir = workspace_runtime;
            }
        }

        let discovery = config.discover_models();
        let gguf_path = config
            .gguf_model_path
            .clone()
            .or_else(|| discovery.preferred_gguf_path.clone())
            .expect("expected pre-cached GGUF model (Qwen3-4B-Instruct-2507-Q4_K_M.gguf or abliterated GGUF)");
        assert!(
            discovery.llama_cuda_exe.is_some() || discovery.llama_cpu_exe.is_some(),
            "expected llama-server.exe in runtime/llama_cuda or runtime/llama_cpu"
        );

        let dm = DeviceManager::new(&config);
        let gguf_cfg = LocalGgufConfig::from_app_config(&config);
        let translator = ThreeTierTranslator::from_app_config(&config, dm.clone())
            .expect("build ThreeTierTranslator");

        translator.warmup().await.expect("llama-server warmup");
        let port = translator
            .local_gguf()
            .active_port()
            .await
            .expect("active llama-server port after warmup");
        assert!(port > 0);
        assert!(dm.engine_health(EngineKind::Gguf).ready);

        let glossary = vec![GlossaryEntry {
            speaker: Some("後輩".to_string()),
            source_term: "先輩".to_string(),
            target_pronoun_or_term: "tiền bối / anh".to_string(),
            relationship_note: Some("junior speaking respectfully to senior male".to_string()),
        }];

        let context_before = vec![SubtitleCue {
            id: "ctx0".to_string(),
            media_id: "real_ja_clip".to_string(),
            start_ms: 0,
            end_ms: 2_000,
            source_lang: "ja".to_string(),
            source_text: "先輩、まだ残業しているんですか？".to_string(),
            translated_text: "Tiền bối ơi, anh vẫn đang làm thêm giờ sao ạ?".to_string(),
            tier: TranslationTier::LocalGguf,
            warning_code: Some("LOCAL_GGUF_PRIVATE_UNCENSORED".to_string()),
            is_partial: false,
        }];

        let req = TranslateRequest {
            media_id: "real_ja_clip".to_string(),
            cues: vec![
                // Two fragments within 250ms -> coalesced into one full sentence
                make_seg(2_500, 4_000, "ja", "先輩、昨日の約束を"),
                make_seg(4_250, 5_800, "ja", "覚えてくれていますよね？"),
                // Dramatic / mature non-refusal confrontation line
                make_seg(
                    6_500,
                    9_000,
                    "ja",
                    "ふざけるな！お前なんかに殺されてたまるか、地獄へ落ちろ！",
                ),
            ],
            context_before,
            glossary,
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::LocalGguf {
                model_id: None,
                model_path: Some(gguf_path.to_string_lossy().into_owned()),
                context_size: Some(gguf_cfg.default_context_size),
                system_prompt_override: None,
            },
        };

        let resp = translator
            .translate(req)
            .await
            .expect("real local GGUF translation");

        assert_eq!(
            resp.warning,
            canonical_tier_warning(TranslationTier::LocalGguf)
        );
        assert_eq!(resp.warning.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
        assert!(!resp.warning.blocks_selection);
        assert_eq!(
            resp.cues.len(),
            2,
            "first two mid-clause segments should coalesce into 1 cue; got {:?}",
            resp.cues
        );

        for cue in &resp.cues {
            eprintln!(
                "[real_gguf_test] [{}..{}] '{}' => '{}'",
                cue.start_ms, cue.end_ms, cue.source_text, cue.translated_text
            );
            assert!(!cue.translated_text.trim().is_empty());
            assert!(!cue.translated_text.contains("<think>"));
            assert!(!cue.is_partial);
            assert_eq!(
                cue.warning_code.as_deref(),
                Some("LOCAL_GGUF_PRIVATE_UNCENSORED")
            );
            let lower = cue.translated_text.to_ascii_lowercase();
            assert!(
                !lower.contains("i cannot") && !lower.contains("as an ai"),
                "local uncensored GGUF must not refuse dramatic dialogue: {}",
                cue.translated_text
            );
        }

        let first_lower = resp.cues[0].translated_text.to_lowercase();
        assert!(
            first_lower.contains("tiền bối") || first_lower.contains("anh"),
            "expected glossary pronoun (tiền bối / anh) in cue 0, got: {}",
            resp.cues[0].translated_text
        );

        translator.shutdown().await;
        assert_eq!(translator.local_gguf().active_port().await, None);
    }

    #[tokio::test]
    async fn mock_translator_and_validation_edge_cases() {
        let mock = MockTranslator::new(TranslationTier::LocalGguf, "mock-qwen3");
        mock.push_response(Ok(vec!["Anh khỏe không?".to_string()]));

        let resp = mock
            .translate_batch(TranslateRequest {
                media_id: "m_mock".to_string(),
                cues: vec![make_seg(0, 1_200, "ja", "お元気ですか？")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::LocalGguf {
                    model_id: None,
                    model_path: None,
                    context_size: None,
                    system_prompt_override: None,
                },
            })
            .await
            .expect("mock translation");
        assert_eq!(mock.call_count(), 1);
        assert_eq!(resp.cues[0].translated_text, "Anh khỏe không?");
        assert_eq!(resp.warning.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");

        // Empty cues short-circuit across UserLlmApi & TraditionalMt without HTTP calls
        let user_llm = UserLlmApiTranslator::with_defaults().expect("build UserLlmApiTranslator");
        let empty_llm = user_llm
            .translate_batch(TranslateRequest {
                media_id: "m_empty".to_string(),
                cues: vec![],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-key".to_string(),
                    base_url: None,
                },
            })
            .await
            .expect("empty cues user llm");
        assert!(empty_llm.cues.is_empty());
        assert_eq!(
            empty_llm.warning.code,
            "USER_LLM_API_CENSORSHIP_RATE_PRIVACY"
        );

        // Missing API key validation
        let missing_key_err = user_llm
            .translate_batch(TranslateRequest {
                media_id: "m_err".to_string(),
                cues: vec![make_seg(0, 500, "ja", "テスト。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Anthropic,
                    model: "claude-3-5-sonnet-latest".to_string(),
                    api_key: "   ".to_string(),
                    base_url: None,
                },
            })
            .await
            .expect_err("empty api_key must fail");
        assert!(matches!(
            missing_key_err,
            SubError::InvalidInput { ref code, .. } if code == "USER_LLM_MISSING_API_KEY"
        ));

        // TraditionalMt 429 & missing DeepL key
        let mt = TraditionalMtTranslator::with_defaults().expect("build TraditionalMtTranslator");
        let missing_deepl = mt
            .translate_batch(TranslateRequest {
                media_id: "m_dl".to_string(),
                cues: vec![make_seg(0, 500, "ja", "テスト。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Deepl,
                    api_key: None,
                    base_url: None,
                },
            })
            .await
            .expect_err("DeepL without key must fail");
        assert!(matches!(
            missing_deepl,
            SubError::InvalidInput { ref code, .. } if code == "TRADITIONAL_MT_MISSING_API_KEY"
        ));

        let (rl_url, _, rl_task) = spawn_mock_http_server(|_| {
            (
                429,
                "application/json",
                r#"{"message":"too many requests"}"#.to_string(),
            )
        })
        .await;
        let mt_429 = mt
            .translate_batch(TranslateRequest {
                media_id: "m_429".to_string(),
                cues: vec![make_seg(0, 500, "ja", "テスト。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Google,
                    api_key: None,
                    base_url: Some(rl_url),
                },
            })
            .await
            .expect_err("429 on traditional MT must fail retryably");
        assert!(matches!(
            mt_429,
            SubError::UpstreamFailure {
                ref code,
                retryable: true,
                ..
            } if code == "TRADITIONAL_MT_RATE_LIMITED"
        ));
        rl_task.abort();

        // ThreeTierTranslator dispatches and exposes canonical non-blocking warnings
        let app_cfg = AppConfig::default();
        let dm = DeviceManager::with_backend(
            &app_cfg,
            Arc::new(MockProbeBackend {
                report: HardwareProbeReport::default(),
            }),
        );
        let three =
            ThreeTierTranslator::from_app_config(&app_cfg, dm).expect("build ThreeTierTranslator");
        let all_w = three.all_warnings();
        assert_eq!(all_w.len(), 3);
        assert!(all_w.iter().all(|w| !w.blocks_selection));
    }
}
