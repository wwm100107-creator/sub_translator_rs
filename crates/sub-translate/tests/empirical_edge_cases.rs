use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sub_config::AppConfig;
use sub_device::DeviceManager;
use sub_translate::{
    build_translation_prompts, coalesce_asr_segments, parse_translation_response, LocalGgufConfig,
    LocalGgufTranslator, TraditionalMtTranslator, TranslateRequest, Translator,
    UserLlmApiTranslator, DEFAULT_COALESCE_MAX_CHARS, DEFAULT_COALESCE_MAX_DURATION_MS,
    DEFAULT_COALESCE_MAX_GAP_MS, DEFAULT_DEEPL_FREE_BASE_URL, DEFAULT_DEEPL_PRO_BASE_URL,
};
use sub_types::{
    ActiveDevice, AsrSegment, DevicePreference, GlossaryEntry, SubError, SubtitleCue, TierConfig,
    TraditionalMtProvider, TranslationTier, UserLlmProvider,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn seg(start_ms: u64, end_ms: u64, lang: &str, text: &str) -> AsrSegment {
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

fn workspace_runtime_dir() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("runtime");
    assert!(
        dir.is_dir(),
        "expected workspace runtime dir at {}",
        dir.display()
    );
    dir
}

fn find_cached_gguf(filename: &str) -> PathBuf {
    let cfg = AppConfig {
        runtime_dir: workspace_runtime_dir(),
        ..AppConfig::default()
    };
    let discovery = cfg.discover_models();
    for g in &discovery.gguf_models {
        if g.path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(filename))
        {
            return g.path.clone();
        }
    }
    panic!("expected cached GGUF {filename} in HuggingFace cache or runtime/models");
}

fn count_llama_server_processes() -> usize {
    let output = Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"])
        .output()
        .expect("run tasklist");
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .filter(|line| line.to_ascii_lowercase().contains("llama-server.exe"))
        .count()
}

struct RecordedReq {
    #[allow(dead_code)]
    method: String,
    #[allow(dead_code)]
    path_and_query: String,
    headers: Vec<(String, String)>,
    body: String,
}

async fn spawn_mock_http<F>(
    handler: F,
) -> (
    String,
    Arc<tokio::sync::Mutex<Vec<RecordedReq>>>,
    tokio::task::JoinHandle<()>,
)
where
    F: Fn(&RecordedReq) -> (u16, &'static str, String) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock listener");
    let port = listener.local_addr().unwrap().port();
    let base_url = format!("http://127.0.0.1:{port}");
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
                let req_line = lines.next().unwrap_or("");
                let mut parts = req_line.split_whitespace();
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
                let body = String::from_utf8_lossy(
                    &buf[header_end..(header_end + content_length).min(buf.len())],
                )
                .into_owned();

                let req = RecordedReq {
                    method,
                    path_and_query,
                    headers,
                    body,
                };
                let (status, content_type, resp_body) = handler_fn(&req);
                recorded_req.lock().await.push(req);

                let resp = format!(
                    "HTTP/1.1 {status} Status\r\n\
                     Content-Type: {content_type}\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n\
                     {resp_body}",
                    resp_body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    (base_url, recorded, handle)
}

#[tokio::test]
async fn probe_local_gguf_cuda_cpu_switch_and_no_orphan_processes() {
    let qwen4_path = find_cached_gguf("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    let qwen8_path = find_cached_gguf("Qwen3-8B-IQ4_XS.gguf");
    let runtime_dir = workspace_runtime_dir();

    // Ensure clean baseline before test
    assert_eq!(
        count_llama_server_processes(),
        0,
        "expected 0 pre-existing llama-server.exe processes"
    );

    // 0. Empty cues batch on LocalGgufTranslator must succeed without spawning llama-server.exe
    let empty_cfg = AppConfig {
        device: DevicePreference::Auto,
        runtime_dir: runtime_dir.clone(),
        gguf_model_path: Some(qwen4_path.clone()),
        ..AppConfig::default()
    };
    let empty_dm = DeviceManager::new(&empty_cfg);
    let empty_translator =
        LocalGgufTranslator::new(LocalGgufConfig::from_app_config(&empty_cfg), empty_dm).unwrap();
    let empty_resp = empty_translator
        .translate_batch(TranslateRequest {
            media_id: "empty_vid".to_string(),
            cues: vec![],
            context_before: vec![],
            glossary: vec![],
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::LocalGguf {
                model_id: None,
                model_path: Some(qwen4_path.to_string_lossy().into_owned()),
                context_size: Some(4096),
                system_prompt_override: None,
            },
        })
        .await
        .expect("empty cues LocalGguf must succeed");
    assert!(empty_resp.cues.is_empty());
    assert!(!empty_resp.warning.blocks_selection);
    assert_eq!(empty_translator.active_port().await, None);
    assert_eq!(count_llama_server_processes(), 0);

    // 1. CUDA run with mixed Japanese + English segments, glossary, and sliding window
    let cuda_cfg = AppConfig {
        device: DevicePreference::Auto,
        runtime_dir: runtime_dir.clone(),
        gguf_model_path: Some(qwen4_path.clone()),
        ..AppConfig::default()
    };
    let cuda_dm = DeviceManager::new(&cuda_cfg);
    assert_eq!(cuda_dm.active_device(), ActiveDevice::Cuda);

    let mut gguf_cfg = LocalGgufConfig::from_app_config(&cuda_cfg);
    gguf_cfg.startup_timeout = Duration::from_secs(90);
    gguf_cfg.request_timeout = Duration::from_secs(60);
    let translator = LocalGgufTranslator::new(gguf_cfg, cuda_dm.clone()).unwrap();

    let glossary = vec![GlossaryEntry {
        speaker: Some("後輩".to_string()),
        source_term: "先輩".to_string(),
        target_pronoun_or_term: "tiền bối / anh".to_string(),
        relationship_note: Some("junior->senior male, respectful".to_string()),
    }];
    let context_before = vec![SubtitleCue {
        id: "ctx_prev".to_string(),
        media_id: "mix_vid".to_string(),
        start_ms: 0,
        end_ms: 2_000,
        source_lang: "ja".to_string(),
        source_text: "先輩、大丈夫ですか？".to_string(),
        translated_text: "Tiền bối ơi, anh có sao không ạ?".to_string(),
        tier: TranslationTier::LocalGguf,
        warning_code: Some("LOCAL_GGUF_PRIVATE_UNCENSORED".to_string()),
        is_partial: false,
    }];

    let cuda_resp = translator
        .translate_batch(TranslateRequest {
            media_id: "mix_vid".to_string(),
            cues: vec![
                seg(2_500, 4_500, "ja", "先輩、明日の会議は"),
                seg(4_700, 6_500, "ja", "午前九時からですよね？"),
                seg(
                    7_000,
                    9_500,
                    "en",
                    "Don't forget to bring the signed contract.",
                ),
            ],
            context_before: context_before.clone(),
            glossary: glossary.clone(),
            source_lang: "auto".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::LocalGguf {
                model_id: None,
                model_path: Some(qwen4_path.to_string_lossy().into_owned()),
                context_size: Some(4096),
                system_prompt_override: None,
            },
        })
        .await
        .expect("CUDA mixed ja+en translation");

    assert!(!cuda_resp.warning.blocks_selection);
    assert_eq!(cuda_resp.warning.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
    assert_eq!(
        translator.active_server_device().await,
        Some(ActiveDevice::Cuda)
    );
    assert_eq!(cuda_resp.cues.len(), 2);
    assert_eq!(cuda_resp.cues[0].source_lang, "ja");
    assert_eq!(cuda_resp.cues[1].source_lang, "en");
    for cue in &cuda_resp.cues {
        eprintln!(
            "[CUDA {}] {} => {}",
            cue.source_lang, cue.source_text, cue.translated_text
        );
        assert!(!cue.translated_text.trim().is_empty());
        assert_eq!(
            cue.id,
            SubtitleCue::compute_id(
                "mix_vid",
                cue.start_ms,
                cue.end_ms,
                TranslationTier::LocalGguf
            )
        );
    }
    assert_eq!(count_llama_server_processes(), 1);

    // 2. Switch model_path to Qwen3-8B-IQ4_XS.gguf and verify old process was replaced (still 1, not 2)
    let switch_resp = translator
        .translate_batch(TranslateRequest {
            media_id: "mix_vid".to_string(),
            cues: vec![seg(10_000, 12_000, "ja", "わかりました。すぐ準備します。")],
            context_before: context_before.clone(),
            glossary: glossary.clone(),
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::LocalGguf {
                model_id: None,
                model_path: Some(qwen8_path.to_string_lossy().into_owned()),
                context_size: Some(2048),
                system_prompt_override: None,
            },
        })
        .await
        .expect("switched model_path translation");
    assert_eq!(switch_resp.cues.len(), 1);
    assert!(!switch_resp.cues[0].translated_text.trim().is_empty());
    assert_eq!(
        count_llama_server_processes(),
        1,
        "switching model_path must terminate old llama-server before spawning new one"
    );

    translator.shutdown().await;
    assert_eq!(translator.active_port().await, None);
    assert_eq!(
        count_llama_server_processes(),
        0,
        "shutdown() must leave ZERO llama-server.exe processes"
    );

    // 3. Forced DevicePreference::Cpu (-ngl 0) against Qwen3-4B-Instruct-2507-Q4_K_M.gguf
    let cpu_cfg = AppConfig {
        device: DevicePreference::Cpu,
        runtime_dir,
        gguf_model_path: Some(qwen4_path.clone()),
        ..AppConfig::default()
    };
    let cpu_dm = DeviceManager::new(&cpu_cfg);
    assert_eq!(cpu_dm.active_device(), ActiveDevice::Cpu);

    let mut cpu_gguf_cfg = LocalGgufConfig::from_app_config(&cpu_cfg);
    cpu_gguf_cfg.startup_timeout = Duration::from_secs(90);
    cpu_gguf_cfg.request_timeout = Duration::from_secs(90);
    let cpu_translator = LocalGgufTranslator::new(cpu_gguf_cfg, cpu_dm.clone()).unwrap();

    let cpu_resp = cpu_translator
        .translate_batch(TranslateRequest {
            media_id: "cpu_vid".to_string(),
            cues: vec![
                seg(0, 2_000, "ja", "おはようございます、先輩！"),
                seg(2_300, 4_500, "en", "Good morning, let's get started."),
            ],
            context_before,
            glossary,
            source_lang: "auto".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::LocalGguf {
                model_id: None,
                model_path: Some(qwen4_path.to_string_lossy().into_owned()),
                context_size: Some(2048),
                system_prompt_override: None,
            },
        })
        .await
        .expect("forced CPU (-ngl 0) Qwen3-4B translation");

    assert_eq!(
        cpu_translator.active_server_device().await,
        Some(ActiveDevice::Cpu)
    );
    assert_eq!(cpu_resp.cues.len(), 2);
    for cue in &cpu_resp.cues {
        eprintln!(
            "[CPU {}] {} => {}",
            cue.source_lang, cue.source_text, cue.translated_text
        );
        assert!(!cue.translated_text.trim().is_empty());
    }

    cpu_translator.shutdown().await;
    assert_eq!(
        count_llama_server_processes(),
        0,
        "CPU shutdown() must leave ZERO llama-server.exe processes"
    );
}

#[tokio::test]
async fn probe_user_llm_api_adversarial_http_mocks() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_clone = Arc::clone(&calls);

    let (base_url, reqs, task) = spawn_mock_http(move |req| {
        calls_clone.fetch_add(1, Ordering::Relaxed);
        if req.body.contains("CASE_429") {
            return (
                429,
                "application/json",
                r#"{"error":{"message":"Rate limit reached"}}"#.to_string(),
            );
        }
        if req.body.contains("CASE_401") {
            return (
                401,
                "application/json",
                r#"{"error":{"message":"Invalid API key"}}"#.to_string(),
            );
        }
        if req.body.contains("CASE_OPENAI_CONTENT_FILTER") {
            return (
                200,
                "application/json",
                r#"{"choices":[{"finish_reason":"content_filter","message":{"content":null}}]}"#
                    .to_string(),
            );
        }
        if req.body.contains("CASE_OPENAI_REFUSAL_FIELD") {
            return (
                200,
                "application/json",
                r#"{"choices":[{"finish_reason":"stop","message":{"content":null,"refusal":"I cannot assist with that."}}]}"#
                    .to_string(),
            );
        }
        if req.body.contains("CASE_GEMINI_SAFETY") {
            return (
                200,
                "application/json",
                r#"{"candidates":[{"finishReason":"SAFETY"}]}"#.to_string(),
            );
        }
        if req.body.contains("CASE_GEMINI_PROMPT_BLOCK") {
            return (
                200,
                "application/json",
                r#"{"promptFeedback":{"blockReason":"SAFETY"},"candidates":[]}"#.to_string(),
            );
        }
        if req.body.contains("CASE_ANTHROPIC_REFUSAL") {
            return (
                200,
                "application/json",
                r#"{"stop_reason":"refusal","content":[]}"#.to_string(),
            );
        }
        if req.body.contains("CASE_MALFORMED_JSON") {
            return (200, "application/json", "{not valid json".to_string());
        }
        (
            200,
            "application/json",
            r#"{"choices":[{"finish_reason":"stop","message":{"content":"[{\"idx\":0,\"vi\":\"Xin chào\"}]"}},]}"#.to_string(),
        )
    })
    .await;

    let llm = UserLlmApiTranslator::with_defaults().unwrap();

    // 1. Empty cues batch (and whitespace-only cues) must return Ok without hitting network!
    for empty_cues in [vec![], vec![seg(0, 500, "ja", "   \n\t  ")]] {
        let resp = llm
            .translate_batch(TranslateRequest {
                media_id: "m_empty".to_string(),
                cues: empty_cues,
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-test".to_string(),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .expect("empty cues must return Ok");
        assert!(resp.cues.is_empty());
        assert!(!resp.warning.blocks_selection);
        assert_eq!(resp.warning.code, "USER_LLM_API_CENSORSHIP_RATE_PRIVACY");
    }
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "empty/whitespace cues must NOT hit network"
    );
    assert!(reqs.lock().await.is_empty());

    // 2. 429 rate limit
    let err_429 = llm
        .translate_batch(TranslateRequest {
            media_id: "m1".to_string(),
            cues: vec![seg(0, 1000, "ja", "CASE_429")],
            context_before: vec![],
            glossary: vec![],
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::UserLlmApi {
                provider: UserLlmProvider::OpenAi,
                model: "gpt-4o-mini".to_string(),
                api_key: "sk-test".to_string(),
                base_url: Some(base_url.clone()),
            },
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err_429,
        SubError::UpstreamFailure {
            ref code,
            retryable: true,
            ..
        } if code == "USER_LLM_RATE_LIMITED"
    ));

    // 3. 401 auth error
    let err_401 = llm
        .translate_batch(TranslateRequest {
            media_id: "m1".to_string(),
            cues: vec![seg(0, 1000, "ja", "CASE_401")],
            context_before: vec![],
            glossary: vec![],
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::UserLlmApi {
                provider: UserLlmProvider::Anthropic,
                model: "claude-3-5-sonnet-latest".to_string(),
                api_key: "bad-key".to_string(),
                base_url: Some(base_url.clone()),
            },
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err_401,
        SubError::UpstreamFailure {
            ref code,
            retryable: false,
            ..
        } if code == "USER_LLM_AUTH_ERROR"
    ));

    // 4. OpenAI content_filter & refusal field
    for marker in ["CASE_OPENAI_CONTENT_FILTER", "CASE_OPENAI_REFUSAL_FIELD"] {
        let err = llm
            .translate_batch(TranslateRequest {
                media_id: "m1".to_string(),
                cues: vec![seg(0, 1000, "ja", marker)],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::OpenAi,
                    model: "gpt-4o-mini".to_string(),
                    api_key: "sk-test".to_string(),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                SubError::UpstreamFailure {
                    ref code,
                    retryable: false,
                    ..
                } if code == "USER_LLM_SAFETY_REFUSAL"
            ),
            "expected USER_LLM_SAFETY_REFUSAL for {marker}, got {err:?}"
        );
    }

    // 5. Gemini SAFETY & promptFeedback blockReason
    for marker in ["CASE_GEMINI_SAFETY", "CASE_GEMINI_PROMPT_BLOCK"] {
        let err = llm
            .translate_batch(TranslateRequest {
                media_id: "m1".to_string(),
                cues: vec![seg(0, 1000, "ja", marker)],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Gemini,
                    model: "gemini-2.5-flash".to_string(),
                    api_key: "gem-test".to_string(),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                SubError::UpstreamFailure {
                    ref code,
                    retryable: false,
                    ..
                } if code == "USER_LLM_SAFETY_REFUSAL"
            ),
            "expected USER_LLM_SAFETY_REFUSAL for {marker}, got {err:?}"
        );
    }

    // 6. Anthropic refusal
    let err_anth_refusal = llm
        .translate_batch(TranslateRequest {
            media_id: "m1".to_string(),
            cues: vec![seg(0, 1000, "ja", "CASE_ANTHROPIC_REFUSAL")],
            context_before: vec![],
            glossary: vec![],
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::UserLlmApi {
                provider: UserLlmProvider::Anthropic,
                model: "claude-3-5-sonnet-latest".to_string(),
                api_key: "ant-test".to_string(),
                base_url: Some(base_url.clone()),
            },
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err_anth_refusal,
        SubError::UpstreamFailure {
            ref code,
            retryable: false,
            ..
        } if code == "USER_LLM_SAFETY_REFUSAL"
    ));

    // 7. Malformed JSON response across all 3 providers
    for provider in [
        UserLlmProvider::OpenAi,
        UserLlmProvider::Anthropic,
        UserLlmProvider::Gemini,
    ] {
        let err_bad = llm
            .translate_batch(TranslateRequest {
                media_id: "m1".to_string(),
                cues: vec![seg(0, 1000, "ja", "CASE_MALFORMED_JSON")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::UserLlmApi {
                    provider,
                    model: "test-model".to_string(),
                    api_key: "k".to_string(),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .unwrap_err();
        assert!(
            matches!(
                err_bad,
                SubError::UpstreamFailure {
                    ref code,
                    retryable: true,
                    ..
                } if code == "USER_LLM_BAD_JSON"
            ),
            "expected USER_LLM_BAD_JSON for {provider:?}, got {err_bad:?}"
        );
    }

    task.abort();
}

#[tokio::test]
async fn probe_traditional_mt_adversarial_mocks() {
    assert_eq!(DEFAULT_DEEPL_FREE_BASE_URL, "https://api-free.deepl.com");
    assert_eq!(DEFAULT_DEEPL_PRO_BASE_URL, "https://api.deepl.com");

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_clone = Arc::clone(&calls);

    let (base_url, reqs, task) = spawn_mock_http(move |req| {
        calls_clone.fetch_add(1, Ordering::Relaxed);
        if req.path_and_query.contains("CASE_429") || req.body.contains("CASE_429") {
            return (
                429,
                "application/json",
                r#"{"message":"too many requests"}"#.to_string(),
            );
        }
        if req.path_and_query.starts_with("/translate_a/single") {
            return (
                200,
                "application/json",
                r#"[[["V1 ","S1",null,null,1],["V2","S2",null,null,1]],null,"ja"]"#.to_string(),
            );
        }
        if req.path_and_query.starts_with("/v2/translate") {
            return (
                200,
                "application/json",
                r#"{"translations":[{"text":"Bản dịch DeepL"}]}"#.to_string(),
            );
        }
        (404, "text/plain", "not found".to_string())
    })
    .await;

    let mt = TraditionalMtTranslator::with_defaults().unwrap();

    // 1. Empty cues batch -> Ok empty cues without hitting network
    for provider in [TraditionalMtProvider::Google, TraditionalMtProvider::Deepl] {
        let resp = mt
            .translate_batch(TranslateRequest {
                media_id: "m_empty".to_string(),
                cues: vec![],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider,
                    api_key: Some("k".to_string()),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .expect("empty cues MT must succeed");
        assert!(resp.cues.is_empty());
        assert_eq!(resp.warning.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
        assert!(!resp.warning.blocks_selection);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    // 2. Google keyless multi-sentence array response [[["V1 ","S1",...],["V2","S2",...]]]
    let gtx_resp = mt
        .translate_batch(TranslateRequest {
            media_id: "m_gtx".to_string(),
            cues: vec![seg(0, 2_000, "ja", "S1。S2。")],
            context_before: vec![],
            glossary: vec![],
            source_lang: "ja".to_string(),
            target_lang: "vi".to_string(),
            tier_config: TierConfig::TraditionalMt {
                provider: TraditionalMtProvider::Google,
                api_key: None,
                base_url: Some(base_url.clone()),
            },
        })
        .await
        .expect("Google keyless multi-sentence");
    assert_eq!(gtx_resp.warning.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
    assert!(!gtx_resp.warning.blocks_selection);
    assert_eq!(gtx_resp.cues[0].translated_text, "V1 V2");

    // 3. Missing DeepL API key (None and whitespace) -> InvalidInput
    for key in [None, Some("   ".to_string())] {
        let err = mt
            .translate_batch(TranslateRequest {
                media_id: "m_dl_nokey".to_string(),
                cues: vec![seg(0, 1_000, "ja", "テスト。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Deepl,
                    api_key: key,
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            SubError::InvalidInput { ref code, .. } if code == "TRADITIONAL_MT_MISSING_API_KEY"
        ));
    }

    // 4. DeepL :fx free vs paid key header and mock call
    for key in ["abc-free:fx", "abc-pro-key"] {
        let resp = mt
            .translate_batch(TranslateRequest {
                media_id: "m_dl".to_string(),
                cues: vec![seg(0, 1_000, "ja", "テスト。")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: TierConfig::TraditionalMt {
                    provider: TraditionalMtProvider::Deepl,
                    api_key: Some(key.to_string()),
                    base_url: Some(base_url.clone()),
                },
            })
            .await
            .expect("DeepL translation");
        assert_eq!(resp.cues[0].translated_text, "Bản dịch DeepL");
        assert_eq!(resp.warning.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
        assert!(!resp.warning.blocks_selection);
    }
    {
        let recorded = reqs.lock().await;
        assert!(recorded.iter().any(|r| r
            .headers
            .iter()
            .any(|(k, v)| k == "authorization" && v == "DeepL-Auth-Key abc-free:fx")));
        assert!(recorded.iter().any(|r| r
            .headers
            .iter()
            .any(|(k, v)| k == "authorization" && v == "DeepL-Auth-Key abc-pro-key")));
    }

    // 5. HTTP 429 on Google & DeepL
    for cfg in [
        TierConfig::TraditionalMt {
            provider: TraditionalMtProvider::Google,
            api_key: None,
            base_url: Some(base_url.clone()),
        },
        TierConfig::TraditionalMt {
            provider: TraditionalMtProvider::Deepl,
            api_key: Some("k:fx".to_string()),
            base_url: Some(base_url.clone()),
        },
    ] {
        let err = mt
            .translate_batch(TranslateRequest {
                media_id: "m_429".to_string(),
                cues: vec![seg(0, 1_000, "ja", "CASE_429")],
                context_before: vec![],
                glossary: vec![],
                source_lang: "ja".to_string(),
                target_lang: "vi".to_string(),
                tier_config: cfg,
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            SubError::UpstreamFailure {
                ref code,
                retryable: true,
                ..
            } if code == "TRADITIONAL_MT_RATE_LIMITED"
        ));
    }

    task.abort();
}

#[test]
fn probe_coalesce_and_prompt_parser_edge_cases() {
    // 1. Empty & whitespace-only input
    assert!(coalesce_asr_segments(&[], DEFAULT_COALESCE_MAX_GAP_MS).is_empty());
    assert!(
        coalesce_asr_segments(&[seg(0, 500, "ja", "  \t ")], DEFAULT_COALESCE_MAX_GAP_MS)
            .is_empty()
    );

    // 2. Single segment (including inverted end_ms < start_ms)
    let single = coalesce_asr_segments(&[seg(2_000, 1_500, "ja", "  テスト  ")], 600);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].start_ms, 2_000);
    assert_eq!(single[0].end_ms, 2_000);
    assert_eq!(single[0].text, "テスト");

    // 3. Exact > 12s and > 160 chars boundary checks
    let exact_12s = coalesce_asr_segments(
        &[
            seg(0, 5_000, "ja", "これはちょうど"),
            seg(
                5_200,
                DEFAULT_COALESCE_MAX_DURATION_MS,
                "ja",
                "十二秒です。",
            ),
        ],
        600,
    );
    assert_eq!(exact_12s.len(), 1, "12_000ms combined must merge");

    let over_12s = coalesce_asr_segments(
        &[
            seg(0, 5_000, "ja", "これは"),
            seg(
                5_200,
                DEFAULT_COALESCE_MAX_DURATION_MS + 1,
                "ja",
                "十二秒超え。",
            ),
        ],
        600,
    );
    assert_eq!(over_12s.len(), 2, "> 12_000ms combined must NOT merge");

    let s1 = "あ".repeat(100);
    let s2_fit = "い".repeat(DEFAULT_COALESCE_MAX_CHARS - 100);
    let s2_over = "い".repeat(DEFAULT_COALESCE_MAX_CHARS - 100 + 1);
    assert_eq!(
        coalesce_asr_segments(
            &[seg(0, 1_000, "ja", &s1), seg(1_100, 2_000, "ja", &s2_fit)],
            600
        )
        .len(),
        1,
        "exact 160 chars must merge"
    );
    assert_eq!(
        coalesce_asr_segments(
            &[seg(0, 1_000, "ja", &s1), seg(1_100, 2_000, "ja", &s2_over)],
            600
        )
        .len(),
        2,
        "161 chars must NOT merge"
    );

    // 4. Prompt builder preserves single/multi segments
    let prompts = build_translation_prompts(
        &[seg(0, 1_000, "ja", "行くぞ！")],
        &[],
        &[],
        "ja",
        "vi",
        None,
    );
    assert!(prompts.user.contains("行くぞ！"));

    // 5. Parser: markdown fences + prose + mismatched JSON length (fewer items)
    let fewer_err =
        parse_translation_response("```json\n[{\"idx\": 0, \"vi\": \"Chỉ một câu\"}]\n```", 2)
            .unwrap_err();
    assert!(matches!(
        fewer_err,
        SubError::UpstreamFailure { ref code, .. } if code == "TRANSLATE_PARSE_ERROR"
    ));

    // 6. Probe partial JSON / empty JSON array / valid indexed-bracket fallback handling!
    let empty_arr = parse_translation_response("[]", 1);
    let partial_1line = parse_translation_response(r#"[{"idx": 0, "vi": "Xin chào""#, 1);
    let partial_multiline = parse_translation_response(
        "[\n  {\"idx\": 0, \"vi\": \"Mot\"},\n  {\"idx\": 1, \"vi\":",
        2,
    );
    let prose_plus_partial =
        parse_translation_response("Here is the output:\n[{\"idx\": 0, \"vi\": \"Mot\"", 2);
    let empty_vi_obj = parse_translation_response(r#"{"idx": 0, "vi": ""}"#, 1);
    let bracket_indexed =
        parse_translation_response("[0] Câu một.\n[1] Câu hai.", 2).expect("bracket indexed lines");
    assert_eq!(bracket_indexed, vec!["Câu một.", "Câu hai."]);

    assert!(
        empty_arr.is_err(),
        "empty JSON array '[]' must fail cleanly: {empty_arr:?}"
    );
    assert!(
        partial_1line.is_err(),
        "truncated single-line JSON must fail cleanly: {partial_1line:?}"
    );
    assert!(
        partial_multiline.is_err(),
        "truncated multi-line JSON must fail cleanly: {partial_multiline:?}"
    );
    assert!(
        prose_plus_partial.is_err(),
        "prose + truncated JSON must fail cleanly: {prose_plus_partial:?}"
    );
    assert!(
        empty_vi_obj.is_err(),
        "empty vi JSON object must fail cleanly: {empty_vi_obj:?}"
    );
}
