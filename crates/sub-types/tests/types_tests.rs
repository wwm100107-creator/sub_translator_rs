use sub_types::{
    all_tier_warnings, canonical_tier_warning, glossary_hash, ActiveDevice, ApiErrorBody,
    ApiErrorEnvelope, AsrSegment, DevicePreference, DeviceStatus, EngineHealth, GlossaryDocument,
    GlossaryEntry, MediaInfo, MediaRegisterRequest, MediaSourceType, SchedulerEvent, SubError,
    SubtitleCue, SubtitleQueryParams, SyncRequest, SyncResponse, TierConfig, TierWarning,
    TimeRangeMs, TraditionalMtProvider, TranslationTier, UserLlmProvider, WarningSeverity,
    WsClientMessage,
};

#[test]
fn device_types_serde_roundtrip() {
    let status = DeviceStatus {
        preference: DevicePreference::Auto,
        active_device: ActiveDevice::Cuda,
        cuda_available: true,
        gpu_name: Some("NVIDIA RTX 2000 Ada".to_string()),
        vram_mb: Some(8188),
        fallback_reason: None,
    };
    let json = serde_json::to_string(&status).expect("serialize DeviceStatus");
    assert!(json.contains("\"auto\""));
    assert!(json.contains("\"cuda\""));
    let decoded: DeviceStatus = serde_json::from_str(&json).expect("deserialize DeviceStatus");
    assert_eq!(decoded, status);

    let health = EngineHealth {
        ready: true,
        active_device: ActiveDevice::Cpu,
        detail: Some("int8 cpu mode".to_string()),
    };
    let h_json = serde_json::to_string(&health).expect("serialize EngineHealth");
    let h_decoded: EngineHealth = serde_json::from_str(&h_json).expect("deserialize EngineHealth");
    assert_eq!(h_decoded, health);
}

#[test]
fn tier_config_tagged_serde_roundtrip() {
    let configs = vec![
        TierConfig::LocalGguf {
            model_id: Some("qwen3-4b".to_string()),
            model_path: Some("C:/models/qwen3.gguf".to_string()),
            context_size: Some(4096),
            system_prompt_override: None,
        },
        TierConfig::UserLlmApi {
            provider: UserLlmProvider::OpenAi,
            model: "gpt-4o-mini".to_string(),
            api_key: "sk-test".to_string(),
            base_url: Some("http://127.0.0.1:9999/v1".to_string()),
        },
        TierConfig::TraditionalMt {
            provider: TraditionalMtProvider::Deepl,
            api_key: Some("key:fx".to_string()),
            base_url: None,
        },
    ];

    for cfg in configs {
        let json = serde_json::to_string(&cfg).expect("serialize TierConfig");
        let parsed_val: serde_json::Value = serde_json::from_str(&json).expect("parse value");
        assert_eq!(
            parsed_val.get("tier").and_then(|v| v.as_str()),
            Some(cfg.tier().as_str())
        );
        let decoded: TierConfig = serde_json::from_str(&json).expect("deserialize TierConfig");
        assert_eq!(decoded, cfg);
    }
}

#[test]
fn canonical_warnings_meet_contract_and_never_block() {
    let all = all_tier_warnings();
    assert_eq!(all.len(), 3);

    for warning in &all {
        assert!(
            !warning.blocks_selection,
            "tier {:?} must NEVER block selection",
            warning.tier
        );
        assert_eq!(*warning, canonical_tier_warning(warning.tier));
        assert_eq!(*warning, warning.tier.canonical_warning());

        let json = serde_json::to_string(warning).expect("serialize TierWarning");
        let decoded: TierWarning = serde_json::from_str(&json).expect("deserialize TierWarning");
        assert_eq!(decoded, *warning);
    }

    let local = canonical_tier_warning(TranslationTier::LocalGguf);
    assert_eq!(local.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
    assert_eq!(local.severity, WarningSeverity::Info);
    assert!(!local.blocks_selection);
    assert!(local.message_en.to_lowercase().contains("uncensored"));
    assert!(local.message_vi.to_lowercase().contains("cục bộ"));

    let llm = canonical_tier_warning(TranslationTier::UserLlmApi);
    assert_eq!(llm.code, "USER_LLM_API_CENSORSHIP_RATE_PRIVACY");
    assert_eq!(llm.severity, WarningSeverity::Warning);
    assert!(!llm.blocks_selection);
    let llm_en = llm.message_en.to_lowercase();
    assert!(llm_en.contains("safety filters") && llm_en.contains("censorship"));
    assert!(llm_en.contains("rate limits") && llm_en.contains("latency"));
    assert!(llm_en.contains("privacy"));
    let llm_vi = llm.message_vi.to_lowercase();
    assert!(llm_vi.contains("kiểm duyệt"));
    assert!(llm_vi.contains("giới hạn tốc độ") || llm_vi.contains("rate limit"));
    assert!(llm_vi.contains("quyền riêng tư"));

    let mt = canonical_tier_warning(TranslationTier::TraditionalMt);
    assert_eq!(mt.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
    assert_eq!(mt.severity, WarningSeverity::Warning);
    assert!(!mt.blocks_selection);
    let mt_en = mt.message_en.to_lowercase();
    assert!(mt_en.contains("not blocked"));
    assert!(mt_en.contains("word-by-word"));
    assert!(
        mt_en.contains("literal")
            && mt_en.contains("soulless")
            && mt_en.contains("stiff")
            && mt_en.contains("wrong pronouns")
            && mt_en.contains("nonsensical")
    );
    let mt_vi = mt.message_vi.to_lowercase();
    assert!(mt_vi.contains("không bị chặn"));
    assert!(mt_vi.contains("word-by-word"));
    assert!(
        mt_vi.contains("vô hồn")
            && mt_vi.contains("cứng nhắc")
            && mt_vi.contains("sai đại từ xưng hô")
            && mt_vi.contains("tối nghĩa")
    );
}

#[test]
fn glossary_hash_is_deterministic_and_sensitive() {
    let e1 = GlossaryEntry {
        speaker: Some("Tanaka".to_string()),
        source_term: "先輩".to_string(),
        target_pronoun_or_term: "tiền bối / anh".to_string(),
        relationship_note: Some("junior->senior male".to_string()),
    };
    let e2 = GlossaryEntry {
        speaker: None,
        source_term: "俺".to_string(),
        target_pronoun_or_term: "tôi / anh".to_string(),
        relationship_note: None,
    };

    let h_empty_1 = glossary_hash(&[]);
    let h_empty_2 = glossary_hash(&[]);
    assert_eq!(h_empty_1, h_empty_2);
    assert_eq!(h_empty_1.len(), 64);

    let h12 = glossary_hash(&[e1.clone(), e2.clone()]);
    let h21 = glossary_hash(&[e2.clone(), e1.clone()]);
    assert_eq!(h12, h21, "glossary_hash should be order-independent");

    let mut e1_modified = e1.clone();
    e1_modified.relationship_note = Some("junior->senior female".to_string());
    assert_ne!(
        glossary_hash(std::slice::from_ref(&e1)),
        glossary_hash(&[e1_modified])
    );

    // Ensure no concatenation collision ("ab"+"c" vs "a"+"bc")
    let col_a = GlossaryEntry {
        speaker: None,
        source_term: "ab".to_string(),
        target_pronoun_or_term: "c".to_string(),
        relationship_note: None,
    };
    let col_b = GlossaryEntry {
        speaker: None,
        source_term: "a".to_string(),
        target_pronoun_or_term: "bc".to_string(),
        relationship_note: None,
    };
    assert_ne!(glossary_hash(&[col_a]), glossary_hash(&[col_b]));

    let doc = GlossaryDocument {
        id: "anime-ep1".to_string(),
        entries: vec![e1, e2],
    };
    let json = serde_json::to_string(&doc).expect("serialize GlossaryDocument");
    let decoded: GlossaryDocument =
        serde_json::from_str(&json).expect("deserialize GlossaryDocument");
    assert_eq!(decoded, doc);
}

#[test]
fn subtitle_cue_compute_id_and_asr_segment_serde() {
    let id1 = SubtitleCue::compute_id("media-1", 1000, 3500, TranslationTier::LocalGguf);
    let id2 = SubtitleCue::compute_id("media-1", 1000, 3500, TranslationTier::LocalGguf);
    assert_eq!(id1, id2);
    assert_eq!(id1.len(), 64);

    assert_ne!(
        id1,
        SubtitleCue::compute_id("media-2", 1000, 3500, TranslationTier::LocalGguf)
    );
    assert_ne!(
        id1,
        SubtitleCue::compute_id("media-1", 1001, 3500, TranslationTier::LocalGguf)
    );
    assert_ne!(
        id1,
        SubtitleCue::compute_id("media-1", 1000, 3501, TranslationTier::LocalGguf)
    );
    assert_ne!(
        id1,
        SubtitleCue::compute_id("media-1", 1000, 3500, TranslationTier::TraditionalMt)
    );

    let seg = AsrSegment {
        start_ms: 1000,
        end_ms: 3500,
        language: "ja".to_string(),
        text: "おはようございます".to_string(),
        avg_logprob: Some(-0.25),
        no_speech_prob: Some(0.01),
        compression_ratio: Some(1.2),
    };
    let seg_json = serde_json::to_string(&seg).expect("serialize AsrSegment");
    let seg_dec: AsrSegment = serde_json::from_str(&seg_json).expect("deserialize AsrSegment");
    assert_eq!(seg_dec, seg);
}

#[test]
fn time_range_helpers_and_edge_cases() {
    let r1 = TimeRangeMs::new(1000, 3000);
    assert_eq!(r1.midpoint_ms(), 2000);
    assert_eq!(r1.duration_ms(), 2000);
    assert!(!r1.is_empty());

    let odd = TimeRangeMs::new(100, 103);
    assert_eq!(odd.midpoint_ms(), 101);

    let max_range = TimeRangeMs::new(u64::MAX - 10, u64::MAX);
    assert_eq!(max_range.midpoint_ms(), u64::MAX - 5);

    let empty = TimeRangeMs::new(500, 500);
    let inverted = TimeRangeMs::new(800, 500);
    assert!(empty.is_empty());
    assert!(inverted.is_empty());
    assert_eq!(inverted.duration_ms(), 0);
    assert_eq!(inverted.midpoint_ms(), 800);

    // Overlap checks (half-open [start, end))
    let a = TimeRangeMs::new(0, 1000);
    let b = TimeRangeMs::new(1000, 2000);
    let c = TimeRangeMs::new(999, 1500);
    assert!(!a.overlaps(&b));
    assert!(a.overlaps(&c));
    assert!(c.overlaps(&a));
    assert!(!a.overlaps(&empty));
    assert!(!empty.overlaps(&a));

    // Merge ranges
    assert_eq!(TimeRangeMs::merge_ranges(&[]), Vec::<TimeRangeMs>::new());
    assert_eq!(
        TimeRangeMs::merge_ranges(&[empty, inverted]),
        Vec::<TimeRangeMs>::new()
    );
    let merged = TimeRangeMs::merge_ranges(&[
        TimeRangeMs::new(5000, 7000),
        TimeRangeMs::new(0, 1000),
        TimeRangeMs::new(1000, 2500),
        TimeRangeMs::new(2000, 4000),
        empty,
        TimeRangeMs::new(6000, 6500),
    ]);
    assert_eq!(
        merged,
        vec![TimeRangeMs::new(0, 4000), TimeRangeMs::new(5000, 7000)]
    );
}

#[test]
fn sync_media_events_and_ws_serde_roundtrip() {
    let media_req = MediaRegisterRequest {
        source_type: MediaSourceType::HlsUrl,
        path_or_url: "http://127.0.0.1:8080/live/stream.m3u8".to_string(),
        title: Some("Sample Stream".to_string()),
        http_headers: Default::default(),
    };
    let mr_json = serde_json::to_string(&media_req).unwrap();
    assert_eq!(
        serde_json::from_str::<MediaRegisterRequest>(&mr_json).unwrap(),
        media_req
    );

    let media_info = MediaInfo {
        media_id: "abc123".to_string(),
        source_type: MediaSourceType::Upload,
        source_uri: "uploads/abc123.mp4".to_string(),
        title: None,
        duration_ms: Some(250_000),
        stream_url: "/api/v1/media/abc123/stream".to_string(),
        is_hls: false,
    };
    let mi_json = serde_json::to_string(&media_info).unwrap();
    assert_eq!(
        serde_json::from_str::<MediaInfo>(&mi_json).unwrap(),
        media_info
    );

    let sync_req = SyncRequest {
        media_id: "abc123".to_string(),
        position_ms: 10_000,
        language: "ja".to_string(),
        tier: TranslationTier::LocalGguf,
        glossary_id: Some("default".to_string()),
        tier_config: Some(TierConfig::LocalGguf {
            model_id: None,
            model_path: None,
            context_size: Some(4096),
            system_prompt_override: None,
        }),
    };
    let sr_json = serde_json::to_string(&sync_req).unwrap();
    assert_eq!(
        serde_json::from_str::<SyncRequest>(&sr_json).unwrap(),
        sync_req
    );

    // WsClientMessage::Sync flattens SyncRequest alongside "type": "sync"
    let ws_sync = WsClientMessage::Sync(sync_req.clone());
    let ws_json = serde_json::to_string(&ws_sync).unwrap();
    let ws_val: serde_json::Value = serde_json::from_str(&ws_json).unwrap();
    assert_eq!(ws_val.get("type").and_then(|v| v.as_str()), Some("sync"));
    assert_eq!(
        ws_val.get("media_id").and_then(|v| v.as_str()),
        Some("abc123")
    );
    assert_eq!(
        serde_json::from_str::<WsClientMessage>(&ws_json).unwrap(),
        ws_sync
    );

    let ws_ping = WsClientMessage::Ping;
    let ping_json = serde_json::to_string(&ws_ping).unwrap();
    assert_eq!(ping_json, r#"{"type":"ping"}"#);
    assert_eq!(
        serde_json::from_str::<WsClientMessage>(&ping_json).unwrap(),
        ws_ping
    );

    let cue = SubtitleCue {
        id: SubtitleCue::compute_id("abc123", 10_000, 12_500, TranslationTier::LocalGguf),
        media_id: "abc123".to_string(),
        start_ms: 10_000,
        end_ms: 12_500,
        source_lang: "ja".to_string(),
        source_text: "大丈夫ですか？".to_string(),
        translated_text: "Bạn có ổn không?".to_string(),
        tier: TranslationTier::LocalGguf,
        warning_code: Some("LOCAL_GGUF_PRIVATE_UNCENSORED".to_string()),
        is_partial: false,
    };

    let sync_resp = SyncResponse {
        media_id: "abc123".to_string(),
        position_ms: 10_000,
        duration_ms: None,
        cues: vec![cue.clone()],
        coverage: vec![TimeRangeMs::new(10_000, 30_000)],
        tier_warning: canonical_tier_warning(TranslationTier::LocalGguf),
        scheduled_jobs: 2,
        cache_hit: false,
    };
    let sresp_json = serde_json::to_string(&sync_resp).unwrap();
    assert_eq!(
        serde_json::from_str::<SyncResponse>(&sresp_json).unwrap(),
        sync_resp
    );

    let query = SubtitleQueryParams {
        media_id: "abc123".to_string(),
        language: Some("ja".to_string()),
        from_ms: Some(0),
        to_ms: Some(60_000),
        tier: Some(TranslationTier::TraditionalMt),
    };
    let q_json = serde_json::to_string(&query).unwrap();
    assert_eq!(
        serde_json::from_str::<SubtitleQueryParams>(&q_json).unwrap(),
        query
    );

    let events = vec![
        SchedulerEvent::CueReady {
            media_id: "abc123".to_string(),
            cue,
        },
        SchedulerEvent::WindowProgress {
            media_id: "abc123".to_string(),
            priority: "high".to_string(),
            range: TimeRangeMs::new(10_000, 30_000),
            status: "running".to_string(),
        },
        SchedulerEvent::CoverageUpdated {
            media_id: "abc123".to_string(),
            tier: TranslationTier::UserLlmApi,
            language: "ja".to_string(),
            coverage: vec![TimeRangeMs::new(10_000, 190_000)],
        },
        SchedulerEvent::TierWarningEmitted {
            media_id: "abc123".to_string(),
            warning: canonical_tier_warning(TranslationTier::TraditionalMt),
        },
        SchedulerEvent::JobError {
            media_id: "abc123".to_string(),
            code: "UPSTREAM_RATE_LIMIT".to_string(),
            message: "429 Too Many Requests".to_string(),
            retryable: true,
        },
    ];
    for ev in events {
        let ev_json = serde_json::to_string(&ev).unwrap();
        assert_eq!(
            serde_json::from_str::<SchedulerEvent>(&ev_json).unwrap(),
            ev
        );
    }
}

#[test]
fn sub_error_maps_all_http_statuses_and_envelopes() {
    let cases = vec![
        (
            SubError::invalid_input("BAD_REQUEST", "missing field"),
            400,
            "BAD_REQUEST",
            false,
        ),
        (
            SubError::not_found("MEDIA_NOT_FOUND", "no media"),
            404,
            "MEDIA_NOT_FOUND",
            false,
        ),
        (
            SubError::PayloadTooLarge {
                message: "over 2 GiB".to_string(),
            },
            413,
            "PAYLOAD_TOO_LARGE",
            false,
        ),
        (
            SubError::RangeNotSatisfiable {
                message: "invalid byte range".to_string(),
            },
            416,
            "RANGE_NOT_SATISFIABLE",
            false,
        ),
        (
            SubError::unprocessable("INVALID_M3U8", "bad playlist"),
            422,
            "INVALID_M3U8",
            false,
        ),
        (
            SubError::upstream("DEEPL_ERROR", "502 bad gateway", true),
            502,
            "DEEPL_ERROR",
            true,
        ),
        (
            SubError::unavailable("LLAMA_BUSY", "warming up", true),
            503,
            "LLAMA_BUSY",
            true,
        ),
        (
            SubError::timeout("ASR_TIMEOUT", "worker timed out"),
            504,
            "ASR_TIMEOUT",
            true,
        ),
        (
            SubError::internal("DB_FAILURE", "corrupt state"),
            500,
            "DB_FAILURE",
            false,
        ),
    ];

    for (err, expected_status, expected_code, expected_retryable) in cases {
        let (status, envelope) = err.to_http_status_and_envelope();
        assert_eq!(status, expected_status);
        assert_eq!(envelope.error.code, expected_code);
        assert_eq!(envelope.error.retryable, expected_retryable);
        assert!(!envelope.error.message.is_empty());

        let json = serde_json::to_string(&envelope).unwrap();
        let decoded: ApiErrorEnvelope = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, envelope);
    }

    let manual = ApiErrorEnvelope {
        error: ApiErrorBody {
            code: "TEST".to_string(),
            message: "msg".to_string(),
            retryable: false,
        },
    };
    let json = serde_json::to_string(&manual).unwrap();
    assert_eq!(
        serde_json::from_str::<ApiErrorEnvelope>(&json).unwrap(),
        manual
    );
}
