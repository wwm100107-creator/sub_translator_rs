use std::slice::from_ref;

use sub_types::{
    all_tier_warnings, canonical_tier_warning, glossary_hash, ApiErrorEnvelope, AsrSegment,
    GlossaryEntry, SchedulerEvent, SubtitleCue, SyncRequest, SyncResponse, TierConfig, TimeRangeMs,
    TraditionalMtProvider, TranslationTier, UserLlmProvider, WarningSeverity, WsClientMessage,
};

#[test]
fn time_range_merge_and_boundary_edge_cases() {
    // Empty input
    assert!(TimeRangeMs::merge_ranges(&[]).is_empty());

    // Only zero-width and inverted ranges (must not panic, must return empty)
    let bad_ranges = [
        TimeRangeMs::new(0, 0),
        TimeRangeMs::new(500, 500),
        TimeRangeMs::new(900, 100),
        TimeRangeMs::new(u64::MAX, 0),
        TimeRangeMs::new(u64::MAX, u64::MAX),
    ];
    for r in &bad_ranges {
        assert!(r.is_empty());
        assert_eq!(r.duration_ms(), 0);
        // midpoint_ms must not overflow or panic
        let _ = r.midpoint_ms();
    }
    assert!(TimeRangeMs::merge_ranges(&bad_ranges).is_empty());

    // Unsorted + touching (end == next.start) + overlapping + contained + inverted mixed
    let mixed = [
        TimeRangeMs::new(3000, 2000), // inverted: ignored
        TimeRangeMs::new(5000, 6000),
        TimeRangeMs::new(1000, 2000),
        TimeRangeMs::new(0, 1000),    // touches (1000, 2000)
        TimeRangeMs::new(2000, 2500), // touches (1000, 2000)
        TimeRangeMs::new(2200, 4000), // overlaps (2000, 2500)
        TimeRangeMs::new(2300, 2400), // strictly contained
        TimeRangeMs::new(1500, 1500), // empty: ignored
        TimeRangeMs::new(5000, 6000), // exact duplicate
    ];
    let merged = TimeRangeMs::merge_ranges(&mixed);
    assert_eq!(
        merged,
        vec![TimeRangeMs::new(0, 4000), TimeRangeMs::new(5000, 6000)]
    );

    // Full u64 range midpoint overflow safety
    let full = TimeRangeMs::new(0, u64::MAX);
    assert_eq!(full.midpoint_ms(), u64::MAX / 2);
    assert_eq!(full.duration_ms(), u64::MAX);

    let near_max = TimeRangeMs::new(u64::MAX - 3, u64::MAX);
    assert_eq!(near_max.midpoint_ms(), u64::MAX - 2);
}

#[test]
fn glossary_hash_whitespace_optional_and_permutation_edge_cases() {
    assert_eq!(glossary_hash(&[]), glossary_hash(&[]));
    assert_eq!(glossary_hash(&[]).len(), 64);

    let e1 = GlossaryEntry {
        speaker: Some("Tanaka".to_string()),
        source_term: "先輩".to_string(),
        target_pronoun_or_term: "tiền bối".to_string(),
        relationship_note: Some("polite".to_string()),
    };
    let e2 = GlossaryEntry {
        speaker: None,
        source_term: "私".to_string(),
        target_pronoun_or_term: "tôi".to_string(),
        relationship_note: None,
    };
    let e3 = GlossaryEntry {
        speaker: Some("Sato".to_string()),
        source_term: "君".to_string(),
        target_pronoun_or_term: "cậu".to_string(),
        relationship_note: Some("casual".to_string()),
    };

    // Order independence across multiple permutations
    let h_123 = glossary_hash(&[e1.clone(), e2.clone(), e3.clone()]);
    let h_312 = glossary_hash(&[e3.clone(), e1.clone(), e2.clone()]);
    let h_231 = glossary_hash(&[e2.clone(), e3.clone(), e1.clone()]);
    assert_eq!(h_123, h_312);
    assert_eq!(h_123, h_231);

    // Whitespace sensitivity on all string fields
    let mut e1_ws_speaker = e1.clone();
    e1_ws_speaker.speaker = Some("Tanaka ".to_string());
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(from_ref(&e1_ws_speaker))
    );

    let mut e1_ws_source = e1.clone();
    e1_ws_source.source_term = " 先輩".to_string();
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(from_ref(&e1_ws_source))
    );

    let mut e1_ws_target = e1.clone();
    e1_ws_target.target_pronoun_or_term = "tiền bối ".to_string();
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(from_ref(&e1_ws_target))
    );

    let mut e1_ws_note = e1.clone();
    e1_ws_note.relationship_note = Some("polite ".to_string());
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(from_ref(&e1_ws_note))
    );

    // Optional Some("") vs None distinction
    let mut e2_empty_speaker = e2.clone();
    e2_empty_speaker.speaker = Some(String::new());
    assert_ne!(
        glossary_hash(from_ref(&e2)),
        glossary_hash(from_ref(&e2_empty_speaker))
    );

    let mut e2_empty_note = e2.clone();
    e2_empty_note.relationship_note = Some(String::new());
    assert_ne!(
        glossary_hash(from_ref(&e2)),
        glossary_hash(from_ref(&e2_empty_note))
    );

    // Changing speaker only
    let mut e1_diff_speaker = e1.clone();
    e1_diff_speaker.speaker = Some("Suzuki".to_string());
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(from_ref(&e1_diff_speaker))
    );

    // Duplicate entry count sensitivity
    assert_ne!(
        glossary_hash(from_ref(&e1)),
        glossary_hash(&[e1.clone(), e1])
    );
}

#[test]
fn subtitle_cue_compute_id_boundary_sensitivity() {
    let base = SubtitleCue::compute_id("vid-001", 0, 2500, TranslationTier::LocalGguf);
    assert_eq!(
        base,
        SubtitleCue::compute_id("vid-001", 0, 2500, TranslationTier::LocalGguf)
    );
    assert_eq!(base.len(), 64);

    // Sensitive to media_id, start_ms, end_ms, tier
    assert_ne!(
        base,
        SubtitleCue::compute_id("vid-002", 0, 2500, TranslationTier::LocalGguf)
    );
    assert_ne!(
        base,
        SubtitleCue::compute_id("vid-001", 1, 2500, TranslationTier::LocalGguf)
    );
    assert_ne!(
        base,
        SubtitleCue::compute_id("vid-001", 0, 2501, TranslationTier::LocalGguf)
    );
    assert_ne!(
        base,
        SubtitleCue::compute_id("vid-001", 0, 2500, TranslationTier::UserLlmApi)
    );
    assert_ne!(
        base,
        SubtitleCue::compute_id("vid-001", 0, 2500, TranslationTier::TraditionalMt)
    );

    // Empty media_id and u64::MAX timestamps
    let edge = SubtitleCue::compute_id("", u64::MAX - 1, u64::MAX, TranslationTier::UserLlmApi);
    assert_eq!(edge.len(), 64);
    assert_ne!(base, edge);
}

#[test]
fn realistic_frontend_json_deserialization_omitted_and_edge_fields() {
    // 1. TierConfig variants with all optional fields omitted
    let gguf: TierConfig = serde_json::from_str(r#"{"tier":"local_gguf"}"#).unwrap();
    assert_eq!(
        gguf,
        TierConfig::LocalGguf {
            model_id: None,
            model_path: None,
            context_size: None,
            system_prompt_override: None,
        }
    );

    let llm: TierConfig = serde_json::from_str(
        r#"{"tier":"user_llm_api","provider":"anthropic","model":"claude-3-5-sonnet","api_key":"sk-ant-1"}"#,
    )
    .unwrap();
    assert_eq!(
        llm,
        TierConfig::UserLlmApi {
            provider: UserLlmProvider::Anthropic,
            model: "claude-3-5-sonnet".to_string(),
            api_key: "sk-ant-1".to_string(),
            base_url: None,
        }
    );

    let mt: TierConfig =
        serde_json::from_str(r#"{"tier":"traditional_mt","provider":"google"}"#).unwrap();
    assert_eq!(
        mt,
        TierConfig::TraditionalMt {
            provider: TraditionalMtProvider::Google,
            api_key: None,
            base_url: None,
        }
    );

    // Invalid TierConfig fails cleanly
    assert!(serde_json::from_str::<TierConfig>(r#"{"tier":"unknown_tier"}"#).is_err());

    // 2. SyncRequest with omitted optional fields and extra unknown UI field
    let sync_req: SyncRequest = serde_json::from_str(
        r#"{"media_id":"m-123","position_ms":42500,"language":"auto","tier":"traditional_mt","ui_tab_id":9}"#,
    )
    .unwrap();
    assert_eq!(sync_req.glossary_id, None);
    assert_eq!(sync_req.tier_config, None);
    assert_eq!(sync_req.tier, TranslationTier::TraditionalMt);

    // 3. WsClientMessage::Sync flattened with omitted optional fields & nested TierConfig
    let ws_minimal: WsClientMessage = serde_json::from_str(
        r#"{"type":"sync","media_id":"m-123","position_ms":0,"language":"ja","tier":"local_gguf"}"#,
    )
    .unwrap();
    match ws_minimal {
        WsClientMessage::Sync(req) => {
            assert_eq!(req.media_id, "m-123");
            assert_eq!(req.position_ms, 0);
            assert_eq!(req.glossary_id, None);
            assert_eq!(req.tier_config, None);
        }
        WsClientMessage::Ping => panic!("expected Sync"),
    }

    let ws_nested: WsClientMessage = serde_json::from_str(
        r#"{"type":"sync","media_id":"m-123","position_ms":100,"language":"ja","tier":"user_llm_api","tier_config":{"tier":"user_llm_api","provider":"gemini","model":"gemini-2.5-flash","api_key":"gkey"}}"#,
    )
    .unwrap();
    match ws_nested {
        WsClientMessage::Sync(req) => {
            assert!(matches!(
                req.tier_config,
                Some(TierConfig::UserLlmApi {
                    provider: UserLlmProvider::Gemini,
                    ..
                })
            ));
        }
        WsClientMessage::Ping => panic!("expected Sync"),
    }

    let ws_ping: WsClientMessage = serde_json::from_str(r#"{"type":"ping"}"#).unwrap();
    assert_eq!(ws_ping, WsClientMessage::Ping);

    // 4. SyncResponse with duration_ms: null and SubtitleCue with omitted warning_code
    let sync_resp_json = r#"{
        "media_id": "hls-live",
        "position_ms": 15000,
        "duration_ms": null,
        "cues": [{
            "id": "cue-1",
            "media_id": "hls-live",
            "start_ms": 15000,
            "end_ms": 17500,
            "source_lang": "ja",
            "source_text": "こんにちは",
            "translated_text": "Xin chào",
            "tier": "traditional_mt",
            "is_partial": false
        }],
        "coverage": [{"start_ms": 15000, "end_ms": 35000}],
        "tier_warning": {
            "tier": "traditional_mt",
            "code": "TRADITIONAL_MT_LITERAL_SOULLESS",
            "severity": "warning",
            "title_vi": "t",
            "message_vi": "m",
            "title_en": "t",
            "message_en": "m",
            "blocks_selection": false
        },
        "scheduled_jobs": 1,
        "cache_hit": false
    }"#;
    let sync_resp: SyncResponse = serde_json::from_str(sync_resp_json).unwrap();
    assert_eq!(sync_resp.duration_ms, None);
    assert_eq!(sync_resp.cues.len(), 1);
    assert_eq!(sync_resp.cues[0].warning_code, None);

    // 5. SchedulerEvent deserialization from realistic SSE/WS JSON frames
    let ev_cue: SchedulerEvent = serde_json::from_str(
        r#"{"event":"cue_ready","media_id":"m1","cue":{"id":"c1","media_id":"m1","start_ms":0,"end_ms":1000,"source_lang":"ja","source_text":"a","translated_text":"b","tier":"local_gguf","is_partial":true}}"#,
    )
    .unwrap();
    assert!(matches!(ev_cue, SchedulerEvent::CueReady { .. }));

    let ev_err: SchedulerEvent = serde_json::from_str(
        r#"{"event":"job_error","media_id":"m1","code":"TIMEOUT","message":"timed out","retryable":true}"#,
    )
    .unwrap();
    assert!(matches!(
        ev_err,
        SchedulerEvent::JobError {
            retryable: true,
            ..
        }
    ));

    // 6. ApiErrorEnvelope & AsrSegment with omitted or null optional metrics
    let env: ApiErrorEnvelope = serde_json::from_str(
        r#"{"error":{"code":"RATE_LIMIT","message":"429 Too Many Requests","retryable":true}}"#,
    )
    .unwrap();
    assert_eq!(env.error.code, "RATE_LIMIT");
    assert!(env.error.retryable);

    let seg: AsrSegment =
        serde_json::from_str(r#"{"start_ms":0,"end_ms":1200,"language":"ja","text":"はい"}"#)
            .unwrap();
    assert_eq!(seg.avg_logprob, None);
    assert_eq!(seg.no_speech_prob, None);
    assert_eq!(seg.compression_ratio, None);
}

#[test]
fn canonical_warnings_exhaustive_fields_and_semantics() {
    let warnings = all_tier_warnings();
    assert_eq!(warnings.len(), 3);

    for tier in [
        TranslationTier::LocalGguf,
        TranslationTier::UserLlmApi,
        TranslationTier::TraditionalMt,
    ] {
        let w = canonical_tier_warning(tier);
        assert_eq!(w.tier, tier);
        assert!(!w.blocks_selection);
        assert!(!w.title_vi.trim().is_empty());
        assert!(!w.message_vi.trim().is_empty());
        assert!(!w.title_en.trim().is_empty());
        assert!(!w.message_en.trim().is_empty());
    }

    let local = canonical_tier_warning(TranslationTier::LocalGguf);
    assert_eq!(local.code, "LOCAL_GGUF_PRIVATE_UNCENSORED");
    assert_eq!(local.severity, WarningSeverity::Info);

    let api = canonical_tier_warning(TranslationTier::UserLlmApi);
    assert_eq!(api.code, "USER_LLM_API_CENSORSHIP_RATE_PRIVACY");
    assert_eq!(api.severity, WarningSeverity::Warning);

    let mt = canonical_tier_warning(TranslationTier::TraditionalMt);
    assert_eq!(mt.code, "TRADITIONAL_MT_LITERAL_SOULLESS");
    assert_eq!(mt.severity, WarningSeverity::Warning);
}
