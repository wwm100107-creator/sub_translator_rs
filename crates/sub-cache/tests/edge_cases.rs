use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sub_cache::{subtract_ranges, SubtitleCache};
use sub_types::{
    glossary_hash, AsrSegment, GlossaryDocument, GlossaryEntry, MediaInfo, MediaSourceType,
    SubError, SubtitleCue, TimeRangeMs, TranslationTier,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sub_cache_edge_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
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

#[allow(clippy::too_many_arguments)]
fn make_cue(
    media_id: &str,
    start_ms: u64,
    end_ms: u64,
    source_lang: &str,
    tier: TranslationTier,
    source_text: &str,
    translated_text: &str,
    is_partial: bool,
) -> SubtitleCue {
    SubtitleCue {
        id: SubtitleCue::compute_id(media_id, start_ms, end_ms, tier),
        media_id: media_id.to_string(),
        start_ms,
        end_ms,
        source_lang: source_lang.to_string(),
        source_text: source_text.to_string(),
        translated_text: translated_text.to_string(),
        tier,
        warning_code: Some(tier.canonical_warning().code),
        is_partial,
    }
}

#[test]
fn disk_persistence_across_drop_and_reopen() {
    let temp = TempTestDir::new("persist");
    let db_path = temp.path().join("cache.sqlite");
    let media_id = "m_disk_persist";
    let lang = "ja";
    let tier = TranslationTier::LocalGguf;
    let model = "qwen3-4b";

    let media = MediaInfo {
        media_id: media_id.to_string(),
        source_type: MediaSourceType::LocalPath,
        source_uri: "C:\\media\\movie.mkv".to_string(),
        title: Some("Persistence Probe".to_string()),
        duration_ms: Some(120_000),
        stream_url: format!("/api/v1/media/{media_id}/stream"),
        is_hls: false,
    };

    let asr_segs = vec![
        AsrSegment {
            start_ms: 1_000,
            end_ms: 4_000,
            language: "ja".to_string(),
            text: "先輩、おはようございます。".to_string(),
            avg_logprob: Some(-0.15),
            no_speech_prob: Some(0.02),
            compression_ratio: Some(1.05),
        },
        AsrSegment {
            start_ms: 21_000,
            end_ms: 24_500,
            language: "ja".to_string(),
            text: "今日も頑張りましょう。".to_string(),
            avg_logprob: Some(-0.18),
            no_speech_prob: Some(0.03),
            compression_ratio: Some(1.10),
        },
    ];

    let glossary = GlossaryDocument {
        id: "g_persist".to_string(),
        entries: vec![GlossaryEntry {
            speaker: Some("Koharu".to_string()),
            source_term: "先輩".to_string(),
            target_pronoun_or_term: "tiền bối / anh".to_string(),
            relationship_note: Some("polite junior".to_string()),
        }],
    };
    let ghash = glossary_hash(&glossary.entries);

    let cues = vec![
        make_cue(
            media_id,
            1_000,
            4_000,
            "ja",
            tier,
            "先輩、おはようございます。",
            "Chào buổi sáng, tiền bối.",
            false,
        ),
        make_cue(
            media_id,
            21_000,
            24_500,
            "ja",
            tier,
            "今日も頑張りましょう。",
            "Hôm nay cùng cố gắng nhé.",
            false,
        ),
    ];

    {
        let cache = SubtitleCache::open(&db_path).expect("open disk cache");
        cache.upsert_media(&media).expect("upsert media");
        cache
            .upsert_asr_segments(media_id, lang, "kotoba-v2", &asr_segs)
            .expect("upsert asr");
        let stored_hash = cache.put_glossary(&glossary).expect("put glossary");
        assert_eq!(stored_hash, ghash);

        cache
            .upsert_cues_and_coverage(
                media_id,
                lang,
                tier,
                model,
                &ghash,
                &cues[..1],
                Some(TimeRangeMs::new(0, 20_000)),
            )
            .expect("upsert window 1");
        cache
            .upsert_cues_and_coverage(
                media_id,
                lang,
                tier,
                model,
                &ghash,
                &cues[1..],
                Some(TimeRangeMs::new(20_000, 50_000)),
            )
            .expect("upsert window 2");
    }

    // Reopen after full drop
    let reopened = SubtitleCache::open(&db_path).expect("reopen disk cache");
    assert_eq!(
        reopened.get_media(media_id).expect("get media"),
        Some(media)
    );
    assert_eq!(
        reopened
            .query_asr_segments(media_id, lang, "kotoba-v2", 0, 50_000)
            .expect("query asr"),
        asr_segs
    );
    assert_eq!(
        reopened
            .query_cues(media_id, lang, tier, Some(model), Some(&ghash), 0, 50_000)
            .expect("query cues"),
        cues
    );
    assert_eq!(
        reopened.get_glossary("g_persist").expect("get glossary"),
        Some(glossary)
    );
    assert!(reopened
        .uncached_subranges(media_id, 0, 50_000, lang, tier, model, &ghash)
        .expect("uncached hit")
        .is_empty());
    assert_eq!(
        reopened
            .uncached_subranges(media_id, 0, 60_000, lang, tier, model, &ghash)
            .expect("uncached tail"),
        vec![TimeRangeMs::new(50_000, 60_000)]
    );
}

#[test]
fn uncached_subranges_multi_hole_and_degenerate_windows() {
    let cache = SubtitleCache::open_in_memory().expect("open in memory");
    let media_id = "m_holes";
    let lang = "ja";
    let tier = TranslationTier::LocalGguf;
    let model = "qwen3-4b";
    let ghash = "g0";

    cache
        .upsert_cues_and_coverage(
            media_id,
            lang,
            tier,
            model,
            ghash,
            &[],
            Some(TimeRangeMs::new(0, 10_000)),
        )
        .expect("cov 1");
    cache
        .upsert_cues_and_coverage(
            media_id,
            lang,
            tier,
            model,
            ghash,
            &[],
            Some(TimeRangeMs::new(25_000, 35_000)),
        )
        .expect("cov 2");

    // Multi-hole coverage [0, 10000) + [25000, 35000) across [0, 50000)
    assert_eq!(
        cache
            .uncached_subranges(media_id, 0, 50_000, lang, tier, model, ghash)
            .expect("multi-hole"),
        vec![
            TimeRangeMs::new(10_000, 25_000),
            TimeRangeMs::new(35_000, 50_000),
        ]
    );

    // Inverted window [20000, 10000) -> empty
    assert!(cache
        .uncached_subranges(media_id, 20_000, 10_000, lang, tier, model, ghash)
        .expect("inverted")
        .is_empty());

    // Empty window [5000, 5000) -> empty
    assert!(cache
        .uncached_subranges(media_id, 5_000, 5_000, lang, tier, model, ghash)
        .expect("empty")
        .is_empty());

    // Zero-to-zero window [0, 0) -> empty
    assert!(cache
        .uncached_subranges(media_id, 0, 0, lang, tier, model, ghash)
        .expect("zero-zero")
        .is_empty());

    // Pure subtract_ranges with unsorted/overlapping/empty ranges
    let missing = subtract_ranges(
        TimeRangeMs::new(0, 50_000),
        &[
            TimeRangeMs::new(30_000, 35_000),
            TimeRangeMs::new(5_000, 5_000),
            TimeRangeMs::new(25_000, 32_000),
            TimeRangeMs::new(20_000, 10_000),
            TimeRangeMs::new(0, 10_000),
        ],
    );
    assert_eq!(
        missing,
        vec![
            TimeRangeMs::new(10_000, 25_000),
            TimeRangeMs::new(35_000, 50_000),
        ]
    );
}

#[test]
fn overlap_partial_supersession_query_semantics_and_shifted_final_cues() {
    let cache = SubtitleCache::open_in_memory().expect("open in memory");
    let media_id = "m_overlap";
    let lang = "ja";
    let tier = TranslationTier::LocalGguf;
    let model = "qwen3-4b";
    let ghash = "g_overlap";

    // Disjoint earlier partial cue [15000, 18500) must NOT be deleted when [18500, 22000) final arrives
    let disjoint_partial = make_cue(
        media_id,
        15_000,
        18_500,
        "ja",
        tier,
        "さっき…",
        "Vừa nãy...",
        true,
    );
    // Overlapping partial cue [19000, 21500) written with [20000, 50000)
    let overlapping_partial = make_cue(
        media_id,
        19_000,
        21_500,
        "ja",
        tier,
        "ちょっと待って",
        "Đợi chút đã",
        true,
    );
    cache
        .upsert_cues_and_coverage(
            media_id,
            lang,
            tier,
            model,
            ghash,
            &[disjoint_partial.clone(), overlapping_partial],
            Some(TimeRangeMs::new(20_000, 50_000)),
        )
        .expect("insert partials");

    // Chunk 2 writes final coalesced cue [18500, 22000) (is_partial: false)
    let coalesced_final = make_cue(
        media_id,
        18_500,
        22_000,
        "ja",
        tier,
        "ちょっと待ってください。",
        "Xin hãy đợi một chút.",
        false,
    );
    cache
        .upsert_cues_and_coverage(
            media_id,
            lang,
            tier,
            model,
            ghash,
            std::slice::from_ref(&coalesced_final),
            Some(TimeRangeMs::new(0, 20_000)),
        )
        .expect("supersede overlapping partial");

    // Query [18000, 23000) -> no stale overlapping partial cue remains; disjoint [15000, 18500) also overlaps [18000, 23000)
    let q_18_23 = cache
        .query_cues(
            media_id,
            lang,
            tier,
            Some(model),
            Some(ghash),
            18_000,
            23_000,
        )
        .expect("query [18000, 23000)");
    assert_eq!(q_18_23, vec![disjoint_partial, coalesced_final.clone()]);

    // Query [18500, 23000) -> strict half-open overlap excludes [15000, 18500) because end_ms == from_ms
    let q_185_23 = cache
        .query_cues(
            media_id,
            lang,
            tier,
            Some(model),
            Some(ghash),
            18_500,
            23_000,
        )
        .expect("query [18500, 23000)");
    assert_eq!(q_185_23, vec![coalesced_final.clone()]);

    // Query [20000, 23000) -> overlapping cue [18500, 22000) IS returned (overlap filter, not containment)
    let q_20_23 = cache
        .query_cues(
            media_id,
            lang,
            tier,
            Some(model),
            Some(ghash),
            20_000,
            23_000,
        )
        .expect("query [20000, 23000)");
    assert_eq!(q_20_23, vec![coalesced_final.clone()]);

    // Query [22000, 25000) -> excluded because end_ms == from_ms
    assert!(cache
        .query_cues(
            media_id,
            lang,
            tier,
            Some(model),
            Some(ghash),
            22_000,
            25_000
        )
        .expect("query [22000, 25000)")
        .is_empty());

    // Two final cues with slightly shifted bounds [19000, 21000) vs [19050, 21050) on a fresh media:
    // Both have is_partial = false and distinct PKs (start_ms, end_ms), so both are retained.
    let m2 = "m_shifted_finals";
    let f1 = make_cue(m2, 19_000, 21_000, "ja", tier, "A", "A", false);
    let f2 = make_cue(m2, 19_050, 21_050, "ja", tier, "B", "B", false);
    cache
        .upsert_cues_and_coverage(
            m2,
            lang,
            tier,
            model,
            ghash,
            &[f1.clone(), f2.clone()],
            None,
        )
        .expect("insert two shifted final cues");
    let shifted = cache
        .query_cues(m2, lang, tier, Some(model), Some(ghash), 18_000, 23_000)
        .expect("query shifted finals");
    assert_eq!(shifted, vec![f1, f2]);
}

#[test]
fn language_isolation_same_media_and_tier() {
    let cache = SubtitleCache::open_in_memory().expect("open in memory");
    let media_id = "m_lang_iso";
    let tier = TranslationTier::LocalGguf;
    let model = "qwen3-4b";
    let ghash = "g_iso";

    let ja_cue = make_cue(
        media_id,
        1_000,
        4_000,
        "ja",
        tier,
        "こんにちは",
        "Xin chào",
        false,
    );
    cache
        .upsert_cues_and_coverage(
            media_id,
            "ja",
            tier,
            model,
            ghash,
            std::slice::from_ref(&ja_cue),
            Some(TimeRangeMs::new(0, 20_000)),
        )
        .expect("insert ja");

    // Same media_id, same tier, same [0, 20000) for "en" -> full miss and empty query
    assert_eq!(
        cache
            .uncached_subranges(media_id, 0, 20_000, "en", tier, model, ghash)
            .expect("en miss"),
        vec![TimeRangeMs::new(0, 20_000)]
    );
    assert!(cache
        .query_cues(media_id, "en", tier, Some(model), Some(ghash), 0, 20_000)
        .expect("en empty")
        .is_empty());

    // Now write an "en" cue on [2000, 5000) and verify each language sees only its own cues
    let en_cue = make_cue(
        media_id,
        2_000,
        5_000,
        "en",
        tier,
        "Good morning",
        "Chào buổi sáng",
        false,
    );
    cache
        .upsert_cues_and_coverage(
            media_id,
            "en",
            tier,
            model,
            ghash,
            std::slice::from_ref(&en_cue),
            Some(TimeRangeMs::new(0, 20_000)),
        )
        .expect("insert en");

    assert_eq!(
        cache
            .query_cues(media_id, "en", tier, Some(model), Some(ghash), 0, 20_000)
            .expect("en only"),
        vec![en_cue]
    );
    assert_eq!(
        cache
            .query_cues(media_id, "ja", tier, Some(model), Some(ghash), 0, 20_000)
            .expect("ja only"),
        vec![ja_cue]
    );
}

#[test]
fn clear_cache_scoped_and_global_preserves_media_items() {
    let cache = SubtitleCache::open_in_memory().expect("open in memory");
    let tier = TranslationTier::TraditionalMt;
    let model = "google";
    let ghash = "none";

    let m1 = MediaInfo {
        media_id: "m_clear_1".to_string(),
        source_type: MediaSourceType::HttpUrl,
        source_uri: "https://example.com/1.mp4".to_string(),
        title: Some("Video 1".to_string()),
        duration_ms: Some(60_000),
        stream_url: "https://example.com/1.mp4".to_string(),
        is_hls: false,
    };
    let m2 = MediaInfo {
        media_id: "m_clear_2".to_string(),
        source_type: MediaSourceType::HlsUrl,
        source_uri: "https://example.com/2.m3u8".to_string(),
        title: Some("Video 2".to_string()),
        duration_ms: None,
        stream_url: "https://example.com/2.m3u8".to_string(),
        is_hls: true,
    };
    cache.upsert_media(&m1).expect("upsert m1");
    cache.upsert_media(&m2).expect("upsert m2");

    let asr = vec![AsrSegment {
        start_ms: 0,
        end_ms: 2_000,
        language: "ja".to_string(),
        text: "テスト".to_string(),
        avg_logprob: None,
        no_speech_prob: None,
        compression_ratio: None,
    }];
    cache
        .upsert_asr_segments(&m1.media_id, "ja", "kotoba", &asr)
        .expect("asr m1");
    cache
        .upsert_asr_segments(&m2.media_id, "ja", "kotoba", &asr)
        .expect("asr m2");

    let c1 = make_cue(&m1.media_id, 0, 2_000, "ja", tier, "テスト", "Thử", false);
    let c2 = make_cue(&m2.media_id, 0, 2_000, "ja", tier, "テスト", "Thử 2", false);
    cache
        .upsert_cues_and_coverage(
            &m1.media_id,
            "ja",
            tier,
            model,
            ghash,
            &[c1],
            Some(TimeRangeMs::new(0, 20_000)),
        )
        .expect("cues m1");
    cache
        .upsert_cues_and_coverage(
            &m2.media_id,
            "ja",
            tier,
            model,
            ghash,
            &[c2],
            Some(TimeRangeMs::new(0, 20_000)),
        )
        .expect("cues m2");

    // Scoped clear on m1
    cache.clear_cache(Some(&m1.media_id)).expect("clear m1");
    assert_eq!(
        cache.get_media(&m1.media_id).expect("m1 kept"),
        Some(m1.clone())
    );
    assert_eq!(
        cache.get_media(&m2.media_id).expect("m2 kept"),
        Some(m2.clone())
    );
    assert!(cache
        .query_asr_segments(&m1.media_id, "ja", "kotoba", 0, 20_000)
        .expect("m1 asr gone")
        .is_empty());
    assert!(cache
        .query_cues(
            &m1.media_id,
            "ja",
            tier,
            Some(model),
            Some(ghash),
            0,
            20_000
        )
        .expect("m1 cues gone")
        .is_empty());
    assert_eq!(
        cache
            .uncached_subranges(&m1.media_id, 0, 20_000, "ja", tier, model, ghash)
            .expect("m1 cov gone"),
        vec![TimeRangeMs::new(0, 20_000)]
    );
    assert_eq!(
        cache
            .query_cues(
                &m2.media_id,
                "ja",
                tier,
                Some(model),
                Some(ghash),
                0,
                20_000
            )
            .expect("m2 cues kept")
            .len(),
        1
    );

    // Global clear_cache(None)
    cache.clear_cache(None).expect("clear all");
    assert_eq!(
        cache.get_media(&m1.media_id).expect("m1 still kept"),
        Some(m1)
    );
    assert_eq!(
        cache.get_media(&m2.media_id).expect("m2 still kept"),
        Some(m2.clone())
    );
    assert!(cache
        .query_asr_segments(&m2.media_id, "ja", "kotoba", 0, 20_000)
        .expect("m2 asr gone")
        .is_empty());
    assert!(cache
        .query_cues(
            &m2.media_id,
            "ja",
            tier,
            Some(model),
            Some(ghash),
            0,
            20_000
        )
        .expect("m2 cues gone")
        .is_empty());
    assert_eq!(
        cache
            .uncached_subranges(&m2.media_id, 0, 20_000, "ja", tier, model, ghash)
            .expect("m2 cov gone"),
        vec![TimeRangeMs::new(0, 20_000)]
    );
}

#[tokio::test]
async fn concurrent_async_wal_access_and_error_contracts() {
    let temp = TempTestDir::new("concurrent");
    let db_path = temp.path().join("wal_concurrent.sqlite");
    let cache = SubtitleCache::open(&db_path).expect("open wal cache");

    let mut handles = Vec::new();
    for i in 0..8_u64 {
        let c = cache.clone();
        handles.push(tokio::spawn(async move {
            let start = i * 5_000;
            let end = start + 5_000;
            let mut cue = make_cue(
                "m_conc",
                start + 500,
                end - 500,
                "",
                TranslationTier::LocalGguf,
                "台詞",
                "Lời thoại",
                false,
            );
            // Leave id empty to verify auto-computation inside upsert
            cue.id.clear();
            c.upsert_cues_and_coverage_async(
                "m_conc".to_string(),
                "ja".to_string(),
                TranslationTier::LocalGguf,
                "qwen3-4b".to_string(),
                "g0".to_string(),
                vec![cue],
                Some(TimeRangeMs::new(start, end)),
            )
            .await
        }));
    }

    for h in handles {
        h.await.expect("join").expect("concurrent upsert");
    }

    let cov = cache
        .get_coverage_async(
            "m_conc".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            "qwen3-4b".to_string(),
            "g0".to_string(),
        )
        .await
        .expect("get coverage");
    assert_eq!(cov, vec![TimeRangeMs::new(0, 40_000)]);

    let cues = cache
        .query_cues_async(
            "m_conc".to_string(),
            "ja".to_string(),
            TranslationTier::LocalGguf,
            None,
            None,
            0,
            40_000,
        )
        .await
        .expect("query cues");
    assert_eq!(cues.len(), 8);
    assert_eq!(cues[0].source_lang, "ja");
    assert_eq!(
        cues[0].id,
        SubtitleCue::compute_id("m_conc", 500, 4_500, TranslationTier::LocalGguf)
    );

    // Overflow u64 > i64::MAX must return InvalidInput, not panic or wrap
    let overflow_err = cache.query_cues(
        "m_conc",
        "ja",
        TranslationTier::LocalGguf,
        None,
        None,
        0,
        u64::MAX,
    );
    assert!(matches!(overflow_err, Err(SubError::InvalidInput { .. })));

    // Empty glossary_id rejected
    let empty_glossary = cache.put_glossary(&GlossaryDocument {
        id: "   ".to_string(),
        entries: vec![],
    });
    assert!(matches!(empty_glossary, Err(SubError::InvalidInput { .. })));

    // Empty/inverted covered_range does not corrupt existing coverage
    cache
        .upsert_cues_and_coverage(
            "m_conc",
            "ja",
            TranslationTier::LocalGguf,
            "qwen3-4b",
            "g0",
            &[],
            Some(TimeRangeMs::new(50_000, 45_000)),
        )
        .expect("inverted covered_range ignored");
    cache
        .upsert_cues_and_coverage(
            "m_conc",
            "ja",
            TranslationTier::LocalGguf,
            "qwen3-4b",
            "g0",
            &[],
            Some(TimeRangeMs::new(50_000, 50_000)),
        )
        .expect("empty covered_range ignored");
    assert_eq!(
        cache
            .get_coverage("m_conc", "ja", TranslationTier::LocalGguf, "qwen3-4b", "g0")
            .expect("coverage unchanged"),
        vec![TimeRangeMs::new(0, 40_000)]
    );

    // Wildcard get_coverage_matching merges across models
    cache
        .upsert_cues_and_coverage(
            "m_conc",
            "ja",
            TranslationTier::LocalGguf,
            "qwen3-8b",
            "g1",
            &[],
            Some(TimeRangeMs::new(35_000, 60_000)),
        )
        .expect("second model cov");
    assert_eq!(
        cache
            .get_coverage_matching("m_conc", "ja", TranslationTier::LocalGguf, None, None)
            .expect("wildcard coverage merge"),
        vec![TimeRangeMs::new(0, 60_000)]
    );
}
