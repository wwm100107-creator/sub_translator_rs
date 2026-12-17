pub mod cache;
pub mod schema;

pub use cache::{subtract_ranges, SubtitleCache};
pub use schema::CURRENT_SCHEMA_VERSION;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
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
                "sub_cache_{prefix}_{}_{}",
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

    fn make_cue(
        media_id: &str,
        start_ms: u64,
        end_ms: u64,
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
            source_lang: "ja".to_string(),
            source_text: source_text.to_string(),
            translated_text: translated_text.to_string(),
            tier,
            warning_code: Some(tier.canonical_warning().code),
            is_partial,
        }
    }

    #[test]
    fn schema_migration_idempotency_and_wal_mode() {
        let temp = TempTestDir::new("migration");
        let db_path = temp.path().join("nested").join("cache.sqlite");

        {
            let cache = SubtitleCache::open(&db_path).expect("initial open");
            cache
                .with_conn(|conn| {
                    let journal_mode: String = conn
                        .pragma_query_value(None, "journal_mode", |r| r.get(0))
                        .map_err(schema::map_sqlite_err)?;
                    assert_eq!(journal_mode.to_lowercase(), "wal");

                    let fk_enabled: i64 = conn
                        .pragma_query_value(None, "foreign_keys", |r| r.get(0))
                        .map_err(schema::map_sqlite_err)?;
                    assert_eq!(fk_enabled, 1);

                    let version: i64 = conn
                        .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| {
                            r.get(0)
                        })
                        .map_err(schema::map_sqlite_err)?;
                    assert_eq!(version, CURRENT_SCHEMA_VERSION);
                    Ok(())
                })
                .expect("check pragmas & schema version");

            let media = MediaInfo {
                media_id: "m_persist".to_string(),
                source_type: MediaSourceType::LocalPath,
                source_uri: "C:\\videos\\ep01.mp4".to_string(),
                title: Some("Episode 1".to_string()),
                duration_ms: Some(250_000),
                stream_url: "/api/v1/media/m_persist/stream".to_string(),
                is_hls: false,
            };
            cache.upsert_media(&media).expect("upsert media");
        }

        // Re-open the exact same SQLite file to verify idempotent migration & persistence
        let reopened = SubtitleCache::open(&db_path).expect("reopen same sqlite file");
        let loaded = reopened
            .get_media("m_persist")
            .expect("get_media")
            .expect("media should persist across reopen");
        assert_eq!(loaded.title.as_deref(), Some("Episode 1"));
        assert_eq!(loaded.duration_ms, Some(250_000));
        reopened
            .with_conn(|conn| {
                let count: i64 = conn
                    .query_row("SELECT COUNT(*) FROM schema_migrations", [], |r| r.get(0))
                    .map_err(schema::map_sqlite_err)?;
                assert_eq!(count, 1);
                Ok(())
            })
            .expect("migration table remains single-row");
    }

    #[test]
    fn uncached_subranges_interval_algebra() {
        let cache = SubtitleCache::open_in_memory().expect("open in memory");
        let media = "m_cov";
        let lang = "ja";
        let tier = TranslationTier::LocalGguf;
        let model = "qwen3-4b";
        let ghash = "g0";

        // 1. Zero-width & inverted ranges -> always empty
        assert!(cache
            .uncached_subranges(media, 1000, 1000, lang, tier, model, ghash)
            .expect("zero-width")
            .is_empty());
        assert!(cache
            .uncached_subranges(media, 5000, 1000, lang, tier, model, ghash)
            .expect("inverted")
            .is_empty());

        // 2. Empty coverage -> full window missing
        assert_eq!(
            cache
                .uncached_subranges(media, 1000, 5000, lang, tier, model, ghash)
                .expect("empty cov"),
            vec![TimeRangeMs::new(1000, 5000)]
        );

        // 3. Insert left [0, 2000) and right [4000, 7000) -> middle hole [2000, 4000)
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                &[],
                Some(TimeRangeMs::new(0, 2000)),
            )
            .expect("left cov");
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                &[],
                Some(TimeRangeMs::new(4000, 7000)),
            )
            .expect("right cov");

        assert_eq!(
            cache
                .uncached_subranges(media, 1000, 5000, lang, tier, model, ghash)
                .expect("middle hole"),
            vec![TimeRangeMs::new(2000, 4000)]
        );
        // Partial left overlap [1500, 3000) -> [2000, 3000)
        assert_eq!(
            cache
                .uncached_subranges(media, 1500, 3000, lang, tier, model, ghash)
                .expect("partial left"),
            vec![TimeRangeMs::new(2000, 3000)]
        );
        // Partial right overlap [3000, 5000) -> [3000, 4000)
        assert_eq!(
            cache
                .uncached_subranges(media, 3000, 5000, lang, tier, model, ghash)
                .expect("partial right"),
            vec![TimeRangeMs::new(3000, 4000)]
        );
        // Window spanning beyond both ends [2000, 9000) -> [2000, 4000) and [7000, 9000)
        assert_eq!(
            cache
                .uncached_subranges(media, 2000, 9000, lang, tier, model, ghash)
                .expect("multiple holes"),
            vec![TimeRangeMs::new(2000, 4000), TimeRangeMs::new(7000, 9000)]
        );

        // 4. Fill middle hole [2000, 4000) -> contiguous merge into single [0, 7000)
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                &[],
                Some(TimeRangeMs::new(2000, 4000)),
            )
            .expect("bridge cov");

        assert_eq!(
            cache
                .get_coverage(media, lang, tier, model, ghash)
                .expect("merged coverage"),
            vec![TimeRangeMs::new(0, 7000)]
        );
        assert!(cache
            .uncached_subranges(media, 1000, 5000, lang, tier, model, ghash)
            .expect("full coverage")
            .is_empty());
    }

    #[test]
    fn language_tier_model_glossary_isolation() {
        let cache = SubtitleCache::open_in_memory().expect("open in memory");
        let media = "m_iso";
        let cue = make_cue(
            media,
            0,
            4000,
            TranslationTier::LocalGguf,
            "おはようございます",
            "Chào buổi sáng.",
            false,
        );

        cache
            .upsert_cues_and_coverage(
                media,
                "ja",
                TranslationTier::LocalGguf,
                "qwen3-4b",
                "hash_a",
                &[cue],
                Some(TimeRangeMs::new(0, 20_000)),
            )
            .expect("insert baseline cue");

        // Exact key hits
        assert!(cache
            .uncached_subranges(
                media,
                0,
                20_000,
                "ja",
                TranslationTier::LocalGguf,
                "qwen3-4b",
                "hash_a",
            )
            .expect("exact hit")
            .is_empty());
        assert_eq!(
            cache
                .query_cues(
                    media,
                    "ja",
                    TranslationTier::LocalGguf,
                    Some("qwen3-4b"),
                    Some("hash_a"),
                    0,
                    20_000,
                )
                .expect("exact query")
                .len(),
            1
        );

        // Changing language -> cache miss
        assert_eq!(
            cache
                .uncached_subranges(
                    media,
                    0,
                    20_000,
                    "en",
                    TranslationTier::LocalGguf,
                    "qwen3-4b",
                    "hash_a",
                )
                .expect("diff lang"),
            vec![TimeRangeMs::new(0, 20_000)]
        );
        assert!(cache
            .query_cues(
                media,
                "en",
                TranslationTier::LocalGguf,
                Some("qwen3-4b"),
                Some("hash_a"),
                0,
                20_000,
            )
            .expect("diff lang cues")
            .is_empty());

        // Changing tier -> cache miss
        assert_eq!(
            cache
                .uncached_subranges(
                    media,
                    0,
                    20_000,
                    "ja",
                    TranslationTier::TraditionalMt,
                    "qwen3-4b",
                    "hash_a",
                )
                .expect("diff tier"),
            vec![TimeRangeMs::new(0, 20_000)]
        );

        // Changing model_id -> cache miss
        assert_eq!(
            cache
                .uncached_subranges(
                    media,
                    0,
                    20_000,
                    "ja",
                    TranslationTier::LocalGguf,
                    "qwen3-8b",
                    "hash_a",
                )
                .expect("diff model"),
            vec![TimeRangeMs::new(0, 20_000)]
        );

        // Changing glossary_hash -> cache miss
        assert_eq!(
            cache
                .uncached_subranges(
                    media,
                    0,
                    20_000,
                    "ja",
                    TranslationTier::LocalGguf,
                    "qwen3-4b",
                    "hash_b",
                )
                .expect("diff glossary"),
            vec![TimeRangeMs::new(0, 20_000)]
        );
    }

    #[test]
    fn idempotent_cue_upsert_and_atomic_partial_supersession() {
        let cache = SubtitleCache::open_in_memory().expect("open in memory");
        let media = "m_partial";
        let lang = "ja";
        let tier = TranslationTier::LocalGguf;
        let model = "qwen3-4b";
        let ghash = "g_default";

        // Insert two partial cues across an overlap boundary
        let p1 = make_cue(media, 18_000, 19_800, tier, "今日は…", "Hôm nay...", true);
        let p2 = make_cue(
            media,
            19_800,
            21_500,
            tier,
            "いい天気ですね",
            "trời đẹp nhỉ",
            true,
        );
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                &[p1, p2],
                Some(TimeRangeMs::new(0, 20_000)),
            )
            .expect("insert partial cues");

        // Coalesced final sentence spanning [18_000, 21_500) arrives from 5s overlap chunk
        let final_cue = make_cue(
            media,
            18_000,
            21_500,
            tier,
            "今日はいい天気ですね",
            "Hôm nay trời đẹp quá nhỉ.",
            false,
        );
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                std::slice::from_ref(&final_cue),
                Some(TimeRangeMs::new(20_000, 50_000)),
            )
            .expect("supersede partials with final cue");

        // Re-upserting identical final cue is idempotent
        cache
            .upsert_cues_and_coverage(
                media,
                lang,
                tier,
                model,
                ghash,
                std::slice::from_ref(&final_cue),
                Some(TimeRangeMs::new(20_000, 50_000)),
            )
            .expect("idempotent re-upsert");

        // Attempting to overwrite the exact finalized cue with a stale partial cue is ignored
        let stale_partial = make_cue(media, 18_000, 21_500, tier, "stale", "cũ", true);
        cache
            .upsert_cues_and_coverage(media, lang, tier, model, ghash, &[stale_partial], None)
            .expect("stale partial ignored");

        let cues = cache
            .query_cues(media, lang, tier, Some(model), Some(ghash), 0, 50_000)
            .expect("query cues");
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0], final_cue);
        assert!(!cues[0].is_partial);

        assert_eq!(
            cache
                .get_coverage(media, lang, tier, model, ghash)
                .expect("merged coverage"),
            vec![TimeRangeMs::new(0, 50_000)]
        );
    }

    #[test]
    fn media_asr_glossary_crud_and_clear_cache() {
        let cache = SubtitleCache::open_in_memory().expect("open in memory");

        // Media CRUD
        let media = MediaInfo {
            media_id: "m_crud".to_string(),
            source_type: MediaSourceType::HlsUrl,
            source_uri: "https://example.com/live/master.m3u8".to_string(),
            title: Some("Live Stream".to_string()),
            duration_ms: None,
            stream_url: "https://example.com/live/master.m3u8".to_string(),
            is_hls: true,
        };
        cache.upsert_media(&media).expect("upsert media");
        assert_eq!(cache.get_media("m_crud").expect("get media"), Some(media));
        assert_eq!(cache.get_media("missing").expect("get missing"), None);

        // ASR segment CRUD
        let segs = vec![
            AsrSegment {
                start_ms: 1000,
                end_ms: 3500,
                language: "ja".to_string(),
                text: "テストです".to_string(),
                avg_logprob: Some(-0.2),
                no_speech_prob: Some(0.05),
                compression_ratio: Some(1.1),
            },
            AsrSegment {
                start_ms: 5000,
                end_ms: 8000,
                language: "ja".to_string(),
                text: "二番目です".to_string(),
                avg_logprob: None,
                no_speech_prob: None,
                compression_ratio: None,
            },
        ];
        cache
            .upsert_asr_segments("m_crud", "auto", "kotoba-v2", &segs)
            .expect("upsert asr");
        let queried_asr = cache
            .query_asr_segments("m_crud", "auto", "kotoba-v2", 0, 4000)
            .expect("query asr");
        assert_eq!(queried_asr.len(), 1);
        assert_eq!(queried_asr[0].language, "ja");
        assert_eq!(queried_asr[0].text, "テストです");

        // Glossary CRUD
        let doc = GlossaryDocument {
            id: "anime_ep1".to_string(),
            entries: vec![GlossaryEntry {
                speaker: Some("Haru".to_string()),
                source_term: "先輩".to_string(),
                target_pronoun_or_term: "tiền bối / anh".to_string(),
                relationship_note: Some("warm polite".to_string()),
            }],
        };
        let expected_hash = glossary_hash(&doc.entries);
        let stored_hash = cache.put_glossary(&doc).expect("put glossary");
        assert_eq!(stored_hash, expected_hash);
        assert_eq!(
            cache.get_glossary("anime_ep1").expect("get glossary"),
            Some(doc)
        );

        // Cues + coverage for two media items
        let cue1 = make_cue(
            "m_crud",
            1000,
            3500,
            TranslationTier::UserLlmApi,
            "テストです",
            "Đây là bài kiểm tra.",
            false,
        );
        let cue2 = make_cue(
            "m_other",
            1000,
            3500,
            TranslationTier::UserLlmApi,
            "他の動画",
            "Video khác.",
            false,
        );
        cache
            .upsert_cues_and_coverage(
                "m_crud",
                "ja",
                TranslationTier::UserLlmApi,
                "gpt-4o",
                &stored_hash,
                &[cue1],
                Some(TimeRangeMs::new(0, 10_000)),
            )
            .expect("insert m_crud cue");
        cache
            .upsert_cues_and_coverage(
                "m_other",
                "ja",
                TranslationTier::UserLlmApi,
                "gpt-4o",
                &stored_hash,
                &[cue2],
                Some(TimeRangeMs::new(0, 10_000)),
            )
            .expect("insert m_other cue");

        // Clear cache scoped to m_crud -> keeps media_items & glossaries & m_other intact
        cache.clear_cache(Some("m_crud")).expect("clear m_crud");
        assert!(cache
            .query_asr_segments("m_crud", "auto", "kotoba-v2", 0, 10_000)
            .expect("cleared asr")
            .is_empty());
        assert!(cache
            .query_cues(
                "m_crud",
                "ja",
                TranslationTier::UserLlmApi,
                None,
                None,
                0,
                10_000,
            )
            .expect("cleared cues")
            .is_empty());
        assert!(cache
            .get_coverage(
                "m_crud",
                "ja",
                TranslationTier::UserLlmApi,
                "gpt-4o",
                &stored_hash,
            )
            .expect("cleared cov")
            .is_empty());
        assert!(cache.get_media("m_crud").expect("media kept").is_some());
        assert!(cache
            .get_glossary("anime_ep1")
            .expect("glossary kept")
            .is_some());
        assert_eq!(
            cache
                .query_cues(
                    "m_other",
                    "ja",
                    TranslationTier::UserLlmApi,
                    None,
                    None,
                    0,
                    10_000,
                )
                .expect("m_other untouched")
                .len(),
            1
        );

        // Global clear_cache(None) clears remaining cues/coverage/asr, keeps glossary & media_items
        cache.clear_cache(None).expect("clear all cache");
        assert!(cache
            .query_cues(
                "m_other",
                "ja",
                TranslationTier::UserLlmApi,
                None,
                None,
                0,
                10_000,
            )
            .expect("m_other cleared")
            .is_empty());
        assert!(cache
            .get_media("m_crud")
            .expect("media still kept")
            .is_some());

        // Delete glossary & delete media
        assert!(cache.delete_glossary("anime_ep1").expect("delete glossary"));
        assert!(!cache
            .delete_glossary("anime_ep1")
            .expect("delete missing glossary"));
        assert_eq!(cache.get_glossary("anime_ep1").expect("gone"), None);

        assert!(cache.delete_media("m_crud").expect("delete media"));
        assert_eq!(cache.get_media("m_crud").expect("media gone"), None);

        // Empty media_id validation
        assert!(matches!(
            cache.upsert_asr_segments("  ", "ja", "m", &segs),
            Err(SubError::InvalidInput { .. })
        ));
    }

    #[tokio::test]
    async fn async_spawn_blocking_api_works() {
        let cache = SubtitleCache::open_in_memory().expect("open in memory");
        let media = MediaInfo {
            media_id: "m_async".to_string(),
            source_type: MediaSourceType::Upload,
            source_uri: "uploads/m_async.mp4".to_string(),
            title: None,
            duration_ms: Some(60_000),
            stream_url: "/api/v1/media/m_async/stream".to_string(),
            is_hls: false,
        };
        cache
            .upsert_media_async(media.clone())
            .await
            .expect("upsert");
        assert_eq!(
            cache
                .get_media_async("m_async".to_string())
                .await
                .expect("get"),
            Some(media)
        );

        let cue = make_cue(
            "m_async",
            500,
            2500,
            TranslationTier::TraditionalMt,
            "Hello",
            "Xin chào",
            false,
        );
        cache
            .upsert_cues_and_coverage_async(
                "m_async".to_string(),
                "en".to_string(),
                TranslationTier::TraditionalMt,
                "google".to_string(),
                "none".to_string(),
                vec![cue],
                Some(TimeRangeMs::new(0, 20_000)),
            )
            .await
            .expect("upsert cues async");

        let uncached = cache
            .uncached_subranges_async(
                "m_async".to_string(),
                0,
                30_000,
                "en".to_string(),
                TranslationTier::TraditionalMt,
                "google".to_string(),
                "none".to_string(),
            )
            .await
            .expect("uncached async");
        assert_eq!(uncached, vec![TimeRangeMs::new(20_000, 30_000)]);
    }
}
