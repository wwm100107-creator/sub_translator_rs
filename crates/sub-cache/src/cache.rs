use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::types::Value as SqlValue;
use rusqlite::{params_from_iter, Connection, OptionalExtension};
use sub_config::AppConfig;
use sub_types::{
    glossary_hash, AsrSegment, GlossaryDocument, GlossaryEntry, MediaInfo, MediaSourceType,
    SubError, SubtitleCue, TimeRangeMs, TranslationTier,
};

use crate::schema::{configure_connection, map_sqlite_err, migrate};

/// Thread-safe persistent SQLite cache for media metadata, ASR segments,
/// translated subtitle cues, coverage intervals, and character glossaries.
#[derive(Clone, Debug)]
pub struct SubtitleCache {
    conn: Arc<Mutex<Connection>>,
}

impl SubtitleCache {
    /// Opens (or creates) a SQLite cache database at `path`, enables WAL mode,
    /// and runs idempotent schema migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SubError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut conn = Connection::open(path).map_err(map_sqlite_err)?;
        configure_connection(&conn, false)?;
        migrate(&mut conn, now_unix_ms()?)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Opens a SQLite cache database using `AppConfig::cache_db_path`.
    pub fn from_config(config: &AppConfig) -> Result<Self, SubError> {
        Self::open(&config.cache_db_path)
    }

    /// Opens an isolated in-memory SQLite cache (primarily for unit/integration tests).
    pub fn open_in_memory() -> Result<Self, SubError> {
        let mut conn = Connection::open_in_memory().map_err(map_sqlite_err)?;
        configure_connection(&conn, true)?;
        migrate(&mut conn, now_unix_ms()?)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Executes a synchronous closure with exclusive access to the SQLite connection.
    pub fn with_conn<F, R>(&self, f: F) -> Result<R, SubError>
    where
        F: FnOnce(&mut Connection) -> Result<R, SubError>,
    {
        let mut guard = self.conn.lock().map_err(|_| {
            SubError::internal("CACHE_LOCK_POISONED", "SQLite cache mutex was poisoned")
        })?;
        f(&mut guard)
    }

    /// Runs a blocking cache operation on Tokio's blocking thread pool.
    pub async fn run_blocking<F, R>(&self, f: F) -> Result<R, SubError>
    where
        F: FnOnce(&Self) -> Result<R, SubError> + Send + 'static,
        R: Send + 'static,
    {
        let cache = self.clone();
        tokio::task::spawn_blocking(move || f(&cache))
            .await
            .map_err(|err| SubError::internal("CACHE_TASK_JOIN_ERROR", err.to_string()))?
    }

    // -------------------------------------------------------------------------
    // Media Registry
    // -------------------------------------------------------------------------

    pub fn upsert_media(&self, info: &MediaInfo) -> Result<(), SubError> {
        if info.media_id.trim().is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }

        let now_ms = now_unix_ms()?;
        let source_type_str = media_source_type_to_str(info.source_type);
        let local_path: Option<&str> = match info.source_type {
            MediaSourceType::LocalPath | MediaSourceType::Upload => Some(info.source_uri.as_str()),
            MediaSourceType::HlsUrl | MediaSourceType::HttpUrl => None,
        };
        let duration_ms = info.duration_ms.map(u64_to_i64).transpose()?;
        let is_hls: i64 = if info.is_hls { 1 } else { 0 };

        self.with_conn(|conn| {
            conn.execute(
                r#"
                INSERT INTO media_items (
                    media_id, source_type, source_uri, local_path, stream_url,
                    title, duration_ms, is_hls, created_at_ms, updated_at_ms
                )
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)
                ON CONFLICT(media_id) DO UPDATE SET
                    source_type   = excluded.source_type,
                    source_uri    = excluded.source_uri,
                    local_path    = excluded.local_path,
                    stream_url    = excluded.stream_url,
                    title         = excluded.title,
                    duration_ms   = excluded.duration_ms,
                    is_hls        = excluded.is_hls,
                    updated_at_ms = excluded.updated_at_ms
                "#,
                rusqlite::params![
                    info.media_id,
                    source_type_str,
                    info.source_uri,
                    local_path,
                    info.stream_url,
                    info.title,
                    duration_ms,
                    is_hls,
                    now_ms,
                ],
            )
            .map_err(map_sqlite_err)?;
            Ok(())
        })
    }

    pub fn get_media(&self, media_id: &str) -> Result<Option<MediaInfo>, SubError> {
        self.with_conn(|conn| {
            let row = conn
                .query_row(
                    r#"
                    SELECT media_id, source_type, source_uri, stream_url, title, duration_ms, is_hls
                    FROM media_items
                    WHERE media_id = ?1
                    "#,
                    rusqlite::params![media_id],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, String>(2)?,
                            row.get::<_, String>(3)?,
                            row.get::<_, Option<String>>(4)?,
                            row.get::<_, Option<i64>>(5)?,
                            row.get::<_, i64>(6)?,
                        ))
                    },
                )
                .optional()
                .map_err(map_sqlite_err)?;

            match row {
                None => Ok(None),
                Some((
                    media_id,
                    source_type_str,
                    source_uri,
                    stream_url,
                    title,
                    duration_ms,
                    is_hls,
                )) => {
                    let source_type = parse_media_source_type(&source_type_str)?;
                    let duration_ms = duration_ms.map(i64_to_u64).transpose()?;
                    Ok(Some(MediaInfo {
                        media_id,
                        source_type,
                        source_uri,
                        title,
                        duration_ms,
                        stream_url,
                        is_hls: is_hls != 0,
                    }))
                }
            }
        })
    }

    pub fn delete_media(&self, media_id: &str) -> Result<bool, SubError> {
        self.with_conn(|conn| {
            let tx = conn.transaction().map_err(map_sqlite_err)?;
            tx.execute(
                "DELETE FROM asr_segments WHERE media_id = ?1",
                rusqlite::params![media_id],
            )
            .map_err(map_sqlite_err)?;
            tx.execute(
                "DELETE FROM subtitle_cues WHERE media_id = ?1",
                rusqlite::params![media_id],
            )
            .map_err(map_sqlite_err)?;
            tx.execute(
                "DELETE FROM coverage_ranges WHERE media_id = ?1",
                rusqlite::params![media_id],
            )
            .map_err(map_sqlite_err)?;
            tx.execute(
                "DELETE FROM media_headers WHERE media_id = ?1",
                rusqlite::params![media_id],
            )
            .map_err(map_sqlite_err)?;
            let deleted = tx
                .execute(
                    "DELETE FROM media_items WHERE media_id = ?1",
                    rusqlite::params![media_id],
                )
                .map_err(map_sqlite_err)?;
            tx.commit().map_err(map_sqlite_err)?;
            Ok(deleted > 0)
        })
    }

    // -------------------------------------------------------------------------
    // ASR Segment Cache
    // -------------------------------------------------------------------------

    pub fn upsert_asr_segments(
        &self,
        media_id: &str,
        language: &str,
        asr_model_id: &str,
        segments: &[AsrSegment],
    ) -> Result<(), SubError> {
        if media_id.trim().is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }
        if segments.is_empty() {
            return Ok(());
        }

        let now_ms = now_unix_ms()?;
        self.with_conn(|conn| {
            let tx = conn.transaction().map_err(map_sqlite_err)?;
            {
                let mut stmt = tx
                    .prepare(
                        r#"
                        INSERT INTO asr_segments (
                            media_id, language, asr_model_id, start_ms, end_ms,
                            detected_language, text, avg_logprob, no_speech_prob,
                            compression_ratio, updated_at_ms
                        )
                        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                        ON CONFLICT(media_id, language, asr_model_id, start_ms, end_ms) DO UPDATE SET
                            detected_language = excluded.detected_language,
                            text              = excluded.text,
                            avg_logprob       = excluded.avg_logprob,
                            no_speech_prob    = excluded.no_speech_prob,
                            compression_ratio = excluded.compression_ratio,
                            updated_at_ms     = excluded.updated_at_ms
                        "#,
                    )
                    .map_err(map_sqlite_err)?;

                for seg in segments {
                    let start_ms = u64_to_i64(seg.start_ms)?;
                    let end_ms = u64_to_i64(seg.end_ms)?;
                    let detected_lang = if seg.language.trim().is_empty() {
                        language
                    } else {
                        seg.language.as_str()
                    };
                    stmt.execute(rusqlite::params![
                        media_id,
                        language,
                        asr_model_id,
                        start_ms,
                        end_ms,
                        detected_lang,
                        seg.text,
                        seg.avg_logprob.map(f64::from),
                        seg.no_speech_prob.map(f64::from),
                        seg.compression_ratio.map(f64::from),
                        now_ms,
                    ])
                    .map_err(map_sqlite_err)?;
                }
            }
            tx.commit().map_err(map_sqlite_err)?;
            Ok(())
        })
    }

    pub fn query_asr_segments(
        &self,
        media_id: &str,
        language: &str,
        asr_model_id: &str,
        from_ms: u64,
        to_ms: u64,
    ) -> Result<Vec<AsrSegment>, SubError> {
        if from_ms >= to_ms {
            return Ok(Vec::new());
        }
        let from_i64 = u64_to_i64(from_ms)?;
        let to_i64 = u64_to_i64(to_ms)?;

        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare(
                    r#"
                    SELECT start_ms, end_ms, detected_language, text,
                           avg_logprob, no_speech_prob, compression_ratio
                    FROM asr_segments
                    WHERE media_id = ?1
                      AND language = ?2
                      AND asr_model_id = ?3
                      AND end_ms > ?4
                      AND start_ms < ?5
                    ORDER BY start_ms ASC, end_ms ASC
                    "#,
                )
                .map_err(map_sqlite_err)?;

            let mut rows = stmt
                .query(rusqlite::params![
                    media_id,
                    language,
                    asr_model_id,
                    from_i64,
                    to_i64,
                ])
                .map_err(map_sqlite_err)?;

            let mut out = Vec::new();
            while let Some(row) = rows.next().map_err(map_sqlite_err)? {
                let start_ms = i64_to_u64(row.get::<_, i64>(0).map_err(map_sqlite_err)?)?;
                let end_ms = i64_to_u64(row.get::<_, i64>(1).map_err(map_sqlite_err)?)?;
                let detected_language: String = row.get(2).map_err(map_sqlite_err)?;
                let text: String = row.get(3).map_err(map_sqlite_err)?;
                let avg_logprob = row
                    .get::<_, Option<f64>>(4)
                    .map_err(map_sqlite_err)?
                    .map(|v| v as f32);
                let no_speech_prob = row
                    .get::<_, Option<f64>>(5)
                    .map_err(map_sqlite_err)?
                    .map(|v| v as f32);
                let compression_ratio = row
                    .get::<_, Option<f64>>(6)
                    .map_err(map_sqlite_err)?
                    .map(|v| v as f32);

                out.push(AsrSegment {
                    start_ms,
                    end_ms,
                    language: detected_language,
                    text,
                    avg_logprob,
                    no_speech_prob,
                    compression_ratio,
                });
            }
            Ok(out)
        })
    }

    // -------------------------------------------------------------------------
    // Translated Subtitle Cues & Coverage Ranges
    // -------------------------------------------------------------------------

    /// Atomically upserts translated cues (superseding any overlapping `is_partial = 1`
    /// cues for the same `(media_id, language, tier, model_id, glossary_hash)`) and
    /// merges `covered_range` into `coverage_ranges` within a single SQLite transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_cues_and_coverage(
        &self,
        media_id: &str,
        language: &str,
        tier: TranslationTier,
        model_id: &str,
        glossary_hash_val: &str,
        cues: &[SubtitleCue],
        covered_range: Option<TimeRangeMs>,
    ) -> Result<(), SubError> {
        if media_id.trim().is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }

        let now_ms = now_unix_ms()?;
        let tier_str = tier.as_str();

        self.with_conn(|conn| {
            let tx = conn.transaction().map_err(map_sqlite_err)?;

            if !cues.is_empty() {
                let mut delete_overlapping_partial = tx
                    .prepare(
                        r#"
                        DELETE FROM subtitle_cues
                        WHERE media_id = ?1
                          AND language = ?2
                          AND tier = ?3
                          AND model_id = ?4
                          AND glossary_hash = ?5
                          AND is_partial = 1
                          AND (
                              (start_ms < ?7 AND end_ms > ?6)
                              OR (start_ms = ?6 AND end_ms = ?7)
                          )
                        "#,
                    )
                    .map_err(map_sqlite_err)?;

                let mut upsert_cue = tx
                    .prepare(
                        r#"
                        INSERT INTO subtitle_cues (
                            media_id, language, tier, model_id, glossary_hash,
                            start_ms, end_ms, id, source_lang, source_text,
                            translated_text, warning_code, is_partial, updated_at_ms
                        )
                        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                        ON CONFLICT(media_id, language, tier, model_id, glossary_hash, start_ms, end_ms)
                        DO UPDATE SET
                            id              = excluded.id,
                            source_lang     = excluded.source_lang,
                            source_text     = excluded.source_text,
                            translated_text = excluded.translated_text,
                            warning_code    = excluded.warning_code,
                            is_partial      = excluded.is_partial,
                            updated_at_ms   = excluded.updated_at_ms
                        WHERE subtitle_cues.is_partial = 1 OR excluded.is_partial = 0
                        "#,
                    )
                    .map_err(map_sqlite_err)?;

                for cue in cues {
                    let start_ms = u64_to_i64(cue.start_ms)?;
                    let end_ms = u64_to_i64(cue.end_ms)?;
                    let cue_id = if cue.id.is_empty() {
                        SubtitleCue::compute_id(media_id, cue.start_ms, cue.end_ms, tier)
                    } else {
                        cue.id.clone()
                    };
                    let source_lang = if cue.source_lang.trim().is_empty() {
                        language
                    } else {
                        cue.source_lang.as_str()
                    };
                    let is_partial_int: i64 = if cue.is_partial { 1 } else { 0 };

                    if !cue.is_partial {
                        delete_overlapping_partial
                            .execute(rusqlite::params![
                                media_id,
                                language,
                                tier_str,
                                model_id,
                                glossary_hash_val,
                                start_ms,
                                end_ms,
                            ])
                            .map_err(map_sqlite_err)?;
                    }

                    upsert_cue
                        .execute(rusqlite::params![
                            media_id,
                            language,
                            tier_str,
                            model_id,
                            glossary_hash_val,
                            start_ms,
                            end_ms,
                            cue_id,
                            source_lang,
                            cue.source_text,
                            cue.translated_text,
                            cue.warning_code,
                            is_partial_int,
                            now_ms,
                        ])
                        .map_err(map_sqlite_err)?;
                }
            }

            if let Some(new_range) = covered_range {
                if !new_range.is_empty() {
                    let mut existing = Vec::new();
                    {
                        let mut select_cov = tx
                            .prepare(
                                r#"
                                SELECT start_ms, end_ms
                                FROM coverage_ranges
                                WHERE media_id = ?1
                                  AND language = ?2
                                  AND tier = ?3
                                  AND model_id = ?4
                                  AND glossary_hash = ?5
                                ORDER BY start_ms ASC, end_ms ASC
                                "#,
                            )
                            .map_err(map_sqlite_err)?;
                        let mut rows = select_cov
                            .query(rusqlite::params![
                                media_id,
                                language,
                                tier_str,
                                model_id,
                                glossary_hash_val,
                            ])
                            .map_err(map_sqlite_err)?;
                        while let Some(row) = rows.next().map_err(map_sqlite_err)? {
                            let s = i64_to_u64(row.get::<_, i64>(0).map_err(map_sqlite_err)?)?;
                            let e = i64_to_u64(row.get::<_, i64>(1).map_err(map_sqlite_err)?)?;
                            existing.push(TimeRangeMs::new(s, e));
                        }
                    }

                    existing.push(new_range);
                    let merged = TimeRangeMs::merge_ranges(&existing);

                    tx.execute(
                        r#"
                        DELETE FROM coverage_ranges
                        WHERE media_id = ?1
                          AND language = ?2
                          AND tier = ?3
                          AND model_id = ?4
                          AND glossary_hash = ?5
                        "#,
                        rusqlite::params![
                            media_id,
                            language,
                            tier_str,
                            model_id,
                            glossary_hash_val,
                        ],
                    )
                    .map_err(map_sqlite_err)?;

                    let mut insert_cov = tx
                        .prepare(
                            r#"
                            INSERT INTO coverage_ranges (
                                media_id, language, tier, model_id, glossary_hash,
                                start_ms, end_ms, updated_at_ms
                            )
                            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                            "#,
                        )
                        .map_err(map_sqlite_err)?;

                    for r in merged {
                        insert_cov
                            .execute(rusqlite::params![
                                media_id,
                                language,
                                tier_str,
                                model_id,
                                glossary_hash_val,
                                u64_to_i64(r.start_ms)?,
                                u64_to_i64(r.end_ms)?,
                                now_ms,
                            ])
                            .map_err(map_sqlite_err)?;
                    }
                }
            }

            tx.commit().map_err(map_sqlite_err)?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query_cues(
        &self,
        media_id: &str,
        language: &str,
        tier: TranslationTier,
        model_id: Option<&str>,
        glossary_hash_val: Option<&str>,
        from_ms: u64,
        to_ms: u64,
    ) -> Result<Vec<SubtitleCue>, SubError> {
        if from_ms >= to_ms {
            return Ok(Vec::new());
        }
        let from_i64 = u64_to_i64(from_ms)?;
        let to_i64 = u64_to_i64(to_ms)?;
        let tier_str = tier.as_str();

        self.with_conn(|conn| {
            let mut sql = String::from(
                r#"
                SELECT id, media_id, start_ms, end_ms, source_lang, source_text,
                       translated_text, tier, warning_code, is_partial
                FROM subtitle_cues
                WHERE media_id = ?1
                  AND language = ?2
                  AND tier = ?3
                  AND end_ms > ?4
                  AND start_ms < ?5
                "#,
            );

            let mut params: Vec<SqlValue> = vec![
                SqlValue::from(media_id.to_string()),
                SqlValue::from(language.to_string()),
                SqlValue::from(tier_str.to_string()),
                SqlValue::from(from_i64),
                SqlValue::from(to_i64),
            ];

            if let Some(m) = model_id {
                params.push(SqlValue::from(m.to_string()));
                sql.push_str(&format!(" AND model_id = ?{}", params.len()));
            }
            if let Some(gh) = glossary_hash_val {
                params.push(SqlValue::from(gh.to_string()));
                sql.push_str(&format!(" AND glossary_hash = ?{}", params.len()));
            }

            sql.push_str(" ORDER BY start_ms ASC, end_ms ASC, updated_at_ms DESC");

            let mut stmt = conn.prepare(&sql).map_err(map_sqlite_err)?;
            let mut rows = stmt
                .query(params_from_iter(params))
                .map_err(map_sqlite_err)?;

            let mut cues = Vec::new();
            while let Some(row) = rows.next().map_err(map_sqlite_err)? {
                let id: String = row.get(0).map_err(map_sqlite_err)?;
                let media_id: String = row.get(1).map_err(map_sqlite_err)?;
                let start_ms = i64_to_u64(row.get::<_, i64>(2).map_err(map_sqlite_err)?)?;
                let end_ms = i64_to_u64(row.get::<_, i64>(3).map_err(map_sqlite_err)?)?;
                let source_lang: String = row.get(4).map_err(map_sqlite_err)?;
                let source_text: String = row.get(5).map_err(map_sqlite_err)?;
                let translated_text: String = row.get(6).map_err(map_sqlite_err)?;
                let tier_s: String = row.get(7).map_err(map_sqlite_err)?;
                let tier = parse_tier(&tier_s)?;
                let warning_code: Option<String> = row.get(8).map_err(map_sqlite_err)?;
                let is_partial = row.get::<_, i64>(9).map_err(map_sqlite_err)? != 0;

                cues.push(SubtitleCue {
                    id,
                    media_id,
                    start_ms,
                    end_ms,
                    source_lang,
                    source_text,
                    translated_text,
                    tier,
                    warning_code,
                    is_partial,
                });
            }
            Ok(cues)
        })
    }

    pub fn get_coverage(
        &self,
        media_id: &str,
        language: &str,
        tier: TranslationTier,
        model_id: &str,
        glossary_hash_val: &str,
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        self.get_coverage_matching(
            media_id,
            language,
            tier,
            Some(model_id),
            Some(glossary_hash_val),
        )
    }

    /// Queries merged coverage intervals, optionally wildcarding `model_id` or `glossary_hash`.
    pub fn get_coverage_matching(
        &self,
        media_id: &str,
        language: &str,
        tier: TranslationTier,
        model_id: Option<&str>,
        glossary_hash_val: Option<&str>,
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        let tier_str = tier.as_str();
        self.with_conn(|conn| {
            let mut sql = String::from(
                r#"
                SELECT start_ms, end_ms
                FROM coverage_ranges
                WHERE media_id = ?1
                  AND language = ?2
                  AND tier = ?3
                "#,
            );

            let mut params: Vec<SqlValue> = vec![
                SqlValue::from(media_id.to_string()),
                SqlValue::from(language.to_string()),
                SqlValue::from(tier_str.to_string()),
            ];

            if let Some(m) = model_id {
                params.push(SqlValue::from(m.to_string()));
                sql.push_str(&format!(" AND model_id = ?{}", params.len()));
            }
            if let Some(gh) = glossary_hash_val {
                params.push(SqlValue::from(gh.to_string()));
                sql.push_str(&format!(" AND glossary_hash = ?{}", params.len()));
            }

            sql.push_str(" ORDER BY start_ms ASC, end_ms ASC");

            let mut stmt = conn.prepare(&sql).map_err(map_sqlite_err)?;
            let mut rows = stmt
                .query(params_from_iter(params))
                .map_err(map_sqlite_err)?;

            let mut raw = Vec::new();
            while let Some(row) = rows.next().map_err(map_sqlite_err)? {
                let s = i64_to_u64(row.get::<_, i64>(0).map_err(map_sqlite_err)?)?;
                let e = i64_to_u64(row.get::<_, i64>(1).map_err(map_sqlite_err)?)?;
                raw.push(TimeRangeMs::new(s, e));
            }
            Ok(TimeRangeMs::merge_ranges(&raw))
        })
    }

    /// Computes `[start_ms, end_ms) \ coverage_ranges` for the exact cache key
    /// `(media_id, language, tier, model_id, glossary_hash)`.
    #[allow(clippy::too_many_arguments)]
    pub fn uncached_subranges(
        &self,
        media_id: &str,
        start_ms: u64,
        end_ms: u64,
        language: &str,
        tier: TranslationTier,
        model_id: &str,
        glossary_hash_val: &str,
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        let window = TimeRangeMs::new(start_ms, end_ms);
        if window.is_empty() {
            return Ok(Vec::new());
        }
        let covered = self.get_coverage(media_id, language, tier, model_id, glossary_hash_val)?;
        Ok(subtract_ranges(window, &covered))
    }

    // -------------------------------------------------------------------------
    // Glossaries
    // -------------------------------------------------------------------------

    pub fn put_glossary(&self, doc: &GlossaryDocument) -> Result<String, SubError> {
        if doc.id.trim().is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_GLOSSARY_ID",
                "glossary_id must not be empty",
            ));
        }

        let entries_json = serde_json::to_string(&doc.entries)?;
        let hash = glossary_hash(&doc.entries);
        let now_ms = now_unix_ms()?;

        self.with_conn(|conn| {
            conn.execute(
                r#"
                INSERT INTO glossaries (glossary_id, entries_json, glossary_hash, updated_at_ms)
                VALUES (?1, ?2, ?3, ?4)
                ON CONFLICT(glossary_id) DO UPDATE SET
                    entries_json  = excluded.entries_json,
                    glossary_hash = excluded.glossary_hash,
                    updated_at_ms = excluded.updated_at_ms
                "#,
                rusqlite::params![doc.id, entries_json, hash, now_ms],
            )
            .map_err(map_sqlite_err)?;
            Ok(())
        })?;

        Ok(hash)
    }

    pub fn get_glossary(&self, glossary_id: &str) -> Result<Option<GlossaryDocument>, SubError> {
        Ok(self
            .get_glossary_with_hash(glossary_id)?
            .map(|(doc, _)| doc))
    }

    pub fn get_glossary_with_hash(
        &self,
        glossary_id: &str,
    ) -> Result<Option<(GlossaryDocument, String)>, SubError> {
        self.with_conn(|conn| {
            let row = conn
                .query_row(
                    r#"
                    SELECT entries_json, glossary_hash
                    FROM glossaries
                    WHERE glossary_id = ?1
                    "#,
                    rusqlite::params![glossary_id],
                    |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
                )
                .optional()
                .map_err(map_sqlite_err)?;

            match row {
                None => Ok(None),
                Some((entries_json, hash)) => {
                    let entries: Vec<GlossaryEntry> = serde_json::from_str(&entries_json)?;
                    Ok(Some((
                        GlossaryDocument {
                            id: glossary_id.to_string(),
                            entries,
                        },
                        hash,
                    )))
                }
            }
        })
    }

    pub fn delete_glossary(&self, glossary_id: &str) -> Result<bool, SubError> {
        self.with_conn(|conn| {
            let deleted = conn
                .execute(
                    "DELETE FROM glossaries WHERE glossary_id = ?1",
                    rusqlite::params![glossary_id],
                )
                .map_err(map_sqlite_err)?;
            Ok(deleted > 0)
        })
    }

    // -------------------------------------------------------------------------
    // Cache Invalidation
    // -------------------------------------------------------------------------

    /// Clears cached `asr_segments`, `subtitle_cues`, and `coverage_ranges`
    /// (scoped to `media_id` if provided, or across all media when `None`).
    /// Registered `media_items` and `glossaries` are preserved so active playback
    /// and streaming endpoints continue resolving while subtitles re-translate.
    pub fn clear_cache(&self, media_id: Option<&str>) -> Result<(), SubError> {
        self.with_conn(|conn| {
            let tx = conn.transaction().map_err(map_sqlite_err)?;
            match media_id {
                Some(id) => {
                    tx.execute(
                        "DELETE FROM asr_segments WHERE media_id = ?1",
                        rusqlite::params![id],
                    )
                    .map_err(map_sqlite_err)?;
                    tx.execute(
                        "DELETE FROM subtitle_cues WHERE media_id = ?1",
                        rusqlite::params![id],
                    )
                    .map_err(map_sqlite_err)?;
                    tx.execute(
                        "DELETE FROM coverage_ranges WHERE media_id = ?1",
                        rusqlite::params![id],
                    )
                    .map_err(map_sqlite_err)?;
                }
                None => {
                    tx.execute("DELETE FROM asr_segments", [])
                        .map_err(map_sqlite_err)?;
                    tx.execute("DELETE FROM subtitle_cues", [])
                        .map_err(map_sqlite_err)?;
                    tx.execute("DELETE FROM coverage_ranges", [])
                        .map_err(map_sqlite_err)?;
                }
            }
            tx.commit().map_err(map_sqlite_err)?;
            Ok(())
        })
    }

    // -------------------------------------------------------------------------
    // Async (`spawn_blocking`) Convenience API
    // -------------------------------------------------------------------------

    pub async fn upsert_media_async(&self, info: MediaInfo) -> Result<(), SubError> {
        self.run_blocking(move |c| c.upsert_media(&info)).await
    }

    pub async fn get_media_async(&self, media_id: String) -> Result<Option<MediaInfo>, SubError> {
        self.run_blocking(move |c| c.get_media(&media_id)).await
    }

    pub async fn delete_media_async(&self, media_id: String) -> Result<bool, SubError> {
        self.run_blocking(move |c| c.delete_media(&media_id)).await
    }

    pub async fn upsert_asr_segments_async(
        &self,
        media_id: String,
        language: String,
        asr_model_id: String,
        segments: Vec<AsrSegment>,
    ) -> Result<(), SubError> {
        self.run_blocking(move |c| {
            c.upsert_asr_segments(&media_id, &language, &asr_model_id, &segments)
        })
        .await
    }

    pub async fn query_asr_segments_async(
        &self,
        media_id: String,
        language: String,
        asr_model_id: String,
        from_ms: u64,
        to_ms: u64,
    ) -> Result<Vec<AsrSegment>, SubError> {
        self.run_blocking(move |c| {
            c.query_asr_segments(&media_id, &language, &asr_model_id, from_ms, to_ms)
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn upsert_cues_and_coverage_async(
        &self,
        media_id: String,
        language: String,
        tier: TranslationTier,
        model_id: String,
        glossary_hash_val: String,
        cues: Vec<SubtitleCue>,
        covered_range: Option<TimeRangeMs>,
    ) -> Result<(), SubError> {
        self.run_blocking(move |c| {
            c.upsert_cues_and_coverage(
                &media_id,
                &language,
                tier,
                &model_id,
                &glossary_hash_val,
                &cues,
                covered_range,
            )
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn query_cues_async(
        &self,
        media_id: String,
        language: String,
        tier: TranslationTier,
        model_id: Option<String>,
        glossary_hash_val: Option<String>,
        from_ms: u64,
        to_ms: u64,
    ) -> Result<Vec<SubtitleCue>, SubError> {
        self.run_blocking(move |c| {
            c.query_cues(
                &media_id,
                &language,
                tier,
                model_id.as_deref(),
                glossary_hash_val.as_deref(),
                from_ms,
                to_ms,
            )
        })
        .await
    }

    pub async fn get_coverage_async(
        &self,
        media_id: String,
        language: String,
        tier: TranslationTier,
        model_id: String,
        glossary_hash_val: String,
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        self.run_blocking(move |c| {
            c.get_coverage(&media_id, &language, tier, &model_id, &glossary_hash_val)
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn uncached_subranges_async(
        &self,
        media_id: String,
        start_ms: u64,
        end_ms: u64,
        language: String,
        tier: TranslationTier,
        model_id: String,
        glossary_hash_val: String,
    ) -> Result<Vec<TimeRangeMs>, SubError> {
        self.run_blocking(move |c| {
            c.uncached_subranges(
                &media_id,
                start_ms,
                end_ms,
                &language,
                tier,
                &model_id,
                &glossary_hash_val,
            )
        })
        .await
    }

    pub async fn put_glossary_async(&self, doc: GlossaryDocument) -> Result<String, SubError> {
        self.run_blocking(move |c| c.put_glossary(&doc)).await
    }

    pub async fn get_glossary_async(
        &self,
        glossary_id: String,
    ) -> Result<Option<GlossaryDocument>, SubError> {
        self.run_blocking(move |c| c.get_glossary(&glossary_id))
            .await
    }

    pub async fn delete_glossary_async(&self, glossary_id: String) -> Result<bool, SubError> {
        self.run_blocking(move |c| c.delete_glossary(&glossary_id))
            .await
    }

    pub fn upsert_media_headers(
        &self,
        media_id: &str,
        headers: &BTreeMap<String, String>,
    ) -> Result<(), SubError> {
        if media_id.trim().is_empty() {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_ID",
                "media_id must not be empty",
            ));
        }
        let now_ms = now_unix_ms()?;
        let json = serde_json::to_string(headers).map_err(|err| {
            SubError::internal(
                "MEDIA_HEADERS_ENCODE_ERROR",
                format!("failed to serialize media headers: {err}"),
            )
        })?;
        self.with_conn(|conn| {
            conn.execute(
                r#"
                INSERT INTO media_headers (media_id, headers_json, updated_at_ms)
                VALUES (?1, ?2, ?3)
                ON CONFLICT(media_id) DO UPDATE SET
                    headers_json  = excluded.headers_json,
                    updated_at_ms = excluded.updated_at_ms
                "#,
                rusqlite::params![media_id, json, now_ms],
            )
            .map_err(map_sqlite_err)?;
            Ok(())
        })
    }

    pub fn get_media_headers(&self, media_id: &str) -> Result<BTreeMap<String, String>, SubError> {
        self.with_conn(|conn| {
            let raw: Option<String> = conn
                .query_row(
                    "SELECT headers_json FROM media_headers WHERE media_id = ?1",
                    rusqlite::params![media_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(map_sqlite_err)?;
            match raw {
                None => Ok(BTreeMap::new()),
                Some(json) => serde_json::from_str(&json).map_err(|err| {
                    SubError::internal(
                        "MEDIA_HEADERS_DECODE_ERROR",
                        format!("failed to deserialize media headers: {err}"),
                    )
                }),
            }
        })
    }

    pub async fn upsert_media_headers_async(
        &self,
        media_id: String,
        headers: BTreeMap<String, String>,
    ) -> Result<(), SubError> {
        self.run_blocking(move |c| c.upsert_media_headers(&media_id, &headers))
            .await
    }

    pub async fn get_media_headers_async(
        &self,
        media_id: String,
    ) -> Result<BTreeMap<String, String>, SubError> {
        self.run_blocking(move |c| c.get_media_headers(&media_id))
            .await
    }

    pub async fn clear_cache_async(&self, media_id: Option<String>) -> Result<(), SubError> {
        self.run_blocking(move |c| c.clear_cache(media_id.as_deref()))
            .await
    }
}

/// Pure interval subtraction: computes `window \ covered` over half-open intervals `[start_ms, end_ms)`.
pub fn subtract_ranges(window: TimeRangeMs, covered: &[TimeRangeMs]) -> Vec<TimeRangeMs> {
    if window.is_empty() {
        return Vec::new();
    }
    let normalized = TimeRangeMs::merge_ranges(covered);
    let mut cursor = window.start_ms;
    let mut missing = Vec::new();

    for cov in normalized {
        if cov.end_ms <= cursor {
            continue;
        }
        if cov.start_ms >= window.end_ms {
            break;
        }
        if cov.start_ms > cursor {
            missing.push(TimeRangeMs::new(cursor, cov.start_ms.min(window.end_ms)));
        }
        cursor = cursor.max(cov.end_ms);
        if cursor >= window.end_ms {
            break;
        }
    }

    if cursor < window.end_ms {
        missing.push(TimeRangeMs::new(cursor, window.end_ms));
    }

    missing
}

fn now_unix_ms() -> Result<i64, SubError> {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| SubError::internal("SYSTEM_CLOCK_ERROR", err.to_string()))?;
    i64::try_from(dur.as_millis())
        .map_err(|_| SubError::internal("SYSTEM_CLOCK_OVERFLOW", "unix ms exceeds i64::MAX"))
}

fn u64_to_i64(value: u64) -> Result<i64, SubError> {
    i64::try_from(value).map_err(|_| {
        SubError::invalid_input(
            "INTEGER_OVERFLOW",
            format!("value {value} exceeds SQLite signed 64-bit integer range"),
        )
    })
}

fn i64_to_u64(value: i64) -> Result<u64, SubError> {
    u64::try_from(value).map_err(|_| {
        SubError::internal(
            "CACHE_CORRUPT_DATA",
            format!("negative SQLite integer {value} where unsigned value was expected"),
        )
    })
}

fn media_source_type_to_str(source_type: MediaSourceType) -> &'static str {
    match source_type {
        MediaSourceType::LocalPath => "local_path",
        MediaSourceType::Upload => "upload",
        MediaSourceType::HlsUrl => "hls_url",
        MediaSourceType::HttpUrl => "http_url",
    }
}

fn parse_media_source_type(raw: &str) -> Result<MediaSourceType, SubError> {
    match raw {
        "local_path" => Ok(MediaSourceType::LocalPath),
        "upload" => Ok(MediaSourceType::Upload),
        "hls_url" => Ok(MediaSourceType::HlsUrl),
        "http_url" => Ok(MediaSourceType::HttpUrl),
        other => Err(SubError::internal(
            "CACHE_CORRUPT_DATA",
            format!("unknown media source_type '{other}'"),
        )),
    }
}

fn parse_tier(raw: &str) -> Result<TranslationTier, SubError> {
    match raw {
        "local_gguf" => Ok(TranslationTier::LocalGguf),
        "user_llm_api" => Ok(TranslationTier::UserLlmApi),
        "traditional_mt" => Ok(TranslationTier::TraditionalMt),
        other => Err(SubError::internal(
            "CACHE_CORRUPT_DATA",
            format!("unknown translation tier '{other}'"),
        )),
    }
}
