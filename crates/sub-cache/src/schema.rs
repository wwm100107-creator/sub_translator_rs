use rusqlite::Connection;
use sub_types::SubError;

pub const CURRENT_SCHEMA_VERSION: i64 = 1;

const SCHEMA_V1_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version       INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS media_items (
    media_id      TEXT PRIMARY KEY,
    source_type   TEXT NOT NULL,
    source_uri    TEXT NOT NULL,
    local_path    TEXT NULL,
    stream_url    TEXT NOT NULL,
    title         TEXT NULL,
    duration_ms   INTEGER NULL,
    is_hls        INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS asr_segments (
    media_id          TEXT NOT NULL,
    language          TEXT NOT NULL,
    asr_model_id      TEXT NOT NULL,
    start_ms          INTEGER NOT NULL,
    end_ms            INTEGER NOT NULL,
    detected_language TEXT NOT NULL,
    text              TEXT NOT NULL,
    avg_logprob       REAL NULL,
    no_speech_prob    REAL NULL,
    compression_ratio REAL NULL,
    updated_at_ms     INTEGER NOT NULL,
    PRIMARY KEY (media_id, language, asr_model_id, start_ms, end_ms)
);

CREATE INDEX IF NOT EXISTS idx_asr_segments_lookup
    ON asr_segments (media_id, language, asr_model_id, start_ms, end_ms);

CREATE TABLE IF NOT EXISTS subtitle_cues (
    media_id        TEXT NOT NULL,
    language        TEXT NOT NULL,
    tier            TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    glossary_hash   TEXT NOT NULL,
    start_ms        INTEGER NOT NULL,
    end_ms          INTEGER NOT NULL,
    id              TEXT NOT NULL,
    source_lang     TEXT NOT NULL,
    source_text     TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    warning_code    TEXT NULL,
    is_partial      INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    PRIMARY KEY (media_id, language, tier, model_id, glossary_hash, start_ms, end_ms)
);

CREATE INDEX IF NOT EXISTS idx_subtitle_cues_lookup
    ON subtitle_cues (media_id, language, tier, start_ms, end_ms);

CREATE TABLE IF NOT EXISTS coverage_ranges (
    media_id      TEXT NOT NULL,
    language      TEXT NOT NULL,
    tier          TEXT NOT NULL,
    model_id      TEXT NOT NULL,
    glossary_hash TEXT NOT NULL,
    start_ms      INTEGER NOT NULL,
    end_ms        INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    PRIMARY KEY (media_id, language, tier, model_id, glossary_hash, start_ms, end_ms)
);

CREATE INDEX IF NOT EXISTS idx_coverage_ranges_lookup
    ON coverage_ranges (media_id, language, tier, model_id, glossary_hash, start_ms, end_ms);

CREATE TABLE IF NOT EXISTS glossaries (
    glossary_id   TEXT PRIMARY KEY,
    entries_json  TEXT NOT NULL,
    glossary_hash TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
"#;

pub fn configure_connection(conn: &Connection, is_memory: bool) -> Result<(), SubError> {
    if !is_memory {
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(map_sqlite_err)?;
    }
    conn.pragma_update(None, "synchronous", "NORMAL")
        .map_err(map_sqlite_err)?;
    conn.pragma_update(None, "foreign_keys", "ON")
        .map_err(map_sqlite_err)?;
    conn.pragma_update(None, "busy_timeout", 5000_i64)
        .map_err(map_sqlite_err)?;
    Ok(())
}

pub fn migrate(conn: &mut Connection, now_ms: i64) -> Result<(), SubError> {
    let tx = conn.transaction().map_err(map_sqlite_err)?;

    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at_ms INTEGER NOT NULL);",
    )
    .map_err(map_sqlite_err)?;

    let current_version: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )
        .map_err(map_sqlite_err)?;

    if current_version < 1 {
        tx.execute_batch(SCHEMA_V1_SQL).map_err(map_sqlite_err)?;
        tx.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at_ms) VALUES (?1, ?2)",
            rusqlite::params![1_i64, now_ms],
        )
        .map_err(map_sqlite_err)?;
    }

    // Additive per-media HTTP header store (Referer / Origin / User-Agent for HLS/HTTP playback)
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS media_headers (
            media_id      TEXT PRIMARY KEY,
            headers_json  TEXT NOT NULL,
            updated_at_ms INTEGER NOT NULL
        );
        "#,
    )
    .map_err(map_sqlite_err)?;

    tx.commit().map_err(map_sqlite_err)?;
    Ok(())
}

pub(crate) fn map_sqlite_err(err: rusqlite::Error) -> SubError {
    SubError::internal("CACHE_DB_ERROR", err.to_string())
}
