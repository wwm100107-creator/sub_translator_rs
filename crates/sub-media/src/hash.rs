use std::io::{BufReader, Read};
use std::path::Path;

use sub_types::SubError;
use url::Url;

const FILE_HASH_BUFFER_BYTES: usize = 64 * 1024;

/// Incremental BLAKE3 hasher for streaming file uploads without buffering the
/// whole file in memory.
#[derive(Debug, Clone)]
pub struct StreamingMediaHasher {
    hasher: blake3::Hasher,
}

impl Default for StreamingMediaHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingMediaHasher {
    pub fn new() -> Self {
        Self {
            hasher: blake3::Hasher::new(),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) {
        self.hasher.update(chunk);
    }

    pub fn finalize(self) -> String {
        self.hasher.finalize().to_hex().to_string()
    }
}

/// Canonicalizes an HTTP/HLS URL for deterministic hashing by trimming
/// whitespace, normalizing scheme/host/default-ports via `url::Url`, and
/// stripping any fragment (`#...`).
pub fn canonicalize_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(mut parsed) = Url::parse(trimmed) {
        parsed.set_fragment(None);
        return parsed.to_string();
    }
    trimmed.to_string()
}

/// Computes a deterministic 64-char BLAKE3 hex `media_id` for a URL.
pub fn compute_url_media_id(url: &str) -> String {
    let canonical = canonicalize_url(url);
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"url:");
    hasher.update(canonical.as_bytes());
    hasher.finalize().to_hex().to_string()
}

/// Computes a deterministic 64-char BLAKE3 hex `media_id` from raw bytes.
pub fn compute_bytes_media_id(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Computes a deterministic 64-char BLAKE3 hex `media_id` by streaming a local
/// file's bytes in 64 KiB chunks.
pub fn compute_file_media_id(path: &Path) -> Result<String, SubError> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(SubError::not_found(
                "MEDIA_FILE_NOT_FOUND",
                format!("media file not found: {}", path.display()),
            ));
        }
        Err(err) => return Err(SubError::Io(err)),
    };

    if !meta.is_file() {
        return Err(SubError::invalid_input(
            "MEDIA_PATH_NOT_A_FILE",
            format!("media path is not a regular file: {}", path.display()),
        ));
    }

    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(FILE_HASH_BUFFER_BYTES, file);
    let mut hasher = StreamingMediaHasher::new();
    let mut buf = vec![0u8; FILE_HASH_BUFFER_BYTES];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hasher.finalize())
}

/// Async wrapper around `compute_file_media_id` executed on `spawn_blocking`.
pub async fn compute_file_media_id_async(path: &Path) -> Result<String, SubError> {
    let owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || compute_file_media_id(&owned))
        .await
        .map_err(|err| {
            SubError::internal("HASH_TASK_JOIN_ERROR", format!("hash task failed: {err}"))
        })?
}
