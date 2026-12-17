use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use sub_config::AppConfig;
use sub_types::{MediaInfo, MediaSourceType, SubError};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tracing::warn;

use crate::hls::{
    build_windowed_playlist_slice, fetch_and_resolve_hls_with_headers, format_ffmpeg_headers,
    sanitize_http_headers, DEFAULT_HLS_FETCH_TIMEOUT,
};
use crate::probe::probe_media_with_headers;

pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;
pub const DEFAULT_FFMPEG_TIMEOUT: Duration = Duration::from_secs(30);

static TEMP_MANIFEST_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaExtractionSource {
    LocalFile(PathBuf),
    HttpUrl(String),
    HlsUrl(String),
}

impl MediaExtractionSource {
    pub fn from_media_info(info: &MediaInfo) -> Self {
        if info.is_hls || info.source_type == MediaSourceType::HlsUrl {
            return Self::HlsUrl(info.source_uri.clone());
        }
        match info.source_type {
            MediaSourceType::LocalPath | MediaSourceType::Upload => {
                Self::LocalFile(PathBuf::from(&info.source_uri))
            }
            MediaSourceType::HlsUrl => Self::HlsUrl(info.source_uri.clone()),
            MediaSourceType::HttpUrl => Self::HttpUrl(info.source_uri.clone()),
        }
    }
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Converts raw little-endian 32-bit float PCM bytes into normalized `f32` samples,
/// safely ignoring any trailing partial frame (< 4 bytes) and sanitizing non-finite values.
pub fn decode_f32le_pcm(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _remainder) = bytes.as_chunks::<4>();
    let mut samples = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        let sample = f32::from_le_bytes(chunk);
        if sample.is_finite() {
            samples.push(sample.clamp(-1.0, 1.0));
        } else {
            samples.push(0.0);
        }
    }
    samples
}

/// Extracts a 16 kHz mono `f32` PCM window `[start_ms, end_ms)` from a local video/audio file,
/// HTTP media URL, or HLS `.m3u8` stream using `ffmpeg` with the default 30s timeout.
pub async fn extract_pcm_window(
    config: &AppConfig,
    source: &MediaExtractionSource,
    start_ms: u64,
    end_ms: u64,
) -> Result<Vec<f32>, SubError> {
    extract_pcm_window_with_headers_and_timeout(
        config,
        source,
        &BTreeMap::new(),
        start_ms,
        end_ms,
        DEFAULT_FFMPEG_TIMEOUT,
    )
    .await
}

/// Extracts a 16 kHz mono `f32` PCM window `[start_ms, end_ms)` with optional HTTP playback
/// headers (`Referer`, `Origin`, `User-Agent`) using the default 30s timeout.
pub async fn extract_pcm_window_with_headers(
    config: &AppConfig,
    source: &MediaExtractionSource,
    headers: &BTreeMap<String, String>,
    start_ms: u64,
    end_ms: u64,
) -> Result<Vec<f32>, SubError> {
    extract_pcm_window_with_headers_and_timeout(
        config,
        source,
        headers,
        start_ms,
        end_ms,
        DEFAULT_FFMPEG_TIMEOUT,
    )
    .await
}

/// Extracts a 16 kHz mono `f32` PCM window `[start_ms, end_ms)` with an explicit `ffmpeg` timeout.
pub async fn extract_pcm_window_with_timeout(
    config: &AppConfig,
    source: &MediaExtractionSource,
    start_ms: u64,
    end_ms: u64,
    timeout: Duration,
) -> Result<Vec<f32>, SubError> {
    extract_pcm_window_with_headers_and_timeout(
        config,
        source,
        &BTreeMap::new(),
        start_ms,
        end_ms,
        timeout,
    )
    .await
}

/// Extracts a 16 kHz mono `f32` PCM window `[start_ms, end_ms)` with optional HTTP playback
/// headers and an explicit `ffmpeg` timeout.
pub async fn extract_pcm_window_with_headers_and_timeout(
    config: &AppConfig,
    source: &MediaExtractionSource,
    headers: &BTreeMap<String, String>,
    start_ms: u64,
    end_ms: u64,
    timeout: Duration,
) -> Result<Vec<f32>, SubError> {
    if start_ms >= end_ms {
        return Err(SubError::invalid_input(
            "INVALID_EXTRACTION_RANGE",
            format!("start_ms ({start_ms}) must be less than end_ms ({end_ms})"),
        ));
    }

    let dur_ms = end_ms - start_ms;
    let clean_headers = sanitize_http_headers(headers);

    match source {
        MediaExtractionSource::LocalFile(path) => {
            if !path.exists() {
                return Err(SubError::not_found(
                    "MEDIA_FILE_NOT_FOUND",
                    format!("media file not found: {}", path.display()),
                ));
            }
            if !path.is_file() {
                return Err(SubError::invalid_input(
                    "MEDIA_PATH_NOT_A_FILE",
                    format!("media path is not a regular file: {}", path.display()),
                ));
            }
            let input_str = path.to_string_lossy().into_owned();
            extract_with_audio_check(
                config,
                &input_str,
                &clean_headers,
                start_ms,
                dur_ms,
                false,
                false,
                timeout,
            )
            .await
        }
        MediaExtractionSource::HttpUrl(url) => {
            let trimmed = url.trim();
            if trimmed.is_empty() {
                return Err(SubError::invalid_input(
                    "EMPTY_MEDIA_SOURCE",
                    "HTTP media URL must not be empty",
                ));
            }
            extract_with_audio_check(
                config,
                trimmed,
                &clean_headers,
                start_ms,
                dur_ms,
                false,
                false,
                timeout,
            )
            .await
        }
        MediaExtractionSource::HlsUrl(url) => {
            let trimmed = url.trim();
            if trimmed.is_empty() {
                return Err(SubError::invalid_input(
                    "EMPTY_MEDIA_SOURCE",
                    "HLS URL must not be empty",
                ));
            }

            let resolved = match fetch_and_resolve_hls_with_headers(
                trimmed,
                &clean_headers,
                DEFAULT_HLS_FETCH_TIMEOUT,
            )
            .await
            {
                Ok(r) => r,
                Err(err) if !clean_headers.is_empty() => {
                    warn!(
                        error = %err,
                        url = %trimmed,
                        "HLS playlist fetch failed; falling back to direct ffmpeg HLS demuxer"
                    );
                    return extract_with_audio_check(
                        config,
                        trimmed,
                        &clean_headers,
                        start_ms,
                        dur_ms,
                        false,
                        true,
                        timeout,
                    )
                    .await;
                }
                Err(err) => return Err(err),
            };
            if resolved.media.has_endlist
                && resolved
                    .media
                    .total_duration_ms
                    .is_some_and(|total| start_ms >= total)
            {
                return Ok(Vec::new());
            }

            // Note: ffmpeg drops `-headers` when reading nested https:// segments from a local
            // `file:` mini-playlist, so when playback HTTP headers (Referer/Origin/User-Agent)
            // are required, open the resolved remote media playlist URL directly with `-headers`
            // and `-ss` (ffmpeg's HLS demuxer seeks cleanly and forwards headers to every segment).
            if clean_headers.is_empty() {
                if let Some(slice) =
                    build_windowed_playlist_slice(&resolved.media, start_ms, end_ms)
                {
                    tokio::fs::create_dir_all(&config.tmp_dir).await?;
                    let seq = TEMP_MANIFEST_SEQ.fetch_add(1, Ordering::Relaxed);
                    let manifest_path = config.tmp_dir.join(format!(
                        "hls_window_{}_{}.m3u8",
                        std::process::id(),
                        seq
                    ));
                    tokio::fs::write(&manifest_path, slice.playlist_m3u8.as_bytes()).await?;
                    let guard = TempFileGuard::new(manifest_path);
                    let manifest_str = guard.path().to_string_lossy().into_owned();

                    match run_ffmpeg_pcm_extract(
                        config,
                        &manifest_str,
                        &clean_headers,
                        slice.relative_offset_ms,
                        dur_ms,
                        true,
                        true,
                        timeout,
                    )
                    .await
                    {
                        Ok(samples) => {
                            drop(guard);
                            if !samples.is_empty() {
                                return Ok(samples);
                            }
                            if let Ok(probe) = probe_media_with_headers(
                                config,
                                &resolved.media_url,
                                &clean_headers,
                                DEFAULT_HLS_FETCH_TIMEOUT,
                            )
                            .await
                            {
                                if !probe.has_audio {
                                    return Err(SubError::unprocessable(
                                        "NO_AUDIO_STREAM",
                                        "HLS stream does not contain an audio stream",
                                    ));
                                }
                            }
                            return Ok(samples);
                        }
                        Err(err @ SubError::Timeout { .. })
                        | Err(err @ SubError::ServiceUnavailable { .. }) => {
                            drop(guard);
                            return Err(err);
                        }
                        Err(SubError::UnprocessableEntity { code, message })
                            if code == "NO_AUDIO_STREAM" =>
                        {
                            drop(guard);
                            return Err(SubError::UnprocessableEntity { code, message });
                        }
                        Err(err) => {
                            drop(guard);
                            warn!(
                                error = %err,
                                media_url = %resolved.media_url,
                                "windowed HLS mini-playlist extraction failed; falling back to direct variant URL"
                            );
                        }
                    }
                }
            }

            extract_with_audio_check(
                config,
                &resolved.media_url,
                &clean_headers,
                start_ms,
                dur_ms,
                false,
                true,
                timeout,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn extract_with_audio_check(
    config: &AppConfig,
    input: &str,
    headers: &BTreeMap<String, String>,
    start_ms: u64,
    dur_ms: u64,
    is_local_hls_manifest: bool,
    is_hls_stream: bool,
    timeout: Duration,
) -> Result<Vec<f32>, SubError> {
    match run_ffmpeg_pcm_extract(
        config,
        input,
        headers,
        start_ms,
        dur_ms,
        is_local_hls_manifest,
        is_hls_stream,
        timeout,
    )
    .await
    {
        Ok(samples) => {
            if samples.is_empty() {
                if let Ok(probe) =
                    probe_media_with_headers(config, input, headers, DEFAULT_HLS_FETCH_TIMEOUT)
                        .await
                {
                    if !probe.has_audio {
                        return Err(SubError::unprocessable(
                            "NO_AUDIO_STREAM",
                            format!("media source '{input}' does not contain an audio stream"),
                        ));
                    }
                }
            }
            Ok(samples)
        }
        Err(SubError::UnprocessableEntity { code, message }) if code == "FFMPEG_FAILED" => {
            if let Ok(probe) =
                probe_media_with_headers(config, input, headers, DEFAULT_HLS_FETCH_TIMEOUT).await
            {
                if !probe.has_audio {
                    return Err(SubError::unprocessable(
                        "NO_AUDIO_STREAM",
                        format!("media source '{input}' does not contain an audio stream"),
                    ));
                }
            }
            Err(SubError::UnprocessableEntity { code, message })
        }
        Err(err) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_ffmpeg_pcm_extract(
    config: &AppConfig,
    input: &str,
    headers: &BTreeMap<String, String>,
    start_ms: u64,
    dur_ms: u64,
    is_local_hls_manifest: bool,
    is_hls_stream: bool,
    timeout: Duration,
) -> Result<Vec<f32>, SubError> {
    let start_s = format!("{:.3}", (start_ms as f64) / 1000.0);
    let dur_s = format!("{:.3}", (dur_ms as f64) / 1000.0);
    let is_remote_http = {
        let lower = input.trim().to_ascii_lowercase();
        lower.starts_with("http://") || lower.starts_with("https://")
    };

    let mut cmd = Command::new(&config.ffmpeg_exe);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error"]);
    if is_local_hls_manifest {
        cmd.args(["-protocol_whitelist", "file,http,https,tcp,tls,crypto"]);
    }
    if is_hls_stream || is_local_hls_manifest {
        cmd.args(["-allowed_extensions", "ALL", "-extension_picky", "0"]);
    }
    if is_remote_http {
        if let Some(hdr_block) = format_ffmpeg_headers(headers) {
            cmd.args(["-headers", &hdr_block]);
        }
    }
    cmd.args([
        "-ss", &start_s, "-t", &dur_s, "-i", input, "-vn", "-ac", "1", "-ar", "16000", "-f",
        "f32le", "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(SubError::unavailable(
                "FFMPEG_NOT_FOUND",
                format!(
                    "ffmpeg executable not found at '{}'",
                    config.ffmpeg_exe.display()
                ),
                false,
            ));
        }
        Err(err) => {
            return Err(SubError::internal(
                "FFMPEG_SPAWN_FAILED",
                format!("failed to spawn ffmpeg: {err}"),
            ));
        }
    };

    let mut stdout = child.stdout.take().ok_or_else(|| {
        SubError::internal("FFMPEG_PIPE_ERROR", "failed to capture ffmpeg stdout")
    })?;
    let mut stderr = child.stderr.take().ok_or_else(|| {
        SubError::internal("FFMPEG_PIPE_ERROR", "failed to capture ffmpeg stderr")
    })?;

    let io_and_wait = async {
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        let (out_res, err_res) = tokio::join!(
            stdout.read_to_end(&mut out_buf),
            stderr.read_to_end(&mut err_buf)
        );
        out_res?;
        err_res?;
        let status = child.wait().await?;
        Ok::<_, std::io::Error>((status, out_buf, err_buf))
    };

    let (status, out_buf, err_buf) = match tokio::time::timeout(timeout, io_and_wait).await {
        Ok(Ok(res)) => res,
        Ok(Err(err)) => return Err(SubError::Io(err)),
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(SubError::timeout(
                "FFMPEG_TIMEOUT",
                format!(
                    "ffmpeg timed out after {}s extracting PCM window [{start_ms}ms, {}ms)",
                    timeout.as_secs(),
                    start_ms.saturating_add(dur_ms)
                ),
            ));
        }
    };

    if !status.success() {
        let stderr_text = String::from_utf8_lossy(&err_buf).trim().to_string();
        let lower = stderr_text.to_ascii_lowercase();
        if lower.contains("does not contain any stream")
            || lower.contains("matches no streams")
            || lower.contains("stream map")
        {
            return Err(SubError::unprocessable(
                "NO_AUDIO_STREAM",
                if stderr_text.is_empty() {
                    "media source does not contain an audio stream".to_string()
                } else {
                    stderr_text
                },
            ));
        }
        return Err(SubError::unprocessable(
            "FFMPEG_FAILED",
            if stderr_text.is_empty() {
                format!("ffmpeg exited with status {status}")
            } else {
                format!("ffmpeg failed ({status}): {stderr_text}")
            },
        ));
    }

    Ok(decode_f32le_pcm(&out_buf))
}
