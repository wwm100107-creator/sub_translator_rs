use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sub_config::AppConfig;
use sub_types::SubError;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::hls::format_ffmpeg_headers;

pub const DEFAULT_FFPROBE_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaProbeResult {
    /// Total duration in milliseconds, or `None` when unknown, live/unbounded, or `0`.
    pub duration_ms: Option<u64>,
    pub has_audio: bool,
    pub audio_streams: usize,
    pub container_format: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    format: Option<FfprobeFormat>,
    #[serde(default)]
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    format_name: Option<String>,
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    duration: Option<String>,
}

fn is_http_or_https(source: &str) -> bool {
    let lower = source.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn parse_duration_ms(raw: Option<&str>) -> Option<u64> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("N/A") {
        return None;
    }
    let secs: f64 = trimmed.parse().ok()?;
    if !secs.is_finite() || secs <= 0.0 {
        return None;
    }
    let ms = (secs * 1000.0).round();
    if !ms.is_finite() || ms <= 0.0 {
        return None;
    }
    Some(ms as u64)
}

/// Parses raw JSON output from `ffprobe -show_entries format=format_name,duration:stream=codec_type,duration -of json`.
pub fn parse_ffprobe_json(raw_json: &str) -> Result<MediaProbeResult, SubError> {
    let parsed: FfprobeOutput = serde_json::from_str(raw_json).map_err(|err| {
        SubError::internal(
            "FFPROBE_PARSE_ERROR",
            format!("failed to parse ffprobe JSON output: {err}"),
        )
    })?;

    let container_format = parsed
        .format
        .as_ref()
        .and_then(|f| f.format_name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let format_duration_ms = parsed
        .format
        .as_ref()
        .and_then(|f| parse_duration_ms(f.duration.as_deref()));

    let mut audio_streams = 0usize;
    let mut max_audio_duration_ms: Option<u64> = None;

    for stream in &parsed.streams {
        if stream
            .codec_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("audio"))
        {
            audio_streams += 1;
            if let Some(d) = parse_duration_ms(stream.duration.as_deref()) {
                max_audio_duration_ms = Some(max_audio_duration_ms.map_or(d, |cur| cur.max(d)));
            }
        }
    }

    let duration_ms = format_duration_ms.or(max_audio_duration_ms);

    Ok(MediaProbeResult {
        duration_ms,
        has_audio: audio_streams > 0,
        audio_streams,
        container_format,
    })
}

/// Probes a local media path or HTTP/HLS URL using `ffprobe` with the default 15s timeout.
pub async fn probe_media(config: &AppConfig, source: &str) -> Result<MediaProbeResult, SubError> {
    probe_media_with_timeout(config, source, DEFAULT_FFPROBE_TIMEOUT).await
}

/// Probes a local media path or HTTP/HLS URL using `ffprobe` with an explicit timeout.
pub async fn probe_media_with_timeout(
    config: &AppConfig,
    source: &str,
    timeout: Duration,
) -> Result<MediaProbeResult, SubError> {
    probe_media_with_headers(config, source, &BTreeMap::new(), timeout).await
}

/// Probes a local media path or HTTP/HLS URL with optional HTTP playback headers
/// (`Referer`, `Origin`, `User-Agent`) and permissive HLS segment extensions.
pub async fn probe_media_with_headers(
    config: &AppConfig,
    source: &str,
    headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<MediaProbeResult, SubError> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(SubError::invalid_input(
            "EMPTY_MEDIA_SOURCE",
            "media source must not be empty",
        ));
    }

    let remote_http = is_http_or_https(trimmed);
    if !remote_http {
        let local_path = Path::new(trimmed);
        if !local_path.exists() {
            return Err(SubError::not_found(
                "MEDIA_FILE_NOT_FOUND",
                format!("media file not found: {}", local_path.display()),
            ));
        }
        if !local_path.is_file() {
            return Err(SubError::invalid_input(
                "MEDIA_PATH_NOT_A_FILE",
                format!("media path is not a regular file: {}", local_path.display()),
            ));
        }
    }

    let mut cmd = Command::new(&config.ffprobe_exe);
    cmd.args(["-v", "error"]);
    if remote_http {
        cmd.args(["-allowed_extensions", "ALL", "-extension_picky", "0"]);
        if let Some(hdr_block) = format_ffmpeg_headers(headers) {
            cmd.args(["-headers", &hdr_block]);
        }
    }
    cmd.args([
        "-show_entries",
        "format=format_name,duration:stream=codec_type,duration",
        "-of",
        "json",
        trimmed,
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
                "FFPROBE_NOT_FOUND",
                format!(
                    "ffprobe executable not found at '{}'",
                    config.ffprobe_exe.display()
                ),
                false,
            ));
        }
        Err(err) => {
            return Err(SubError::internal(
                "FFPROBE_SPAWN_FAILED",
                format!("failed to spawn ffprobe: {err}"),
            ));
        }
    };

    let mut stdout = child.stdout.take().ok_or_else(|| {
        SubError::internal("FFPROBE_PIPE_ERROR", "failed to capture ffprobe stdout")
    })?;
    let mut stderr = child.stderr.take().ok_or_else(|| {
        SubError::internal("FFPROBE_PIPE_ERROR", "failed to capture ffprobe stderr")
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
                "FFPROBE_TIMEOUT",
                format!(
                    "ffprobe timed out after {}s while probing '{}'",
                    timeout.as_secs(),
                    trimmed
                ),
            ));
        }
    };

    if !status.success() {
        let stderr_text = String::from_utf8_lossy(&err_buf).trim().to_string();
        let msg = if stderr_text.is_empty() {
            format!("ffprobe exited with status {status}")
        } else {
            format!("ffprobe failed ({status}): {stderr_text}")
        };
        return Err(SubError::unprocessable("FFPROBE_FAILED", msg));
    }

    let stdout_text = String::from_utf8_lossy(&out_buf);
    parse_ffprobe_json(&stdout_text)
}
