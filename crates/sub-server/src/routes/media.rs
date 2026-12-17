use std::collections::BTreeMap;
use std::io::SeekFrom;
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::extract::multipart::MultipartRejection;
use axum::extract::{Multipart, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use sub_config::{validate_http_or_hls_url, validate_local_media_path};
use sub_media::{
    canonicalize_url, compute_file_media_id_async, compute_url_media_id,
    fetch_and_resolve_hls_with_headers, parse_http_range, probe_media, probe_media_with_headers,
    sanitize_http_headers, StreamingMediaHasher, DEFAULT_HLS_FETCH_TIMEOUT,
};
use sub_types::{MediaInfo, MediaRegisterRequest, MediaSourceType, SubError};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, BufWriter};
use tokio_util::io::ReaderStream;
use tracing::warn;
use uuid::Uuid;

use crate::error::{ApiError, JsonBody, PathParam};
use crate::state::AppState;

const STREAM_CHUNK_BYTES: usize = 64 * 1024;

struct TempUploadGuard {
    path: Option<PathBuf>,
}

impl TempUploadGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempUploadGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// `POST /api/v1/media/register`
pub async fn register_media(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<MediaRegisterRequest>,
) -> Result<Json<MediaInfo>, ApiError> {
    let custom_title = req
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let clean_headers = sanitize_http_headers(&req.http_headers);

    let info = match req.source_type {
        MediaSourceType::LocalPath => {
            let path = validate_local_media_path(&req.path_or_url)?;
            let media_id = compute_file_media_id_async(&path).await?;
            let path_str = path.to_string_lossy().into_owned();
            let duration_ms = match probe_media(&state.config, &path_str).await {
                Ok(probe) => probe.duration_ms,
                Err(err) => {
                    warn!(path = %path_str, error = %err, "ffprobe failed during local_path register; continuing with duration_ms=None");
                    None
                }
            };
            let title = custom_title.or_else(|| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .map(ToString::to_string)
            });

            MediaInfo {
                media_id: media_id.clone(),
                source_type: MediaSourceType::LocalPath,
                source_uri: path_str,
                title,
                duration_ms,
                stream_url: format!("/api/v1/media/{media_id}/stream"),
                is_hls: false,
            }
        }
        MediaSourceType::HlsUrl => {
            let parsed = validate_http_or_hls_url(&req.path_or_url)?;
            let canonical = canonicalize_url(parsed.as_str());
            let media_id = compute_url_media_id(&canonical);
            let duration_ms = probe_url_duration(&state, &canonical, &clean_headers, true).await;
            let title = custom_title.or_else(|| title_from_url(&parsed));

            MediaInfo {
                media_id,
                source_type: MediaSourceType::HlsUrl,
                source_uri: canonical.clone(),
                title,
                duration_ms,
                stream_url: canonical,
                is_hls: true,
            }
        }
        MediaSourceType::HttpUrl => {
            let parsed = validate_http_or_hls_url(&req.path_or_url)?;
            let canonical = canonicalize_url(parsed.as_str());
            let media_id = compute_url_media_id(&canonical);
            let is_hls = parsed.path().to_ascii_lowercase().ends_with(".m3u8");
            let duration_ms = probe_url_duration(&state, &canonical, &clean_headers, is_hls).await;
            let title = custom_title.or_else(|| title_from_url(&parsed));

            MediaInfo {
                media_id,
                source_type: MediaSourceType::HttpUrl,
                source_uri: canonical.clone(),
                title,
                duration_ms,
                stream_url: canonical,
                is_hls,
            }
        }
        MediaSourceType::Upload => {
            return Err(ApiError(SubError::invalid_input(
                "INVALID_SOURCE_TYPE",
                "use POST /api/v1/media/upload for multipart file uploads",
            )));
        }
    };

    state.cache.upsert_media_async(info.clone()).await?;
    if !clean_headers.is_empty() {
        state
            .cache
            .upsert_media_headers_async(info.media_id.clone(), clean_headers)
            .await?;
    }
    Ok(Json(info))
}

async fn probe_url_duration(
    state: &AppState,
    canonical_url: &str,
    headers: &BTreeMap<String, String>,
    is_hls: bool,
) -> Option<u64> {
    if is_hls {
        if let Ok(resolved) =
            fetch_and_resolve_hls_with_headers(canonical_url, headers, DEFAULT_HLS_FETCH_TIMEOUT)
                .await
        {
            if resolved.media.total_duration_ms.is_some() {
                return resolved.media.total_duration_ms;
            }
        }
    }
    if let Ok(probe) = probe_media_with_headers(
        &state.config,
        canonical_url,
        headers,
        DEFAULT_HLS_FETCH_TIMEOUT,
    )
    .await
    {
        if probe.duration_ms.is_some() {
            return probe.duration_ms;
        }
    }
    None
}

fn title_from_url(url: &url::Url) -> Option<String> {
    url.path_segments()
        .and_then(|mut segs| segs.next_back())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

/// `POST /api/v1/media/upload`
pub async fn upload_media(
    State(state): State<AppState>,
    multipart_res: Result<Multipart, MultipartRejection>,
) -> Result<Json<MediaInfo>, ApiError> {
    let mut multipart = multipart_res.map_err(|rej| {
        if rej.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError(SubError::PayloadTooLarge {
                message: rej.body_text(),
            })
        } else {
            ApiError(SubError::invalid_input(
                "INVALID_MULTIPART",
                rej.body_text(),
            ))
        }
    })?;

    tokio::fs::create_dir_all(&state.config.tmp_dir)
        .await
        .map_err(SubError::Io)?;
    tokio::fs::create_dir_all(&state.config.uploads_dir)
        .await
        .map_err(SubError::Io)?;

    let mut uploaded: Option<(PathBuf, String, Option<String>)> = None;
    let mut explicit_title: Option<String> = None;

    loop {
        let next_field = multipart.next_field().await.map_err(|err| {
            if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
                ApiError(SubError::PayloadTooLarge {
                    message: err.body_text(),
                })
            } else {
                ApiError(SubError::invalid_input(
                    "MULTIPART_READ_ERROR",
                    err.body_text(),
                ))
            }
        })?;

        let Some(mut field) = next_field else {
            break;
        };

        let field_name = field.name().unwrap_or_default().to_string();
        if field_name == "title" {
            let text = field.text().await.map_err(|err| {
                ApiError(SubError::invalid_input(
                    "MULTIPART_READ_ERROR",
                    err.body_text(),
                ))
            })?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                explicit_title = Some(trimmed.to_string());
            }
            continue;
        }

        if field_name != "file" || uploaded.is_some() {
            continue;
        }

        let file_name = field.file_name().map(ToString::to_string);
        let ext = sanitize_extension(file_name.as_deref());
        let temp_path = state
            .config
            .tmp_dir
            .join(format!("upload_{}.part", Uuid::new_v4()));
        let mut guard = TempUploadGuard::new(temp_path.clone());

        let file = tokio::fs::File::create(&temp_path)
            .await
            .map_err(SubError::Io)?;
        let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, file);
        let mut hasher = StreamingMediaHasher::new();
        let mut total_bytes: u64 = 0;

        while let Some(chunk) = field.chunk().await.map_err(|err| {
            if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
                ApiError(SubError::PayloadTooLarge {
                    message: err.body_text(),
                })
            } else {
                ApiError(SubError::invalid_input(
                    "MULTIPART_CHUNK_ERROR",
                    err.body_text(),
                ))
            }
        })? {
            if chunk.is_empty() {
                continue;
            }
            total_bytes = total_bytes.saturating_add(chunk.len() as u64);
            hasher.update(&chunk);
            writer.write_all(&chunk).await.map_err(SubError::Io)?;
        }

        writer.flush().await.map_err(SubError::Io)?;
        drop(writer);

        if total_bytes == 0 {
            return Err(ApiError(SubError::invalid_input(
                "EMPTY_UPLOAD_FILE",
                "uploaded file must not be empty",
            )));
        }

        let media_id = hasher.finalize();
        let dest_path = state.config.uploads_dir.join(format!("{media_id}.{ext}"));

        let already_exists = match tokio::fs::metadata(&dest_path).await {
            Ok(meta) => meta.is_file() && meta.len() == total_bytes,
            Err(_) => false,
        };

        if !already_exists {
            if let Err(_rename_err) = tokio::fs::rename(&temp_path, &dest_path).await {
                tokio::fs::copy(&temp_path, &dest_path)
                    .await
                    .map_err(SubError::Io)?;
                let _ = tokio::fs::remove_file(&temp_path).await;
            }
        } else {
            let _ = tokio::fs::remove_file(&temp_path).await;
        }
        guard.disarm();

        let fallback_title = file_name
            .as_deref()
            .and_then(|n| Path::new(n).file_name().and_then(|s| s.to_str()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        uploaded = Some((dest_path, media_id, fallback_title));
    }

    let Some((dest_path, media_id, fallback_title)) = uploaded else {
        return Err(ApiError(SubError::invalid_input(
            "MISSING_FILE_FIELD",
            "multipart upload requires a non-empty 'file' field",
        )));
    };

    let dest_str = dest_path.to_string_lossy().into_owned();
    let duration_ms = match probe_media(&state.config, &dest_str).await {
        Ok(probe) => probe.duration_ms,
        Err(err) => {
            warn!(path = %dest_str, error = %err, "ffprobe failed on uploaded media; continuing with duration_ms=None");
            None
        }
    };

    let info = MediaInfo {
        media_id: media_id.clone(),
        source_type: MediaSourceType::Upload,
        source_uri: dest_str,
        title: explicit_title.or(fallback_title),
        duration_ms,
        stream_url: format!("/api/v1/media/{media_id}/stream"),
        is_hls: false,
    };

    state.cache.upsert_media_async(info.clone()).await?;
    Ok(Json(info))
}

fn sanitize_extension(file_name: Option<&str>) -> String {
    file_name
        .and_then(|name| Path::new(name).extension().and_then(|e| e.to_str()))
        .map(|ext| ext.trim().to_ascii_lowercase())
        .filter(|ext| {
            !ext.is_empty() && ext.len() <= 12 && ext.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .unwrap_or_else(|| "bin".to_string())
}

fn infer_mime_type(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("mp4") | Some("m4v") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        Some("mov") => "video/quicktime",
        Some("ts") => "video/mp2t",
        Some("avi") => "video/x-msvideo",
        Some("m4a") => "audio/mp4",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("ogg") => "audio/ogg",
        _ => "application/octet-stream",
    }
}

/// `GET /api/v1/media/{media_id}/stream`
pub async fn stream_media(
    State(state): State<AppState>,
    PathParam(media_id): PathParam<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let media_id = media_id.trim().to_string();
    if media_id.is_empty() {
        return Err(ApiError(SubError::invalid_input(
            "INVALID_MEDIA_ID",
            "media_id must not be empty",
        )));
    }

    let media = state
        .cache
        .get_media_async(media_id.clone())
        .await?
        .ok_or_else(|| {
            SubError::not_found(
                "MEDIA_NOT_FOUND",
                format!("media_id '{media_id}' is not registered"),
            )
        })?;

    match media.source_type {
        MediaSourceType::LocalPath | MediaSourceType::Upload => {}
        MediaSourceType::HlsUrl | MediaSourceType::HttpUrl => {
            return Err(ApiError(SubError::invalid_input(
                "MEDIA_NOT_LOCAL",
                "remote HLS/HTTP media is streamed directly from its stream_url",
            )));
        }
    }

    let file_path = PathBuf::from(&media.source_uri);
    let mut file = match tokio::fs::File::open(&file_path).await {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(ApiError(SubError::not_found(
                "MEDIA_FILE_NOT_FOUND",
                format!("media file not found on disk: {}", file_path.display()),
            )));
        }
        Err(err) => return Err(ApiError(SubError::Io(err))),
    };

    let meta = file.metadata().await.map_err(SubError::Io)?;
    if !meta.is_file() {
        return Err(ApiError(SubError::not_found(
            "MEDIA_FILE_NOT_FOUND",
            format!("media path is not a regular file: {}", file_path.display()),
        )));
    }

    let total_len = meta.len();
    let mime = infer_mime_type(&file_path);

    let range_header = match headers.get(header::RANGE) {
        Some(val) => Some(val.to_str().map_err(|_| {
            ApiError(SubError::RangeNotSatisfiable {
                message: "non-ASCII Range header".to_string(),
            })
        })?),
        None => None,
    };

    let parsed_range = match parse_http_range(range_header, total_len) {
        Ok(r) => r,
        Err(err) => {
            let (_code, env) = err.to_http_status_and_envelope();
            let mut resp = (StatusCode::RANGE_NOT_SATISFIABLE, Json(env)).into_response();
            if let Ok(cr) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, cr);
            }
            return Ok(resp);
        }
    };

    match parsed_range {
        None => {
            let stream = ReaderStream::with_capacity(file, STREAM_CHUNK_BYTES);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::OK;
            let h = resp.headers_mut();
            h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            if let Ok(cl) = HeaderValue::from_str(&total_len.to_string()) {
                h.insert(header::CONTENT_LENGTH, cl);
            }
            Ok(resp)
        }
        Some((start, end)) => {
            file.seek(SeekFrom::Start(start))
                .await
                .map_err(SubError::Io)?;
            let slice_len = end - start + 1;
            let limited = file.take(slice_len);
            let stream = ReaderStream::with_capacity(limited, STREAM_CHUNK_BYTES);

            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            let h = resp.headers_mut();
            h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            if let Ok(cr) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total_len}")) {
                h.insert(header::CONTENT_RANGE, cr);
            }
            if let Ok(cl) = HeaderValue::from_str(&slice_len.to_string()) {
                h.insert(header::CONTENT_LENGTH, cl);
            }
            Ok(resp)
        }
    }
}
