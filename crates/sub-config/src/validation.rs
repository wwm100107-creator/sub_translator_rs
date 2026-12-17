use std::path::{Path, PathBuf};

use sub_types::SubError;
use url::Url;

/// Validates an HTTP or HLS (`.m3u8` / media) URL.
///
/// Accepts only `http://` and `https://` URLs with a non-empty host and no
/// control characters. Rejects `file://`, `javascript:`, `data:`, empty strings,
/// and malformed URLs with `SubError::InvalidInput`.
pub fn validate_http_or_hls_url(raw: &str) -> Result<Url, SubError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SubError::invalid_input(
            "EMPTY_URL",
            "URL must not be empty",
        ));
    }

    if trimmed.chars().any(|c| c.is_control()) {
        return Err(SubError::invalid_input(
            "INVALID_URL",
            "URL contains invalid control characters",
        ));
    }

    let parsed = Url::parse(trimmed)
        .map_err(|err| SubError::invalid_input("INVALID_URL", format!("invalid URL: {err}")))?;

    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(SubError::invalid_input(
            "INVALID_URL_SCHEME",
            format!("unsupported URL scheme '{scheme}'; only http and https are allowed"),
        ));
    }

    match parsed.host_str() {
        Some(host) if !host.is_empty() => {}
        _ => {
            return Err(SubError::invalid_input(
                "INVALID_URL_HOST",
                "URL must contain a valid host",
            ));
        }
    }

    Ok(parsed)
}

/// Validates that a local media path exists on disk and points to a regular file.
///
/// Rejects empty paths, URI schemes (`file://`, `http://`, `https://`, `javascript:`, etc.),
/// NUL bytes, missing paths, and directories with `SubError::InvalidInput`.
pub fn validate_local_media_path(raw: &str) -> Result<PathBuf, SubError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SubError::invalid_input(
            "EMPTY_MEDIA_PATH",
            "local media path must not be empty",
        ));
    }

    if trimmed.contains('\0') {
        return Err(SubError::invalid_input(
            "INVALID_MEDIA_PATH",
            "local media path contains a NUL byte",
        ));
    }

    let lower = trimmed.to_ascii_lowercase();
    for forbidden_prefix in [
        "file://",
        "http://",
        "https://",
        "javascript:",
        "data:",
        "blob:",
    ] {
        if lower.starts_with(forbidden_prefix) {
            return Err(SubError::invalid_input(
                "INVALID_MEDIA_PATH",
                format!(
                    "expected a local filesystem path, got URI starting with '{forbidden_prefix}'"
                ),
            ));
        }
    }

    let path = PathBuf::from(trimmed);
    if !path.exists() {
        return Err(SubError::invalid_input(
            "MEDIA_PATH_NOT_FOUND",
            format!("local media file does not exist: {}", path.display()),
        ));
    }

    if !path.is_file() {
        return Err(SubError::invalid_input(
            "MEDIA_PATH_NOT_A_FILE",
            format!("local media path is not a regular file: {}", path.display()),
        ));
    }

    Ok(canonicalize_clean(&path))
}

/// Validates a TCP bind port (1..=65535).
pub fn validate_port(port: u16) -> Result<u16, SubError> {
    if port == 0 {
        return Err(SubError::invalid_input(
            "INVALID_PORT",
            "port must be between 1 and 65535",
        ));
    }
    Ok(port)
}

/// Validates a server bind host string.
pub fn validate_host(host: &str) -> Result<String, SubError> {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(SubError::invalid_input(
            "INVALID_HOST",
            "bind host must be a non-empty hostname or IP address",
        ));
    }
    Ok(trimmed.to_string())
}

/// Canonicalizes a path and strips the Windows `\\?\` verbatim prefix for standard drive paths.
pub fn canonicalize_clean(path: &Path) -> PathBuf {
    match std::fs::canonicalize(path) {
        Ok(canon) => strip_windows_verbatim_prefix(canon),
        Err(_) => path.to_path_buf(),
    }
}

fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\") {
                // Only strip for standard drive letter paths like `C:\...`, keep UNC `\\?\UNC\...` intact.
                let bytes = rest.as_bytes();
                if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                    return PathBuf::from(rest);
                }
            }
        }
    }
    path
}
