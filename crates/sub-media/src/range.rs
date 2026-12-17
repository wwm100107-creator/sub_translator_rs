use sub_types::SubError;

/// Parses an HTTP `Range` request header for a resource of `total_len` bytes.
///
/// Returns:
/// - `Ok(None)` when `header` is `None` (caller should serve `200 OK` full content).
/// - `Ok(Some((start, end)))` with **inclusive** byte indices `[start, end]`
///   (`0 <= start <= end < total_len`) for `206 Partial Content`.
/// - `Err(SubError::RangeNotSatisfiable)` (HTTP 416) when the header is malformed,
///   uses an unsupported unit, or specifies an out-of-bounds / inverted range.
pub fn parse_http_range(
    header: Option<&str>,
    total_len: u64,
) -> Result<Option<(u64, u64)>, SubError> {
    let Some(raw) = header else {
        return Ok(None);
    };

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SubError::RangeNotSatisfiable {
            message: "empty Range header".to_string(),
        });
    }

    if total_len == 0 {
        return Err(SubError::RangeNotSatisfiable {
            message: "cannot satisfy byte range on empty media resource".to_string(),
        });
    }

    let Some(prefix) = trimmed.get(..6) else {
        return Err(SubError::RangeNotSatisfiable {
            message: format!("invalid Range header: '{trimmed}'"),
        });
    };
    if !prefix.eq_ignore_ascii_case("bytes=") {
        return Err(SubError::RangeNotSatisfiable {
            message: format!("unsupported Range unit in '{trimmed}'; expected 'bytes='"),
        });
    }

    let spec = trimmed[6..].trim();
    if spec.is_empty() || spec.contains(',') {
        return Err(SubError::RangeNotSatisfiable {
            message: format!("unsupported or multi-part byte range spec: '{spec}'"),
        });
    }

    let Some((start_raw, end_raw)) = spec.split_once('-') else {
        return Err(SubError::RangeNotSatisfiable {
            message: format!("missing '-' in Range spec: '{spec}'"),
        });
    };

    let start_str = start_raw.trim();
    let end_str = end_raw.trim();

    if start_str.is_empty() && end_str.is_empty() {
        return Err(SubError::RangeNotSatisfiable {
            message: "empty byte range bounds".to_string(),
        });
    }

    // Suffix-byte-range: `bytes=-<suffix_len>`
    if start_str.is_empty() {
        let suffix_len = end_str
            .parse::<u64>()
            .map_err(|_| SubError::RangeNotSatisfiable {
                message: format!("invalid suffix byte range length: '{end_str}'"),
            })?;
        if suffix_len == 0 {
            return Err(SubError::RangeNotSatisfiable {
                message: "suffix byte range length must be greater than 0".to_string(),
            });
        }
        let start = total_len.saturating_sub(suffix_len);
        let end = total_len - 1;
        return Ok(Some((start, end)));
    }

    let start = start_str
        .parse::<u64>()
        .map_err(|_| SubError::RangeNotSatisfiable {
            message: format!("invalid Range start offset: '{start_str}'"),
        })?;

    if start >= total_len {
        return Err(SubError::RangeNotSatisfiable {
            message: format!(
                "requested Range start {start} is out of bounds for length {total_len}"
            ),
        });
    }

    // Open-ended range: `bytes=<start>-`
    if end_str.is_empty() {
        return Ok(Some((start, total_len - 1)));
    }

    // Explicit range: `bytes=<start>-<end>`
    let requested_end = end_str
        .parse::<u64>()
        .map_err(|_| SubError::RangeNotSatisfiable {
            message: format!("invalid Range end offset: '{end_str}'"),
        })?;

    if start > requested_end {
        return Err(SubError::RangeNotSatisfiable {
            message: format!("inverted byte range {start}-{requested_end}"),
        });
    }

    let clamped_end = requested_end.min(total_len - 1);
    Ok(Some((start, clamped_end)))
}
