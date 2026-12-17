use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::process::Stdio;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use sub_types::SubError;
use tokio::process::Command;
use url::Url;

pub const DEFAULT_HLS_FETCH_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlaylistKind {
    Master,
    Media,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HlsVariant {
    pub uri: String,
    pub bandwidth: u64,
    pub average_bandwidth: Option<u64>,
    pub codecs: Option<String>,
    pub resolution: Option<String>,
    pub audio_group: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HlsAudioRendition {
    pub group_id: String,
    pub name: String,
    pub language: Option<String>,
    pub uri: Option<String>,
    pub is_default: bool,
    pub autoselect: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MasterPlaylist {
    pub base_url: String,
    pub variants: Vec<HlsVariant>,
    pub audio_renditions: Vec<HlsAudioRendition>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HlsByteRange {
    pub length: u64,
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HlsMapSegment {
    pub uri: String,
    pub byte_range: Option<HlsByteRange>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HlsSegment {
    pub sequence: u64,
    pub uri: String,
    pub duration_ms: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub byte_range: Option<HlsByteRange>,
    pub map: Option<HlsMapSegment>,
    pub key_line: Option<String>,
    pub discontinuity: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaPlaylist {
    pub base_url: String,
    pub target_duration_secs: Option<u64>,
    pub media_sequence: u64,
    pub version: Option<u32>,
    pub has_endlist: bool,
    /// `Some(total_ms)` when `#EXT-X-ENDLIST` is present and duration > 0; `None` for live/unbounded.
    pub total_duration_ms: Option<u64>,
    pub segments: Vec<HlsSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowedPlaylist {
    pub playlist_m3u8: String,
    /// Start timestamp in the source media timeline of the first segment in the slice.
    pub window_origin_ms: u64,
    /// Offset from `window_origin_ms` to `requested_start_ms` (`requested_start_ms - window_origin_ms`).
    pub relative_offset_ms: u64,
    pub requested_duration_ms: u64,
    pub segment_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedHlsMedia {
    pub master: Option<MasterPlaylist>,
    pub media_url: String,
    pub media: MediaPlaylist,
}

impl MasterPlaylist {
    /// Selects the best valid variant, preferring variants with audio support
    /// (explicit audio codec or `#EXT-X-MEDIA` audio group) and highest bandwidth.
    pub fn select_best_variant(&self) -> Option<&HlsVariant> {
        self.variants.iter().max_by_key(|variant| {
            let audio_score = self.variant_audio_score(variant);
            let bw = variant
                .bandwidth
                .max(variant.average_bandwidth.unwrap_or(0));
            (audio_score, bw)
        })
    }

    /// Selects the matching alternate audio rendition for a given variant (if `#EXT-X-MEDIA:TYPE=AUDIO`
    /// with a `URI` is attached to its `AUDIO` group).
    pub fn select_audio_rendition_for(&self, variant: &HlsVariant) -> Option<&HlsAudioRendition> {
        let group_id = variant.audio_group.as_deref()?;
        self.audio_renditions
            .iter()
            .filter(|r| r.group_id == group_id && r.uri.is_some())
            .max_by_key(|r| (r.is_default, r.autoselect))
    }

    /// Selects the optimal media playlist URL for audio extraction:
    /// prefers a demuxed audio-only `#EXT-X-MEDIA:TYPE=AUDIO` URI if present,
    /// otherwise the best variant stream URI.
    pub fn select_audio_playlist_url(&self) -> Option<String> {
        let variant = self.select_best_variant()?;
        if let Some(rendition) = self.select_audio_rendition_for(variant) {
            if let Some(uri) = &rendition.uri {
                return Some(uri.clone());
            }
        }
        Some(variant.uri.clone())
    }

    /// Selects the fastest media playlist URL for audio-only extraction:
    /// prefers a demuxed audio-only `#EXT-X-MEDIA:TYPE=AUDIO` URI if present,
    /// otherwise the lowest-bandwidth variant that carries audio (e.g. 360p instead of 1080p)
    /// to minimize download time for 3-minute lookahead without losing audio quality.
    pub fn select_audio_extraction_playlist_url(&self) -> Option<String> {
        if let Some(best) = self.select_best_variant() {
            if let Some(rendition) = self.select_audio_rendition_for(best) {
                if let Some(uri) = &rendition.uri {
                    return Some(uri.clone());
                }
            }
        }
        let best_audio_score = self
            .variants
            .iter()
            .map(|v| self.variant_audio_score(v))
            .max()?;
        let chosen = self
            .variants
            .iter()
            .filter(|v| self.variant_audio_score(v) == best_audio_score)
            .min_by_key(|v| {
                let bw = v.bandwidth.max(v.average_bandwidth.unwrap_or(0));
                if bw == 0 {
                    u64::MAX
                } else {
                    bw
                }
            })?;
        Some(chosen.uri.clone())
    }

    fn variant_audio_score(&self, variant: &HlsVariant) -> u8 {
        if let Some(group_id) = &variant.audio_group {
            if self
                .audio_renditions
                .iter()
                .any(|r| &r.group_id == group_id)
            {
                return 2;
            }
        }
        match variant.codecs.as_deref() {
            Some(codecs) => {
                if codecs_contain_audio(codecs) {
                    2
                } else {
                    0
                }
            }
            // No CODECS attribute -> commonly muxed MPEG-TS with audio
            None => 1,
        }
    }
}

fn codecs_contain_audio(codecs: &str) -> bool {
    codecs.split(',').any(|raw| {
        let c = raw.trim().to_ascii_lowercase();
        c.starts_with("mp4a")
            || c.starts_with("ac-3")
            || c.starts_with("ec-3")
            || c.starts_with("opus")
            || c.starts_with("vorbis")
            || c.starts_with("flac")
            || c.starts_with("alac")
            || c.starts_with("mp3")
            || c.contains("aac")
    })
}

fn parse_base_url(base_url: &str) -> Result<Url, SubError> {
    Url::parse(base_url.trim()).map_err(|err| {
        SubError::invalid_input(
            "INVALID_HLS_BASE_URL",
            format!("invalid HLS base URL '{base_url}': {err}"),
        )
    })
}

fn resolve_uri(base: &Url, raw_uri: &str) -> Result<String, SubError> {
    let trimmed = raw_uri.trim();
    if trimmed.is_empty() {
        return Err(SubError::unprocessable(
            "MALFORMED_M3U8",
            "HLS playlist contains empty URI",
        ));
    }
    base.join(trimmed).map(|u| u.to_string()).map_err(|err| {
        SubError::unprocessable(
            "INVALID_HLS_URI",
            format!("failed to resolve HLS URI '{trimmed}' against '{base}': {err}"),
        )
    })
}

fn strip_bom_and_validate_header(content: &str) -> Result<&str, SubError> {
    let stripped = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut non_empty_lines = stripped.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(first) = non_empty_lines.next() else {
        return Err(SubError::unprocessable(
            "EMPTY_M3U8",
            "HLS playlist is empty",
        ));
    };
    if !first.starts_with("#EXTM3U") {
        return Err(SubError::unprocessable(
            "INVALID_M3U8",
            "HLS playlist missing #EXTM3U header",
        ));
    }
    Ok(stripped)
}

/// Parses an HLS attribute list like `BANDWIDTH=1200000,CODECS="avc1.4d401f,mp4a.40.2",AUDIO="aac"`.
fn parse_attribute_list(input: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let len = bytes.len();

    while i < len {
        while i < len && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
            i += 1;
        }
        if i >= len {
            break;
        }

        let key_start = i;
        while i < len && bytes[i] != b'=' && bytes[i] != b',' {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            // Skip malformed token without '='
            while i < len && bytes[i] != b',' {
                i += 1;
            }
            continue;
        }
        let key = input[key_start..i].trim().to_ascii_uppercase();
        i += 1; // skip '='

        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }

        let value = if i < len && bytes[i] == b'"' {
            i += 1; // skip opening quote
            let val_start = i;
            while i < len && bytes[i] != b'"' {
                i += 1;
            }
            let val = input[val_start..i].to_string();
            if i < len && bytes[i] == b'"' {
                i += 1;
            }
            while i < len && bytes[i] != b',' {
                i += 1;
            }
            val
        } else {
            let val_start = i;
            while i < len && bytes[i] != b',' {
                i += 1;
            }
            input[val_start..i].trim().to_string()
        };

        if !key.is_empty() {
            pairs.push((key, value));
        }
    }

    pairs
}

fn find_attr<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn parse_byte_range_spec(spec: &str, default_offset: u64) -> Result<HlsByteRange, SubError> {
    let trimmed = spec.trim();
    if let Some((len_str, off_str)) = trimmed.split_once('@') {
        let length = len_str.trim().parse::<u64>().map_err(|_| {
            SubError::unprocessable(
                "MALFORMED_M3U8",
                format!("invalid EXT-X-BYTERANGE length: '{trimmed}'"),
            )
        })?;
        let offset = off_str.trim().parse::<u64>().map_err(|_| {
            SubError::unprocessable(
                "MALFORMED_M3U8",
                format!("invalid EXT-X-BYTERANGE offset: '{trimmed}'"),
            )
        })?;
        Ok(HlsByteRange { length, offset })
    } else {
        let length = trimmed.parse::<u64>().map_err(|_| {
            SubError::unprocessable(
                "MALFORMED_M3U8",
                format!("invalid EXT-X-BYTERANGE length: '{trimmed}'"),
            )
        })?;
        Ok(HlsByteRange {
            length,
            offset: default_offset,
        })
    }
}

/// Detects whether a `.m3u8` document is a Master playlist or a Media playlist.
pub fn parse_playlist_kind(content: &str) -> Result<PlaylistKind, SubError> {
    let clean = strip_bom_and_validate_header(content)?;
    let mut has_stream_inf = false;
    let mut has_extinf = false;

    for raw_line in clean.lines() {
        let line = raw_line.trim();
        if line.starts_with("#EXT-X-STREAM-INF:") || line.starts_with("#EXT-X-I-FRAME-STREAM-INF:")
        {
            has_stream_inf = true;
        } else if line.starts_with("#EXTINF:") {
            has_extinf = true;
        }
    }

    if has_stream_inf {
        Ok(PlaylistKind::Master)
    } else if has_extinf {
        Ok(PlaylistKind::Media)
    } else {
        Err(SubError::unprocessable(
            "MALFORMED_M3U8",
            "HLS playlist contains neither #EXT-X-STREAM-INF nor #EXTINF entries",
        ))
    }
}

/// Parses an HLS Master playlist (`#EXT-X-STREAM-INF`, `#EXT-X-MEDIA`) and resolves
/// relative URIs against `base_url`.
pub fn parse_master_playlist(content: &str, base_url: &str) -> Result<MasterPlaylist, SubError> {
    let base = parse_base_url(base_url)?;
    let clean = strip_bom_and_validate_header(content)?;

    let mut variants = Vec::new();
    let mut audio_renditions = Vec::new();
    let mut pending_stream_inf: Option<Vec<(String, String)>> = None;

    for raw_line in clean.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-MEDIA:") {
            if pending_stream_inf.is_some() {
                return Err(SubError::unprocessable(
                    "MALFORMED_M3U8",
                    "#EXT-X-STREAM-INF missing variant URI before #EXT-X-MEDIA",
                ));
            }
            let attrs = parse_attribute_list(rest);
            if find_attr(&attrs, "TYPE").is_some_and(|t| t.eq_ignore_ascii_case("AUDIO")) {
                let group_id = find_attr(&attrs, "GROUP-ID")
                    .unwrap_or_default()
                    .to_string();
                let name = find_attr(&attrs, "NAME").unwrap_or_default().to_string();
                if group_id.is_empty() || name.is_empty() {
                    return Err(SubError::unprocessable(
                        "MALFORMED_M3U8",
                        "#EXT-X-MEDIA:TYPE=AUDIO missing GROUP-ID or NAME",
                    ));
                }
                let uri = match find_attr(&attrs, "URI") {
                    Some(u) if !u.trim().is_empty() => Some(resolve_uri(&base, u)?),
                    _ => None,
                };
                audio_renditions.push(HlsAudioRendition {
                    group_id,
                    name,
                    language: find_attr(&attrs, "LANGUAGE").map(ToString::to_string),
                    uri,
                    is_default: find_attr(&attrs, "DEFAULT")
                        .is_some_and(|v| v.eq_ignore_ascii_case("YES")),
                    autoselect: find_attr(&attrs, "AUTOSELECT")
                        .is_some_and(|v| v.eq_ignore_ascii_case("YES")),
                });
            }
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-STREAM-INF:") {
            if pending_stream_inf.is_some() {
                return Err(SubError::unprocessable(
                    "MALFORMED_M3U8",
                    "consecutive #EXT-X-STREAM-INF without variant URI",
                ));
            }
            pending_stream_inf = Some(parse_attribute_list(rest));
            continue;
        }

        if line.starts_with('#') {
            if pending_stream_inf.is_some() && line.starts_with("#EXT") {
                return Err(SubError::unprocessable(
                    "MALFORMED_M3U8",
                    "#EXT-X-STREAM-INF not followed by variant URI",
                ));
            }
            continue;
        }

        if let Some(attrs) = pending_stream_inf.take() {
            let bandwidth = find_attr(&attrs, "BANDWIDTH")
                .ok_or_else(|| {
                    SubError::unprocessable(
                        "MALFORMED_M3U8",
                        "#EXT-X-STREAM-INF missing required BANDWIDTH attribute",
                    )
                })?
                .parse::<u64>()
                .map_err(|_| {
                    SubError::unprocessable(
                        "MALFORMED_M3U8",
                        "#EXT-X-STREAM-INF has invalid BANDWIDTH",
                    )
                })?;

            let average_bandwidth =
                find_attr(&attrs, "AVERAGE-BANDWIDTH").and_then(|v| v.parse::<u64>().ok());
            let codecs = find_attr(&attrs, "CODECS")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let resolution = find_attr(&attrs, "RESOLUTION")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let audio_group = find_attr(&attrs, "AUDIO")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);

            let uri = resolve_uri(&base, line)?;
            variants.push(HlsVariant {
                uri,
                bandwidth,
                average_bandwidth,
                codecs,
                resolution,
                audio_group,
            });
        }
    }

    if pending_stream_inf.is_some() {
        return Err(SubError::unprocessable(
            "MALFORMED_M3U8",
            "dangling #EXT-X-STREAM-INF at end of master playlist",
        ));
    }

    if variants.is_empty() {
        return Err(SubError::unprocessable(
            "EMPTY_MASTER_PLAYLIST",
            "HLS master playlist contains no #EXT-X-STREAM-INF variants",
        ));
    }

    Ok(MasterPlaylist {
        base_url: base.to_string(),
        variants,
        audio_renditions,
    })
}

/// Parses an HLS Media playlist (`#EXTINF`, `#EXT-X-MAP`, `#EXT-X-BYTERANGE`,
/// `#EXT-X-TARGETDURATION`, `#EXT-X-ENDLIST`) and resolves relative URIs against `base_url`.
pub fn parse_media_playlist(content: &str, base_url: &str) -> Result<MediaPlaylist, SubError> {
    let base = parse_base_url(base_url)?;
    let clean = strip_bom_and_validate_header(content)?;

    let mut target_duration_secs: Option<u64> = None;
    let mut media_sequence: u64 = 0;
    let mut version: Option<u32> = None;
    let mut has_endlist = false;

    let mut active_map: Option<HlsMapSegment> = None;
    let mut active_key_line: Option<String> = None;
    let mut pending_duration_ms: Option<u64> = None;
    let mut pending_byte_range: Option<String> = None;
    let mut pending_discontinuity = false;

    let mut running_ms: u64 = 0;
    let mut segments = Vec::new();
    let mut prev_byterange_end_by_uri: HashMap<String, u64> = HashMap::new();

    for raw_line in clean.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-VERSION:") {
            version = rest.trim().parse::<u32>().ok();
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            let td = rest.trim().parse::<u64>().map_err(|_| {
                SubError::unprocessable(
                    "MALFORMED_M3U8",
                    format!("invalid #EXT-X-TARGETDURATION value: '{rest}'"),
                )
            })?;
            target_duration_secs = Some(td);
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            let seq = rest.trim().parse::<u64>().map_err(|_| {
                SubError::unprocessable(
                    "MALFORMED_M3U8",
                    format!("invalid #EXT-X-MEDIA-SEQUENCE value: '{rest}'"),
                )
            })?;
            media_sequence = seq;
            continue;
        }

        if line == "#EXT-X-ENDLIST" {
            has_endlist = true;
            continue;
        }

        if line == "#EXT-X-DISCONTINUITY" {
            pending_discontinuity = true;
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = parse_attribute_list(rest);
            let raw_uri = find_attr(&attrs, "URI").ok_or_else(|| {
                SubError::unprocessable("MALFORMED_M3U8", "#EXT-X-MAP missing required URI")
            })?;
            let uri = resolve_uri(&base, raw_uri)?;
            let byte_range = match find_attr(&attrs, "BYTERANGE") {
                Some(spec) => Some(parse_byte_range_spec(spec, 0)?),
                None => None,
            };
            active_map = Some(HlsMapSegment { uri, byte_range });
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = parse_attribute_list(rest);
            if find_attr(&attrs, "METHOD").is_some_and(|m| m.eq_ignore_ascii_case("NONE")) {
                active_key_line = None;
            } else {
                active_key_line = Some(rewrite_ext_x_key(&base, rest)?);
            }
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            if pending_duration_ms.is_some() {
                return Err(SubError::unprocessable(
                    "MALFORMED_M3U8",
                    "consecutive #EXTINF tags without segment URI",
                ));
            }
            let dur_part = rest.split(',').next().unwrap_or("").trim();
            let secs: f64 = dur_part.parse().map_err(|_| {
                SubError::unprocessable(
                    "MALFORMED_M3U8",
                    format!("invalid #EXTINF duration: '{dur_part}'"),
                )
            })?;
            if !secs.is_finite() || secs < 0.0 {
                return Err(SubError::unprocessable(
                    "MALFORMED_M3U8",
                    format!("negative or non-finite #EXTINF duration: '{dur_part}'"),
                ));
            }
            pending_duration_ms = Some((secs * 1000.0).round() as u64);
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            pending_byte_range = Some(rest.trim().to_string());
            continue;
        }

        if line.starts_with('#') {
            continue;
        }

        // Media segment URI line
        let duration_ms = pending_duration_ms.take().ok_or_else(|| {
            SubError::unprocessable(
                "MALFORMED_M3U8",
                format!("segment URI '{line}' missing preceding #EXTINF"),
            )
        })?;

        let uri = resolve_uri(&base, line)?;
        let byte_range = match pending_byte_range.take() {
            Some(spec) => {
                let default_off = prev_byterange_end_by_uri.get(&uri).copied().unwrap_or(0);
                let br = parse_byte_range_spec(&spec, default_off)?;
                prev_byterange_end_by_uri.insert(uri.clone(), br.offset.saturating_add(br.length));
                Some(br)
            }
            None => None,
        };

        let start_ms = running_ms;
        let end_ms = running_ms.saturating_add(duration_ms);
        running_ms = end_ms;

        let sequence = media_sequence.saturating_add(segments.len() as u64);
        segments.push(HlsSegment {
            sequence,
            uri,
            duration_ms,
            start_ms,
            end_ms,
            byte_range,
            map: active_map.clone(),
            key_line: active_key_line.clone(),
            discontinuity: std::mem::take(&mut pending_discontinuity),
        });
    }

    if pending_duration_ms.is_some() {
        return Err(SubError::unprocessable(
            "MALFORMED_M3U8",
            "dangling #EXTINF at end of media playlist",
        ));
    }

    if segments.is_empty() {
        return Err(SubError::unprocessable(
            "EMPTY_MEDIA_PLAYLIST",
            "HLS media playlist contains no segments",
        ));
    }

    let total_duration_ms = if has_endlist && running_ms > 0 {
        Some(running_ms)
    } else {
        None
    };

    Ok(MediaPlaylist {
        base_url: base.to_string(),
        target_duration_secs,
        media_sequence,
        version,
        has_endlist,
        total_duration_ms,
        segments,
    })
}

fn rewrite_ext_x_key(base: &Url, rest: &str) -> Result<String, SubError> {
    let attrs = parse_attribute_list(rest);
    let mut parts = Vec::with_capacity(attrs.len());
    for (k, v) in attrs {
        if k == "URI" {
            let resolved = resolve_uri(base, &v)?;
            parts.push(format!("URI=\"{resolved}\""));
        } else if k == "IV" || k == "METHOD" {
            parts.push(format!("{k}={v}"));
        } else {
            parts.push(format!("{k}=\"{v}\""));
        }
    }
    Ok(format!("#EXT-X-KEY:{}", parts.join(",")))
}

/// Builds a compact mini `#EXTM3U` playlist containing only `#EXT-X-MAP` (if fMP4)
/// and the segments overlapping `[start_ms, end_ms)`, along with `relative_offset_ms`
/// for accurate `ffmpeg -ss <offset>` seeking.
pub fn build_windowed_playlist_slice(
    media_playlist: &MediaPlaylist,
    start_ms: u64,
    end_ms: u64,
) -> Option<WindowedPlaylist> {
    if start_ms >= end_ms {
        return None;
    }

    let overlapping: Vec<&HlsSegment> = media_playlist
        .segments
        .iter()
        .filter(|seg| seg.start_ms < end_ms && seg.end_ms > start_ms)
        .collect();

    if overlapping.is_empty() {
        return None;
    }

    let first_seg = overlapping[0];
    let window_origin_ms = first_seg.start_ms;
    let relative_offset_ms = start_ms.saturating_sub(window_origin_ms);
    let requested_duration_ms = end_ms - start_ms;

    let max_seg_ms = overlapping.iter().map(|s| s.duration_ms).max().unwrap_or(0);
    let computed_target_secs = ((max_seg_ms as f64) / 1000.0).ceil().max(1.0) as u64;
    let target_duration = media_playlist
        .target_duration_secs
        .unwrap_or(computed_target_secs)
        .max(computed_target_secs);

    let uses_fmp4_or_byterange = overlapping
        .iter()
        .any(|s| s.map.is_some() || s.byte_range.is_some());
    let version = if uses_fmp4_or_byterange {
        media_playlist.version.unwrap_or(7).max(7)
    } else {
        media_playlist.version.unwrap_or(3)
    };

    let mut out = String::new();
    let _ = writeln!(out, "#EXTM3U");
    let _ = writeln!(out, "#EXT-X-VERSION:{version}");
    let _ = writeln!(out, "#EXT-X-TARGETDURATION:{target_duration}");
    let _ = writeln!(out, "#EXT-X-MEDIA-SEQUENCE:{}", first_seg.sequence);
    let _ = writeln!(out, "#EXT-X-PLAYLIST-TYPE:VOD");

    let mut current_map: Option<&HlsMapSegment> = None;
    let mut current_key: Option<&str> = None;

    for (idx, seg) in overlapping.iter().enumerate() {
        if idx > 0 && seg.discontinuity {
            let _ = writeln!(out, "#EXT-X-DISCONTINUITY");
        }

        if let Some(map) = &seg.map {
            if current_map != Some(map) {
                match &map.byte_range {
                    Some(br) => {
                        let _ = writeln!(
                            out,
                            "#EXT-X-MAP:URI=\"{}\",BYTERANGE=\"{}@{}\"",
                            map.uri, br.length, br.offset
                        );
                    }
                    None => {
                        let _ = writeln!(out, "#EXT-X-MAP:URI=\"{}\"", map.uri);
                    }
                }
                current_map = Some(map);
            }
        }

        match seg.key_line.as_deref() {
            Some(key) if current_key != Some(key) => {
                let _ = writeln!(out, "{key}");
                current_key = Some(key);
            }
            None if current_key.is_some() => {
                let _ = writeln!(out, "#EXT-X-KEY:METHOD=NONE");
                current_key = None;
            }
            _ => {}
        }

        let _ = writeln!(out, "#EXTINF:{:.3},", (seg.duration_ms as f64) / 1000.0);
        if let Some(br) = &seg.byte_range {
            let _ = writeln!(out, "#EXT-X-BYTERANGE:{}@{}", br.length, br.offset);
        }
        let _ = writeln!(out, "{}", seg.uri);
    }

    let _ = writeln!(out, "#EXT-X-ENDLIST");

    Some(WindowedPlaylist {
        playlist_m3u8: out,
        window_origin_ms,
        relative_offset_ms,
        requested_duration_ms,
        segment_count: overlapping.len(),
    })
}

/// Builds a compact mini `#EXTM3U` playlist string containing only `#EXT-X-MAP`
/// (if present) and segments overlapping `[start_ms, end_ms)`.
pub fn build_windowed_playlist(
    media_playlist: &MediaPlaylist,
    start_ms: u64,
    end_ms: u64,
) -> Option<String> {
    build_windowed_playlist_slice(media_playlist, start_ms, end_ms).map(|w| w.playlist_m3u8)
}

const ALLOWED_PLAYBACK_HEADERS: &[&str] = &[
    "referer",
    "origin",
    "user-agent",
    "accept",
    "accept-language",
    "cookie",
    "authorization",
];

/// Sanitizes caller-supplied HTTP playback headers (stripping CR/LF and keeping only
/// allowlisted playback headers such as `Referer`, `Origin`, `User-Agent`).
pub fn sanitize_http_headers(headers: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (raw_k, raw_v) in headers {
        let k = raw_k.trim();
        let v = raw_v.trim();
        if k.is_empty() || v.is_empty() {
            continue;
        }
        if k.contains('\r') || k.contains('\n') || v.contains('\r') || v.contains('\n') {
            continue;
        }
        if !ALLOWED_PLAYBACK_HEADERS
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(k))
        {
            continue;
        }
        out.insert(k.to_string(), v.to_string());
    }
    out
}

/// Formats sanitized HTTP headers for `ffmpeg` / `ffprobe` `-headers` (`Key: Value\r\n`).
pub fn format_ffmpeg_headers(headers: &BTreeMap<String, String>) -> Option<String> {
    let clean = sanitize_http_headers(headers);
    if clean.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (k, v) in clean {
        let _ = write!(out, "{k}: {v}\r\n");
    }
    Some(out)
}

fn build_reqwest_header_map(headers: &BTreeMap<String, String>) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (k, v) in sanitize_http_headers(headers) {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            map.insert(name, val);
        }
    }
    map
}

/// Fetches an HLS `.m3u8` URL (resolving Master playlists to their optimal audio/variant
/// Media playlist) and returns the parsed playlist structures.
pub async fn fetch_and_resolve_hls(
    url: &str,
    timeout: Duration,
) -> Result<ResolvedHlsMedia, SubError> {
    fetch_and_resolve_hls_with_headers(url, &BTreeMap::new(), timeout).await
}

/// Fetches an HLS `.m3u8` URL with optional HTTP headers (`Referer`, `Origin`, `User-Agent`),
/// preferring demuxed audio or the lowest-bandwidth audio-bearing variant for fast extraction.
pub async fn fetch_and_resolve_hls_with_headers(
    url: &str,
    headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<ResolvedHlsMedia, SubError> {
    let clean_headers = sanitize_http_headers(headers);
    let default_headers = build_reqwest_header_map(&clean_headers);
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .default_headers(default_headers)
        .build()
        .map_err(|err| {
            SubError::internal(
                "HTTP_CLIENT_BUILD_FAILED",
                format!("failed to build HTTP client: {err}"),
            )
        })?;

    let (first_body, first_url) =
        fetch_text_with_os_fallback(&client, url, &clean_headers, timeout).await?;
    match parse_playlist_kind(&first_body)? {
        PlaylistKind::Media => {
            let media = parse_media_playlist(&first_body, &first_url)?;
            Ok(ResolvedHlsMedia {
                master: None,
                media_url: first_url,
                media,
            })
        }
        PlaylistKind::Master => {
            let master = parse_master_playlist(&first_body, &first_url)?;
            let selected_url = master
                .select_audio_extraction_playlist_url()
                .ok_or_else(|| {
                    SubError::unprocessable(
                        "EMPTY_MASTER_PLAYLIST",
                        "no playable variant found in HLS master playlist",
                    )
                })?;
            let (media_body, resolved_media_url) =
                fetch_text_with_os_fallback(&client, &selected_url, &clean_headers, timeout)
                    .await?;
            let media = parse_media_playlist(&media_body, &resolved_media_url)?;
            Ok(ResolvedHlsMedia {
                master: Some(master),
                media_url: resolved_media_url,
                media,
            })
        }
    }
}

async fn fetch_text_with_os_fallback(
    client: &reqwest::Client,
    url: &str,
    clean_headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<(String, String), SubError> {
    match fetch_text(client, url).await {
        Ok(ok) => Ok(ok),
        Err(err)
            if url.starts_with("https://")
                && matches!(
                    &err,
                    SubError::UpstreamFailure { code, message, .. }
                        if code == "HLS_HTTP_ERROR" && message.contains("403")
                ) =>
        {
            match fetch_text_via_system_curl(url, clean_headers, timeout).await {
                Ok(ok) => Ok(ok),
                Err(_) => Err(err),
            }
        }
        Err(err) => Err(err),
    }
}

async fn fetch_text_via_system_curl(
    url: &str,
    clean_headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<(String, String), SubError> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let secs = timeout.as_secs().clamp(3, 60).to_string();
    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--max-time",
        &secs,
        "-w",
        "\n__FINAL_URL__:%{url_effective}",
    ]);
    for (k, v) in clean_headers {
        cmd.args(["-H", &format!("{k}: {v}")]);
    }
    cmd.arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let out = tokio::time::timeout(timeout, cmd.output())
        .await
        .map_err(|_| SubError::timeout("HLS_FETCH_TIMEOUT", "system curl timed out"))?
        .map_err(|err| SubError::upstream("HLS_FETCH_FAILED", err.to_string(), true))?;

    if !out.status.success() {
        return Err(SubError::upstream(
            "HLS_HTTP_ERROR",
            String::from_utf8_lossy(&out.stderr).trim().to_string(),
            false,
        ));
    }

    let raw = String::from_utf8_lossy(&out.stdout);
    if let Some((body, final_url)) = raw.rsplit_once("\n__FINAL_URL__:") {
        let resolved = final_url.trim();
        let final_u = if resolved.is_empty() { url } else { resolved };
        Ok((body.to_string(), final_u.to_string()))
    } else {
        Ok((raw.into_owned(), url.to_string()))
    }
}

async fn fetch_text(client: &reqwest::Client, url: &str) -> Result<(String, String), SubError> {
    let resp = client.get(url).send().await.map_err(|err| {
        if err.is_timeout() {
            SubError::timeout(
                "HLS_FETCH_TIMEOUT",
                format!("timed out fetching HLS playlist '{url}': {err}"),
            )
        } else {
            SubError::upstream(
                "HLS_FETCH_FAILED",
                format!("failed to fetch HLS playlist '{url}': {err}"),
                true,
            )
        }
    })?;

    let status = resp.status();
    let final_url = resp.url().to_string();
    if !status.is_success() {
        let retryable = status.is_server_error() || status.as_u16() == 429;
        return Err(SubError::upstream(
            "HLS_HTTP_ERROR",
            format!("HTTP {status} fetching HLS playlist '{url}'"),
            retryable,
        ));
    }

    let text = resp.text().await.map_err(|err| {
        if err.is_timeout() {
            SubError::timeout(
                "HLS_READ_TIMEOUT",
                format!("timed out reading HLS playlist '{url}': {err}"),
            )
        } else {
            SubError::upstream(
                "HLS_READ_FAILED",
                format!("failed to read HLS playlist '{url}': {err}"),
                true,
            )
        }
    })?;

    Ok((text, final_url))
}
