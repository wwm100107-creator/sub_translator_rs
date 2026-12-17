use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaSourceType {
    LocalPath,
    Upload,
    HlsUrl,
    HttpUrl,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaRegisterRequest {
    pub source_type: MediaSourceType,
    pub path_or_url: String,
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub http_headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaInfo {
    pub media_id: String,
    pub source_type: MediaSourceType,
    pub source_uri: String,
    pub title: Option<String>,
    pub duration_ms: Option<u64>,
    pub stream_url: String,
    pub is_hls: bool,
}
