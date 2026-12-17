use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_media::{extract_pcm_window_with_headers, MediaExtractionSource};
use sub_types::{MediaInfo, SubError};

/// Abstraction over windowed 16 kHz mono PCM extraction so `LookaheadScheduler`
/// uses `sub_media` (`ffmpeg` / HLS) in production while allowing fast deterministic
/// synthetic audio extraction in unit tests.
#[async_trait]
pub trait AudioWindowExtractor: Send + Sync {
    async fn extract_pcm_16k(
        &self,
        media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError>;
}

/// Default production audio extractor backed by `sub_media::extract_pcm_window_with_headers`.
pub struct FfmpegAudioExtractor {
    config: Arc<AppConfig>,
    cache: Option<Arc<SubtitleCache>>,
}

impl FfmpegAudioExtractor {
    pub fn new(config: Arc<AppConfig>) -> Self {
        Self {
            config,
            cache: None,
        }
    }

    pub fn with_cache(config: Arc<AppConfig>, cache: Arc<SubtitleCache>) -> Self {
        Self {
            config,
            cache: Some(cache),
        }
    }
}

#[async_trait]
impl AudioWindowExtractor for FfmpegAudioExtractor {
    async fn extract_pcm_16k(
        &self,
        media: &MediaInfo,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<f32>, SubError> {
        let source = MediaExtractionSource::from_media_info(media);
        let headers = match &self.cache {
            Some(cache) => cache
                .get_media_headers_async(media.media_id.clone())
                .await
                .unwrap_or_default(),
            None => BTreeMap::new(),
        };
        extract_pcm_window_with_headers(&self.config, &source, &headers, start_ms, end_ms).await
    }
}
