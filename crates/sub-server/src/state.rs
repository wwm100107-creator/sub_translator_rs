use std::sync::Arc;

use sub_asr::{AsrEngine, FasterWhisperConfig, FasterWhisperWorkerAdapter};
use sub_audio::{HybridVadDetector, VadDetector};
use sub_cache::SubtitleCache;
use sub_config::AppConfig;
use sub_device::DeviceManager;
use sub_scheduler::{AudioWindowExtractor, LookaheadScheduler, DEFAULT_EVENT_CHANNEL_CAPACITY};
use sub_translate::{ThreeTierTranslator, Translator};
use sub_types::{SchedulerEvent, SubError};
use tokio::sync::broadcast;
use tracing::warn;

/// Shared server state passed to all Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub device_manager: DeviceManager,
    pub cache: Arc<SubtitleCache>,
    pub scheduler: Arc<LookaheadScheduler>,
}

/// Handles to concrete runtime workers created in production mode so graceful
/// shutdown can terminate `vad_worker.py`, `asr_worker.py`, and `llama-server.exe`
/// cleanly with zero orphan processes.
pub struct ProductionWorkers {
    pub vad: Arc<HybridVadDetector>,
    pub asr: Arc<FasterWhisperWorkerAdapter>,
    pub translator: Arc<ThreeTierTranslator>,
}

impl ProductionWorkers {
    /// Terminates all persistent child processes (`vad_worker.py`, `asr_worker.py`, `llama-server`).
    pub async fn shutdown(&self) {
        if let Some(silero) = self.vad.silero_worker() {
            silero.shutdown().await;
        }
        self.asr.shutdown().await;
        self.translator.shutdown().await;
    }
}

/// Constructs `AppState` from an existing `LookaheadScheduler` and shared components.
pub fn build_app_state(
    config: Arc<AppConfig>,
    device_manager: DeviceManager,
    cache: Arc<SubtitleCache>,
    scheduler: Arc<LookaheadScheduler>,
) -> AppState {
    AppState {
        config,
        device_manager,
        cache,
        scheduler,
    }
}

/// Constructs `AppState` from pluggable `VadDetector`, `AsrEngine`, and `Translator` trait objects
/// (useful for both integration tests with mocks and custom production setups).
pub fn build_app_state_with_engines(
    config: Arc<AppConfig>,
    device_manager: DeviceManager,
    cache: Arc<SubtitleCache>,
    vad: Arc<dyn VadDetector>,
    asr: Arc<dyn AsrEngine>,
    translator: Arc<dyn Translator>,
) -> AppState {
    let (events_tx, _) = broadcast::channel::<SchedulerEvent>(DEFAULT_EVENT_CHANNEL_CAPACITY);
    let scheduler = Arc::new(LookaheadScheduler::new(
        Arc::clone(&config),
        device_manager.clone(),
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        events_tx,
    ));
    build_app_state(config, device_manager, cache, scheduler)
}

/// Constructs `AppState` with a custom `AudioWindowExtractor` alongside pluggable engines.
pub fn build_app_state_with_extractor(
    config: Arc<AppConfig>,
    device_manager: DeviceManager,
    cache: Arc<SubtitleCache>,
    vad: Arc<dyn VadDetector>,
    asr: Arc<dyn AsrEngine>,
    translator: Arc<dyn Translator>,
    extractor: Arc<dyn AudioWindowExtractor>,
) -> AppState {
    let (events_tx, _) = broadcast::channel::<SchedulerEvent>(DEFAULT_EVENT_CHANNEL_CAPACITY);
    let scheduler = Arc::new(LookaheadScheduler::with_extractor(
        Arc::clone(&config),
        device_manager.clone(),
        Arc::clone(&cache),
        vad,
        asr,
        translator,
        extractor,
        events_tx,
    ));
    build_app_state(config, device_manager, cache, scheduler)
}

/// Builds the full production `AppState` and `ProductionWorkers` from `AppConfig`.
pub fn build_production_state(
    config: Arc<AppConfig>,
) -> Result<(AppState, ProductionWorkers), SubError> {
    config.ensure_directories()?;
    let device_manager = DeviceManager::new(&config);
    let cache = Arc::new(SubtitleCache::from_config(&config)?);

    let vad = Arc::new(HybridVadDetector::from_app_config(&config));
    let fw_cfg = FasterWhisperConfig::from_app_config(&config).ok_or_else(|| {
        SubError::unavailable(
            "ASR_WORKER_SCRIPT_NOT_FOUND",
            "could not locate workers/asr_worker.py",
            false,
        )
    })?;
    let asr = Arc::new(FasterWhisperWorkerAdapter::new(
        fw_cfg,
        device_manager.clone(),
    ));
    let translator = Arc::new(ThreeTierTranslator::from_app_config(
        &config,
        device_manager.clone(),
    )?);

    let state = build_app_state_with_engines(
        config,
        device_manager,
        cache,
        Arc::clone(&vad) as Arc<dyn VadDetector>,
        Arc::clone(&asr) as Arc<dyn AsrEngine>,
        Arc::clone(&translator) as Arc<dyn Translator>,
    );

    Ok((
        state,
        ProductionWorkers {
            vad,
            asr,
            translator,
        },
    ))
}

/// Runs startup pre-warming cleanly without crashing if an optional runtime asset
/// (such as a local GGUF model or `llama-server.exe`) is absent, and ensures
/// `warmed_up` is marked `true` once warmup finishes.
pub async fn warmup_with_nonfatal_warnings(state: &AppState) {
    match state.scheduler.warmup().await {
        Ok(()) => {}
        Err(err) => {
            warn!(
                error = %err,
                "Startup warmup completed with non-fatal warning; server remains operational"
            );
            state.device_manager.set_warmed_up(true);
        }
    }
}
