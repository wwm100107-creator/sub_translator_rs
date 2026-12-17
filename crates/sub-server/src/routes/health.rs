use axum::extract::State;
use axum::Json;
use serde::{Deserialize, Serialize};
use sub_device::EnginesHealth;
use sub_types::{
    canonical_tier_warning, ActiveDevice, DevicePreference, DeviceStatus, TierWarning,
    TranslationTier,
};

use crate::error::JsonBody;
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub warmed_up: bool,
    pub active_device: ActiveDevice,
    pub device_preference: DevicePreference,
    pub preference: DevicePreference,
    pub cuda_available: bool,
    pub gpu_name: Option<String>,
    pub vram_mb: Option<u64>,
    pub fallback_reason: Option<String>,
    pub engines: EnginesHealth,
}

#[derive(Debug, Deserialize)]
pub struct SetDeviceRequest {
    pub preference: DevicePreference,
}

#[derive(Debug, Serialize)]
pub struct TierDescriptor {
    pub id: TranslationTier,
    pub label: &'static str,
    pub configured: bool,
    pub warning: TierWarning,
}

#[derive(Debug, Serialize)]
pub struct TiersResponse {
    pub tiers: Vec<TierDescriptor>,
}

/// `GET /api/v1/health`
pub async fn get_health(State(state): State<AppState>) -> Json<HealthResponse> {
    let status = state.device_manager.status();
    let warmed_up = state.device_manager.is_warmed_up();
    let engines = state.device_manager.engines_health();

    Json(HealthResponse {
        status: "ok",
        warmed_up,
        active_device: status.active_device,
        device_preference: status.preference,
        preference: status.preference,
        cuda_available: status.cuda_available,
        gpu_name: status.gpu_name,
        vram_mb: status.vram_mb,
        fallback_reason: status.fallback_reason,
        engines,
    })
}

/// `POST /api/v1/device`
pub async fn set_device(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<SetDeviceRequest>,
) -> Json<DeviceStatus> {
    let updated = state.device_manager.set_preference(req.preference);
    Json(updated)
}

/// `GET /api/v1/tiers`
pub async fn get_tiers(State(state): State<AppState>) -> Json<TiersResponse> {
    let gguf_configured = state
        .config
        .gguf_model_path
        .as_ref()
        .is_some_and(|p| p.is_file())
        || state.config.discover_models().preferred_gguf_path.is_some();

    let tiers = vec![
        TierDescriptor {
            id: TranslationTier::LocalGguf,
            label: "Tier 1 · Local Uncensored GGUF",
            configured: gguf_configured,
            warning: canonical_tier_warning(TranslationTier::LocalGguf),
        },
        TierDescriptor {
            id: TranslationTier::UserLlmApi,
            label: "Tier 2 · User LLM API",
            configured: false,
            warning: canonical_tier_warning(TranslationTier::UserLlmApi),
        },
        TierDescriptor {
            id: TranslationTier::TraditionalMt,
            label: "Tier 3 · Traditional MT (Google / DeepL)",
            configured: true,
            warning: canonical_tier_warning(TranslationTier::TraditionalMt),
        },
    ];

    Json(TiersResponse { tiers })
}
