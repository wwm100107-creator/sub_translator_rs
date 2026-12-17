pub mod glossary;
pub mod health;
pub mod media;
pub mod subtitles;

use axum::extract::DefaultBodyLimit;
use axum::routing::{any, get, post};
use axum::Router;
use sub_types::SubError;
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer, ExposeHeaders};
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::TraceLayer;

use crate::error::ApiError;
use crate::state::AppState;

const UPLOAD_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB

async fn api_not_found() -> ApiError {
    ApiError(SubError::not_found(
        "API_ENDPOINT_NOT_FOUND",
        "requested API endpoint was not found",
    ))
}

/// Builds the complete CORS layer allowing `chrome-extension://*`, `edge-extension://*`,
/// `http://127.0.0.1:*`, and `http://localhost:*`.
pub fn build_cors_layer() -> CorsLayer {
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| {
            let Ok(raw) = origin.to_str() else {
                return false;
            };
            let lower = raw.to_ascii_lowercase();
            lower.starts_with("http://127.0.0.1:")
                || lower == "http://127.0.0.1"
                || lower.starts_with("http://localhost:")
                || lower == "http://localhost"
                || lower.starts_with("https://127.0.0.1:")
                || lower == "https://127.0.0.1"
                || lower.starts_with("https://localhost:")
                || lower == "https://localhost"
                || lower.starts_with("chrome-extension://")
                || lower.starts_with("edge-extension://")
        }))
        .allow_methods(AllowMethods::any())
        .allow_headers(AllowHeaders::any())
        .expose_headers(ExposeHeaders::any())
}

/// Builds the unified Axum `Router` serving all `/api/v1/*` REST, SSE, and WebSocket
/// endpoints alongside static `web_ui/` assets.
pub fn build_router(state: AppState) -> Router {
    let web_ui_dir = state.config.web_ui_dir.clone();
    let index_html = web_ui_dir.join("index.html");
    let static_service = ServeDir::new(&web_ui_dir)
        .append_index_html_on_directories(true)
        .fallback(ServeFile::new(index_html));

    let upload_route = Router::new()
        .route("/api/v1/media/upload", post(media::upload_media))
        .layer(DefaultBodyLimit::max(UPLOAD_MAX_BYTES));

    Router::new()
        .route("/api/v1/health", get(health::get_health))
        .route("/api/v1/device", post(health::set_device))
        .route("/api/v1/tiers", get(health::get_tiers))
        .route("/api/v1/media/register", post(media::register_media))
        .merge(upload_route)
        .route("/api/v1/media/{media_id}/stream", get(media::stream_media))
        .route("/api/v1/subtitles/sync", post(subtitles::sync_subtitles))
        .route(
            "/api/v1/subtitles/full-movie/start",
            post(subtitles::start_full_movie),
        )
        .route(
            "/api/v1/subtitles/full-movie/pause",
            post(subtitles::pause_full_movie),
        )
        .route(
            "/api/v1/subtitles/full-movie/status",
            get(subtitles::get_full_movie_status),
        )
        .route("/api/v1/subtitles/query", get(subtitles::query_subtitles))
        .route(
            "/api/v1/subtitles/events",
            get(subtitles::subtitle_events_sse),
        )
        .route("/api/v1/subtitles/ws", get(subtitles::subtitle_events_ws))
        .route(
            "/api/v1/glossary/{id}",
            get(glossary::get_glossary)
                .put(glossary::put_glossary)
                .delete(glossary::delete_glossary),
        )
        .route("/api/v1/cache/clear", post(glossary::clear_cache))
        .route("/api/{*rest}", any(api_not_found))
        .fallback_service(static_service)
        .layer(build_cors_layer())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
