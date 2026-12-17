use std::convert::Infallible;
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::Response;
use axum::Json;
use futures::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use sub_types::{
    FullMovieControlRequest, FullMovieStartRequest, FullMovieStatus, SchedulerEvent, SubError,
    SubtitleCue, SubtitleQueryParams, SyncRequest, SyncResponse, TimeRangeMs, TranslationTier,
    WsClientMessage,
};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::mpsc;
use tracing::warn;

use crate::error::{ApiError, JsonBody, QueryParams};
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct SubtitleQueryResponse {
    pub cues: Vec<SubtitleCue>,
    pub coverage: Vec<TimeRangeMs>,
}

#[derive(Debug, Deserialize)]
pub struct StreamFilterQuery {
    pub media_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct FullMovieStatusQuery {
    pub media_id: String,
}

fn event_media_id(event: &SchedulerEvent) -> &str {
    match event {
        SchedulerEvent::CueReady { media_id, .. }
        | SchedulerEvent::WindowProgress { media_id, .. }
        | SchedulerEvent::CoverageUpdated { media_id, .. }
        | SchedulerEvent::TierWarningEmitted { media_id, .. }
        | SchedulerEvent::FullMovieProgress { media_id, .. }
        | SchedulerEvent::JobError { media_id, .. } => media_id.as_str(),
    }
}

fn matches_media_filter(filter: Option<&str>, event: &SchedulerEvent) -> bool {
    match filter {
        Some(target) if !target.is_empty() => event_media_id(event) == target,
        _ => true,
    }
}

/// `POST /api/v1/subtitles/sync`
pub async fn sync_subtitles(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<SyncRequest>,
) -> Result<Json<SyncResponse>, ApiError> {
    let resp = state.scheduler.sync_playback(req).await?;
    Ok(Json(resp))
}

/// `POST /api/v1/subtitles/full-movie/start`
pub async fn start_full_movie(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<FullMovieStartRequest>,
) -> Result<Json<FullMovieStatus>, ApiError> {
    let status = state.scheduler.start_full_movie(req).await?;
    Ok(Json(status))
}

/// `POST /api/v1/subtitles/full-movie/pause`
pub async fn pause_full_movie(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<FullMovieControlRequest>,
) -> Result<Json<FullMovieStatus>, ApiError> {
    let status = state.scheduler.pause_full_movie(&req.media_id).await?;
    Ok(Json(status))
}

/// `GET /api/v1/subtitles/full-movie/status`
pub async fn get_full_movie_status(
    State(state): State<AppState>,
    QueryParams(query): QueryParams<FullMovieStatusQuery>,
) -> Result<Json<FullMovieStatus>, ApiError> {
    let status = state.scheduler.full_movie_status(&query.media_id).await?;
    Ok(Json(status))
}

/// `GET /api/v1/subtitles/query`
pub async fn query_subtitles(
    State(state): State<AppState>,
    QueryParams(params): QueryParams<SubtitleQueryParams>,
) -> Result<Json<SubtitleQueryResponse>, ApiError> {
    let media_id = params.media_id.trim().to_string();
    if media_id.is_empty() {
        return Err(ApiError(SubError::invalid_input(
            "INVALID_MEDIA_ID",
            "media_id query parameter must not be empty",
        )));
    }

    if state
        .cache
        .get_media_async(media_id.clone())
        .await?
        .is_none()
    {
        return Err(ApiError(SubError::not_found(
            "MEDIA_NOT_FOUND",
            format!("media_id '{media_id}' is not registered"),
        )));
    }

    let language = params
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("ja")
        .to_string();
    let tier = params.tier.unwrap_or(TranslationTier::LocalGguf);
    let max_i64 = i64::MAX as u64;
    let from_ms = params.from_ms.unwrap_or(0).min(max_i64);
    let to_ms = params.to_ms.unwrap_or(max_i64).min(max_i64);

    let cues = state
        .cache
        .query_cues_async(
            media_id.clone(),
            language.clone(),
            tier,
            None,
            None,
            from_ms,
            to_ms,
        )
        .await?;

    let coverage = state
        .cache
        .run_blocking(move |c| c.get_coverage_matching(&media_id, &language, tier, None, None))
        .await?;

    Ok(Json(SubtitleQueryResponse { cues, coverage }))
}

/// `GET /api/v1/subtitles/events`
pub async fn subtitle_events_sse(
    State(state): State<AppState>,
    QueryParams(filter): QueryParams<StreamFilterQuery>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let filter_id = filter
        .media_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let rx = state.scheduler.subscribe();

    let event_stream = stream::unfold((rx, filter_id), |(mut rx, filter_id)| async move {
        loop {
            match rx.recv().await {
                Ok(evt) => {
                    if !matches_media_filter(filter_id.as_deref(), &evt) {
                        continue;
                    }
                    match serde_json::to_string(&evt) {
                        Ok(payload) => {
                            let sse_evt = Event::default().data(payload);
                            return Some((Ok(sse_evt), (rx, filter_id)));
                        }
                        Err(err) => {
                            warn!(error = %err, "failed to serialize SchedulerEvent for SSE");
                            continue;
                        }
                    }
                }
                Err(RecvError::Lagged(skipped)) => {
                    warn!(
                        skipped,
                        "SSE client lagged behind scheduler broadcast channel"
                    );
                    continue;
                }
                Err(RecvError::Closed) => return None,
            }
        }
    });

    Sse::new(event_stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}

/// `GET /api/v1/subtitles/ws`
pub async fn subtitle_events_ws(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    QueryParams(filter): QueryParams<StreamFilterQuery>,
) -> Response {
    let filter_id = filter
        .media_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    ws.on_upgrade(move |socket| handle_ws_connection(socket, state, filter_id))
}

async fn handle_ws_connection(mut socket: WebSocket, state: AppState, filter_id: Option<String>) {
    let mut broadcast_rx = state.scheduler.subscribe();
    let (direct_tx, mut direct_rx) = mpsc::channel::<SchedulerEvent>(128);

    loop {
        tokio::select! {
            biased;
            maybe_direct = direct_rx.recv() => {
                if let Some(evt) = maybe_direct {
                    if !matches_media_filter(filter_id.as_deref(), &evt) {
                        continue;
                    }
                    if let Ok(json) = serde_json::to_string(&evt) {
                        if socket.send(Message::Text(json.into())).await.is_err() {
                            break;
                        }
                    }
                }
            }
            bcast = broadcast_rx.recv() => {
                match bcast {
                    Ok(evt) => {
                        if !matches_media_filter(filter_id.as_deref(), &evt) {
                            continue;
                        }
                        if let Ok(json) = serde_json::to_string(&evt) {
                            if socket.send(Message::Text(json.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(RecvError::Lagged(skipped)) => {
                        warn!(skipped, "WebSocket client lagged behind scheduler broadcast channel");
                    }
                    Err(RecvError::Closed) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<WsClientMessage>(&text) {
                            Ok(WsClientMessage::Ping) => {
                                if socket.send(Message::Text(r#"{"event":"pong"}"#.into())).await.is_err() {
                                    break;
                                }
                            }
                            Ok(WsClientMessage::Sync(req)) => {
                                let sched = state.scheduler.clone();
                                let tx = direct_tx.clone();
                                tokio::spawn(async move {
                                    let media_id = req.media_id.clone();
                                    let lang = req.language.clone();
                                    let tier = req.tier;
                                    match sched.sync_playback(req).await {
                                        Ok(resp) => {
                                            if resp.cache_hit {
                                                for cue in resp.cues {
                                                    let _ = tx.send(SchedulerEvent::CueReady {
                                                        media_id: resp.media_id.clone(),
                                                        cue,
                                                    }).await;
                                                }
                                                let _ = tx.send(SchedulerEvent::CoverageUpdated {
                                                    media_id: resp.media_id,
                                                    tier,
                                                    language: lang,
                                                    coverage: resp.coverage,
                                                }).await;
                                            }
                                        }
                                        Err(err) => {
                                            let (_, env) = err.to_http_status_and_envelope();
                                            let _ = tx.send(SchedulerEvent::JobError {
                                                media_id,
                                                code: env.error.code,
                                                message: env.error.message,
                                                retryable: env.error.retryable,
                                            }).await;
                                        }
                                    }
                                });
                            }
                            Err(err) => {
                                let evt = SchedulerEvent::JobError {
                                    media_id: filter_id.clone().unwrap_or_default(),
                                    code: "INVALID_WS_MESSAGE".to_string(),
                                    message: format!("invalid WebSocket client message: {err}"),
                                    retryable: false,
                                };
                                if let Ok(json) = serde_json::to_string(&evt) {
                                    if socket.send(Message::Text(json.into())).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}
