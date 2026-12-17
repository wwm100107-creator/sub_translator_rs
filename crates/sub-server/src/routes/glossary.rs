use axum::extract::State;
use axum::Json;
use serde::{Deserialize, Serialize};
use sub_types::{glossary_hash, GlossaryDocument, GlossaryEntry, SubError};

use crate::error::{ApiError, JsonBody, PathParam};
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct GlossaryApiResponse {
    pub id: String,
    pub entries: Vec<GlossaryEntry>,
    pub glossary_hash: String,
}

#[derive(Debug, Deserialize)]
pub struct PutGlossaryRequest {
    #[serde(default)]
    pub id: Option<String>,
    pub entries: Vec<GlossaryEntry>,
}

#[derive(Debug, Serialize)]
pub struct DeleteGlossaryResponse {
    pub deleted: bool,
    pub id: String,
}

#[derive(Debug, Default, Deserialize)]
pub struct ClearCacheRequest {
    #[serde(default)]
    pub media_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ClearCacheResponse {
    pub cleared: bool,
    pub media_id: Option<String>,
}

/// `GET /api/v1/glossary/{id}`
pub async fn get_glossary(
    State(state): State<AppState>,
    PathParam(id): PathParam<String>,
) -> Result<Json<GlossaryApiResponse>, ApiError> {
    let glossary_id = id.trim().to_string();
    if glossary_id.is_empty() {
        return Err(ApiError(SubError::invalid_input(
            "INVALID_GLOSSARY_ID",
            "glossary id must not be empty",
        )));
    }

    let lookup_id = glossary_id.clone();
    let found = state
        .cache
        .run_blocking(move |c| c.get_glossary_with_hash(&lookup_id))
        .await?;

    match found {
        Some((doc, hash)) => Ok(Json(GlossaryApiResponse {
            id: doc.id,
            entries: doc.entries,
            glossary_hash: hash,
        })),
        None if glossary_id.eq_ignore_ascii_case("default") => Ok(Json(GlossaryApiResponse {
            id: glossary_id,
            entries: Vec::new(),
            glossary_hash: glossary_hash(&[]),
        })),
        None => Err(ApiError(SubError::not_found(
            "GLOSSARY_NOT_FOUND",
            format!("glossary '{glossary_id}' not found"),
        ))),
    }
}

/// `PUT /api/v1/glossary/{id}`
pub async fn put_glossary(
    State(state): State<AppState>,
    PathParam(id): PathParam<String>,
    JsonBody(req): JsonBody<PutGlossaryRequest>,
) -> Result<Json<GlossaryApiResponse>, ApiError> {
    let glossary_id = id.trim().to_string();
    if glossary_id.is_empty() {
        return Err(ApiError(SubError::invalid_input(
            "INVALID_GLOSSARY_ID",
            "glossary id must not be empty",
        )));
    }

    if let Some(body_id) = req.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if body_id != glossary_id {
            return Err(ApiError(SubError::invalid_input(
                "GLOSSARY_ID_MISMATCH",
                format!("path glossary id '{glossary_id}' does not match body id '{body_id}'"),
            )));
        }
    }

    let doc = GlossaryDocument {
        id: glossary_id.clone(),
        entries: req.entries.clone(),
    };
    let hash = state.cache.put_glossary_async(doc).await?;

    Ok(Json(GlossaryApiResponse {
        id: glossary_id,
        entries: req.entries,
        glossary_hash: hash,
    }))
}

/// `DELETE /api/v1/glossary/{id}`
pub async fn delete_glossary(
    State(state): State<AppState>,
    PathParam(id): PathParam<String>,
) -> Result<Json<DeleteGlossaryResponse>, ApiError> {
    let glossary_id = id.trim().to_string();
    if glossary_id.is_empty() {
        return Err(ApiError(SubError::invalid_input(
            "INVALID_GLOSSARY_ID",
            "glossary id must not be empty",
        )));
    }

    let deleted = state
        .cache
        .delete_glossary_async(glossary_id.clone())
        .await?;

    Ok(Json(DeleteGlossaryResponse {
        deleted,
        id: glossary_id,
    }))
}

/// `POST /api/v1/cache/clear`
pub async fn clear_cache(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<ClearCacheRequest>,
) -> Result<Json<ClearCacheResponse>, ApiError> {
    let media_id = req
        .media_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    state.scheduler.invalidate_media(media_id.as_deref()).await;
    state.cache.clear_cache_async(media_id.clone()).await?;

    Ok(Json(ClearCacheResponse {
        cleared: true,
        media_id,
    }))
}
