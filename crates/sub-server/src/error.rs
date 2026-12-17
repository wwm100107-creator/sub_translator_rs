use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{FromRequest, FromRequestParts, Path, Query, Request};
use axum::http::request::Parts;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::de::DeserializeOwned;
use sub_types::{ApiErrorEnvelope, SubError};

/// Wrapper around `SubError` that renders every server error as `(StatusCode, Json<ApiErrorEnvelope>)`.
#[derive(Debug)]
pub struct ApiError(pub SubError);

impl From<SubError> for ApiError {
    fn from(value: SubError) -> Self {
        Self(value)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (code, envelope): (u16, ApiErrorEnvelope) = self.0.to_http_status_and_envelope();
        let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, Json(envelope)).into_response()
    }
}

/// JSON extractor that maps malformed or invalid JSON payloads into `ApiErrorEnvelope` (`400 Bad Request`).
pub struct JsonBody<T>(pub T);

impl<S, T> FromRequest<S> for JsonBody<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(Self(val)),
            Err(rejection) => {
                let (code, msg) = match &rejection {
                    JsonRejection::JsonDataError(_) => ("INVALID_JSON_DATA", rejection.body_text()),
                    JsonRejection::JsonSyntaxError(_) => {
                        ("INVALID_JSON_SYNTAX", rejection.body_text())
                    }
                    JsonRejection::MissingJsonContentType(_) => {
                        ("MISSING_JSON_CONTENT_TYPE", rejection.body_text())
                    }
                    JsonRejection::BytesRejection(_) => {
                        ("INVALID_REQUEST_BODY", rejection.body_text())
                    }
                    _ => ("INVALID_JSON", rejection.body_text()),
                };
                Err(ApiError(SubError::invalid_input(code, msg)))
            }
        }
    }
}

/// Query extractor that maps query deserialization errors into `ApiErrorEnvelope` (`400 Bad Request`).
pub struct QueryParams<T>(pub T);

impl<S, T> FromRequestParts<S> for QueryParams<T>
where
    T: DeserializeOwned + Send,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Query::<T>::from_request_parts(parts, state).await {
            Ok(Query(val)) => Ok(Self(val)),
            Err(rejection) => {
                let msg = match rejection {
                    QueryRejection::FailedToDeserializeQueryString(err) => err.to_string(),
                    other => other.body_text(),
                };
                Err(ApiError(SubError::invalid_input(
                    "INVALID_QUERY_PARAMS",
                    msg,
                )))
            }
        }
    }
}

/// Path extractor that maps path parameter errors into `ApiErrorEnvelope` (`400 Bad Request`).
pub struct PathParam<T>(pub T);

impl<S, T> FromRequestParts<S> for PathParam<T>
where
    T: DeserializeOwned + Send,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Path::<T>::from_request_parts(parts, state).await {
            Ok(Path(val)) => Ok(Self(val)),
            Err(rejection) => {
                let msg = match rejection {
                    PathRejection::FailedToDeserializePathParams(err) => err.to_string(),
                    PathRejection::MissingPathParams(err) => err.to_string(),
                    other => other.body_text(),
                };
                Err(ApiError(SubError::invalid_input("INVALID_PATH_PARAM", msg)))
            }
        }
    }
}
