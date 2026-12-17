use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiErrorEnvelope {
    pub error: ApiErrorBody,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

#[derive(Debug, Error)]
pub enum SubError {
    #[error("invalid input ({code}): {message}")]
    InvalidInput { code: String, message: String },

    #[error("resource not found ({code}): {message}")]
    NotFound { code: String, message: String },

    #[error("payload too large: {message}")]
    PayloadTooLarge { message: String },

    #[error("range not satisfiable: {message}")]
    RangeNotSatisfiable { message: String },

    #[error("unprocessable entity ({code}): {message}")]
    UnprocessableEntity { code: String, message: String },

    #[error("upstream failure ({code}): {message}")]
    UpstreamFailure {
        code: String,
        message: String,
        retryable: bool,
    },

    #[error("service unavailable ({code}): {message}")]
    ServiceUnavailable {
        code: String,
        message: String,
        retryable: bool,
    },

    #[error("operation timed out ({code}): {message}")]
    Timeout { code: String, message: String },

    #[error("internal error ({code}): {message}")]
    Internal { code: String, message: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

impl SubError {
    pub fn invalid_input(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidInput {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn not_found(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::NotFound {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn unprocessable(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::UnprocessableEntity {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn upstream(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self::UpstreamFailure {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    pub fn unavailable(
        code: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
    ) -> Self {
        Self::ServiceUnavailable {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    pub fn timeout(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Timeout {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn internal(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Internal {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn to_http_status_and_envelope(&self) -> (u16, ApiErrorEnvelope) {
        let (status, code, message, retryable) = match self {
            Self::InvalidInput { code, message } => (400, code.clone(), message.clone(), false),
            Self::NotFound { code, message } => (404, code.clone(), message.clone(), false),
            Self::PayloadTooLarge { message } => {
                (413, "PAYLOAD_TOO_LARGE".to_string(), message.clone(), false)
            }
            Self::RangeNotSatisfiable { message } => (
                416,
                "RANGE_NOT_SATISFIABLE".to_string(),
                message.clone(),
                false,
            ),
            Self::UnprocessableEntity { code, message } => {
                (422, code.clone(), message.clone(), false)
            }
            Self::UpstreamFailure {
                code,
                message,
                retryable,
            } => (502, code.clone(), message.clone(), *retryable),
            Self::ServiceUnavailable {
                code,
                message,
                retryable,
            } => (503, code.clone(), message.clone(), *retryable),
            Self::Timeout { code, message } => (504, code.clone(), message.clone(), true),
            Self::Internal { code, message } => (500, code.clone(), message.clone(), false),
            Self::Io(err) => (500, "IO_ERROR".to_string(), err.to_string(), false),
            Self::Serialization(err) => (
                400,
                "SERIALIZATION_ERROR".to_string(),
                err.to_string(),
                false,
            ),
        };

        (
            status,
            ApiErrorEnvelope {
                error: ApiErrorBody {
                    code,
                    message,
                    retryable,
                },
            },
        )
    }
}
