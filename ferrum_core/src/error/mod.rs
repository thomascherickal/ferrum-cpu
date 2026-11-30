//! Single error type used by every module in ferrum_core.
use std::fmt;

/// Every error `ferrum_core` returns.
#[derive(Debug, Clone, PartialEq)]
pub enum InferError {
    /// A tensor had `got` elements where `expected` were needed.
    ShapeMismatch {
        /// Elements needed.
        expected: usize,
        /// Elements found.
        got: usize,
    },
    /// Two shapes, sizes or lengths that must agree do not (the message says which).
    DimMismatch(String),
    /// A rank-2 tensor was needed; this is the shape found.
    NotAMatrix(Vec<usize>),
    /// A file or stream operation failed.
    Io(String),
    /// A file is not in the expected format (bad GGUF, wrong kind, missing key ...).
    Format(String),
    /// Returned by the CSV loader when a value cannot be parsed.
    ParseError(String),
    /// Training produced a non-finite loss; the weights are no longer usable.
    Diverged(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InferError::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected} elements, got {got}")
            }
            InferError::DimMismatch(m) => write!(f, "dimension mismatch: {m}"),
            InferError::NotAMatrix(s) => write!(f, "expected rank-2 tensor, got shape {s:?}"),
            InferError::Io(m) => write!(f, "i/o error: {m}"),
            InferError::Format(m) => write!(f, "model format error: {m}"),
            InferError::ParseError(m) => write!(f, "parse error: {m}"),
            InferError::Diverged(m) => write!(f, "training diverged: {m}"),
        }
    }
}

impl std::error::Error for InferError {}

impl From<std::io::Error> for InferError {
    fn from(e: std::io::Error) -> Self {
        InferError::Io(e.to_string())
    }
}

impl From<std::num::ParseFloatError> for InferError {
    fn from(e: std::num::ParseFloatError) -> Self {
        InferError::ParseError(e.to_string())
    }
}

/// `Result` with [`InferError`].
pub type Result<T> = std::result::Result<T, InferError>;

#[cfg(test)]
mod tests;
