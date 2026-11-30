use super::*;

/// JSON error response.
#[derive(Debug)]
pub(super) struct ApiError(pub(super) StatusCode, pub(super) String);
