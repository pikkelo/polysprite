//! Domain error types for pure CPU kernels (zero HTTP status codes, zero workspace disk I/O).

use std::fmt;

/// Domain-level error category returned by pure kernel entry points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelErrorKind {
    /// Caller supplied malformed data, out-of-range dimensions, or unsupported options.
    InvalidInput,
    /// Operation conflicts with the current mesh/rig/layer state (e.g., stale vertex count or missing bone).
    Conflict,
    /// Requested clip, part, bone, or sub-resource was not found in the input data.
    NotFound,
    /// Unexpected encoding/processing failure inside a kernel.
    Internal,
}

/// Structured domain error for pure CPU kernel operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelError {
    pub kind: KernelErrorKind,
    pub message: String,
}

impl KernelError {
    pub fn new(kind: KernelErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(KernelErrorKind::InvalidInput, message)
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self::new(KernelErrorKind::Conflict, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(KernelErrorKind::NotFound, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(KernelErrorKind::Internal, message)
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for KernelError {}

impl From<String> for KernelError {
    fn from(message: String) -> Self {
        Self::invalid(message)
    }
}

impl From<&str> for KernelError {
    fn from(message: &str) -> Self {
        Self::invalid(message)
    }
}

impl From<KernelError> for String {
    fn from(err: KernelError) -> Self {
        err.message
    }
}
