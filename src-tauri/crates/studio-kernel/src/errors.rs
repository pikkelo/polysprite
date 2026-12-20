//! Unified error contract for the Studio Kernel.
//!
//! Wire JSON shape:
//! `{"detail": "<plain words>", "code": "busy", "retryable": false, "state_changed": false, ...}`

use std::fmt;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value};

pub const TOO_DEEP: &str = "That's too deep for Windows: use shorter names or fewer folders.";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    BadRequest,
    BadAnswer,
    TooBig,
    Forbidden,
    NotFound,
    Conflict,
    Stale,
    Busy,
    Unsaved,
    NeedsConfirm,
    Declined,
    NoWindow,
    Confirm,
    Cancelled,
    InUse,
    ProjectChanged,
    PendingEdits,
    /// A plugin's call passed a time limit.
    TooLong,
    /// A plugin's call broke its engine (out of memory, a crash, ignoring Stop): the engine is made
    /// again on the next call; the plugin stays on.
    PluginFailed,
    OutOfMemory,
    Unavailable,
    Internal,
    PathTooLong,
}

impl ErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BadRequest => "bad_request",
            Self::BadAnswer => "bad_answer",
            Self::TooBig => "too_big",
            Self::Forbidden => "forbidden",
            Self::NotFound => "not_found",
            Self::Conflict => "conflict",
            Self::Stale => "stale",
            Self::Busy => "busy",
            Self::Unsaved => "unsaved",
            Self::NeedsConfirm => "needs_confirm",
            Self::Declined => "declined",
            Self::NoWindow => "no_window",
            Self::Confirm => "confirm",
            Self::Cancelled => "cancelled",
            Self::InUse => "in_use",
            Self::ProjectChanged => "project_changed",
            Self::PendingEdits => "pending_edits",
            Self::TooLong => "too_long",
            Self::PluginFailed => "plugin_failed",
            Self::OutOfMemory => "out_of_memory",
            Self::Unavailable => "unavailable",
            Self::Internal => "internal",
            Self::PathTooLong => "path_too_long",
        }
    }

    pub const fn default_status(self) -> u16 {
        match self {
            Self::BadRequest | Self::BadAnswer | Self::PathTooLong => 400,
            Self::Forbidden => 403,
            Self::TooBig => 413,
            Self::NotFound => 404,
            Self::Conflict
            | Self::Stale
            | Self::Busy
            | Self::Unsaved
            | Self::NeedsConfirm
            | Self::Declined
            | Self::NoWindow
            | Self::Confirm
            | Self::Cancelled
            | Self::InUse
            | Self::ProjectChanged
            | Self::PendingEdits => 409,
            Self::TooLong => 408,
            Self::OutOfMemory => 507,
            Self::Unavailable => 503,
            Self::Internal | Self::PluginFailed => 500,
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelError {
    pub code: ErrorCode,
    pub status: u16,
    pub message: String,
    pub fix: Option<Value>,
    pub retryable: bool,
    pub state_changed: bool,
    pub extra: Map<String, Value>,
}

pub type KernelResult<T> = Result<T, KernelError>;

impl KernelError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            status: code.default_status(),
            message: message.into(),
            fix: None,
            retryable: false,
            state_changed: false,
            extra: Map::new(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::BadRequest, message)
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Forbidden, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::NotFound, message)
    }

    pub fn stale(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Stale, message).with_retryable(true)
    }

    pub fn busy(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Busy, message).with_retryable(true)
    }

    pub fn unsaved(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Unsaved, message)
    }

    pub fn needs_confirm(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::NeedsConfirm, message)
    }

    pub fn declined(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Declined, message)
    }

    pub fn cancelled(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Cancelled, message)
    }

    pub fn in_use(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InUse, message)
    }

    pub fn out_of_memory(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::OutOfMemory, message)
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Unavailable, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Internal, message)
    }

    pub fn path_too_long(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::PathTooLong, message)
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }

    pub fn with_fix(mut self, fix: Value) -> Self {
        self.fix = Some(fix);
        self
    }

    pub fn with_tool_fix(mut self, tool: &str, args: Value, needs_user_ok: bool) -> Self {
        self.fix = Some(serde_json::json!({
            "tool": tool,
            "args": args,
            "needs_user_ok": needs_user_ok,
        }));
        self
    }

    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    pub fn with_state_changed(mut self, state_changed: bool) -> Self {
        self.state_changed = state_changed;
        self
    }

    pub fn with_field(self, field: impl Into<String>) -> Self {
        self.with_extra("field", Value::String(field.into()))
    }

    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// Render the single standard wire error object.
    pub fn to_json(&self, log_id: Option<&str>) -> Value {
        let mut out = Map::new();
        out.insert("detail".into(), Value::String(self.message.clone()));
        out.insert("code".into(), Value::String(self.code.as_str().into()));
        out.insert("retryable".into(), Value::Bool(self.retryable));
        out.insert("state_changed".into(), Value::Bool(self.state_changed));
        if let Some(fix) = &self.fix {
            out.insert("fix".into(), fix.clone());
        }
        if let Some(id) = log_id.filter(|s| !s.is_empty()) {
            out.insert("log_id".into(), Value::String(id.to_string()));
        }
        for (k, v) in &self.extra {
            out.insert(k.clone(), v.clone());
        }
        Value::Object(out)
    }

    /// Translate an `io::Error` into either `path_too_long` or `internal`.
    pub fn from_io(err: &io::Error, path: Option<&Path>, log_id: Option<&str>) -> Self {
        if is_path_too_long(err, path) {
            let mut e = Self::path_too_long(TOO_DEEP)
                .with_extra("exception", Value::String(err.to_string()));
            if let Some(id) = log_id {
                e = e.with_extra("log_id", Value::String(id.to_string()));
            }
            return e;
        }
        let mut e = Self::internal("Something went wrong in the app. The details are in the log.")
            .with_extra("exception", Value::String(err.to_string()));
        if let Some(id) = log_id {
            e = e.with_extra("log_id", Value::String(id.to_string()));
        }
        e
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code.as_str(), self.message)
    }
}

impl std::error::Error for KernelError {}

impl Serialize for KernelError {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_json(None).serialize(serializer)
    }
}

/// Detect Windows and POSIX path-too-long OS errors (including Win32 error 206 and error 3 on long paths).
pub fn is_path_too_long(err: &io::Error, path: Option<&Path>) -> bool {
    const WIN_ERROR_PATH_NOT_FOUND: i32 = 3;
    const WIN_ERROR_FILENAME_EXCED_RANGE: i32 = 206;
    const POSIX_ENAMETOOLONG_LINUX: i32 = 36;
    const POSIX_ENAMETOOLONG_MACOS: i32 = 63;

    if let Some(raw) = err.raw_os_error() {
        if raw == WIN_ERROR_FILENAME_EXCED_RANGE {
            return true;
        }
        #[cfg(not(windows))]
        if raw == POSIX_ENAMETOOLONG_LINUX || raw == POSIX_ENAMETOOLONG_MACOS {
            return true;
        }
        #[cfg(windows)]
        let _ = (POSIX_ENAMETOOLONG_LINUX, POSIX_ENAMETOOLONG_MACOS);
        if raw == WIN_ERROR_PATH_NOT_FOUND {
            if let Some(p) = path {
                if p.to_string_lossy().chars().count() >= 260 {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn default_statuses_cover_all_contract_codes() {
        assert_eq!(ErrorCode::BadRequest.default_status(), 400);
        assert_eq!(ErrorCode::Forbidden.default_status(), 403);
        assert_eq!(ErrorCode::NotFound.default_status(), 404);
        assert_eq!(ErrorCode::Stale.default_status(), 409);
        assert_eq!(ErrorCode::Busy.default_status(), 409);
        assert_eq!(ErrorCode::Unsaved.default_status(), 409);
        assert_eq!(ErrorCode::NeedsConfirm.default_status(), 409);
        assert_eq!(ErrorCode::Declined.default_status(), 409);
        assert_eq!(ErrorCode::OutOfMemory.default_status(), 507);
        assert_eq!(ErrorCode::Unavailable.default_status(), 503);
        assert_eq!(ErrorCode::Internal.default_status(), 500);
        assert_eq!(ErrorCode::PathTooLong.default_status(), 400);
        assert_eq!(ErrorCode::TooLong.default_status(), 408);
        assert_eq!(ErrorCode::TooLong.as_str(), "too_long");
        assert_eq!(ErrorCode::PluginFailed.default_status(), 500);
        assert_eq!(ErrorCode::PluginFailed.as_str(), "plugin_failed");
    }

    #[test]
    fn wire_json_shape_matches_contract() {
        let err = KernelError::busy("Wait for current job.")
            .with_tool_fix("get_state", serde_json::json!({}), false)
            .with_field("project")
            .with_state_changed(true);
        let v = err.to_json(Some("req-42"));
        assert_eq!(v["detail"], "Wait for current job.");
        assert_eq!(v["code"], "busy");
        assert_eq!(v["retryable"], true);
        assert_eq!(v["state_changed"], true);
        assert_eq!(v["field"], "project");
        assert_eq!(v["log_id"], "req-42");
        assert_eq!(v["fix"]["tool"], "get_state");
        assert_eq!(v["fix"]["needs_user_ok"], false);

        let serialized = serde_json::to_value(&err).unwrap();
        assert_eq!(serialized["code"], "busy");
        assert!(serialized.get("log_id").is_none());
    }

    #[test]
    fn detects_path_too_long_from_os_error() {
        let e206 = io::Error::from_raw_os_error(206);
        let mapped = KernelError::from_io(&e206, None, Some("r1"));
        assert_eq!(mapped.code, ErrorCode::PathTooLong);
        assert_eq!(mapped.status, 400);
        assert_eq!(mapped.message, TOO_DEEP);
        assert_eq!(mapped.extra["log_id"], "r1");

        let deep = PathBuf::from(format!("C:/{}leaf.png", "a/".repeat(140)));
        let e3 = io::Error::from_raw_os_error(3);
        assert_eq!(
            KernelError::from_io(&e3, Some(&deep), Some("r2")).code,
            ErrorCode::PathTooLong
        );

        let short = PathBuf::from("C:/x.png");
        assert_eq!(
            KernelError::from_io(&e3, Some(&short), Some("r3")).code,
            ErrorCode::Internal
        );
    }
}
