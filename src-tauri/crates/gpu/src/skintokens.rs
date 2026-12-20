//! SkinTokens runs directly in the existing GPU worker through a private native C ABI.
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigRequest {
    pub model_dir: PathBuf,
    pub mesh_path: PathBuf,
    pub skeleton_path: Option<PathBuf>,
    pub out_path: PathBuf,
    pub humanoid: bool,
    pub beams: u32,
}

extern "C" {
    fn polysprite_skintokens_v1(
        bundle: *const c_char, mesh: *const c_char, skeleton: *const c_char, output: *const c_char,
        humanoid: u32, beams: u32, cancel: extern "C" fn(*mut c_void) -> bool,
        context: *mut c_void, error: *mut c_char, capacity: usize,
    ) -> i32;
}

struct Cancellation<'a> { flag: &'a AtomicBool, start: Instant }
extern "C" fn interrupted(context: *mut c_void) -> bool {
    // Native inference invokes this synchronously on the calling thread only.
    let context = unsafe { &*(context as *const Cancellation<'_>) };
    context.flag.load(Ordering::Relaxed) || context.start.elapsed() > Duration::from_secs(300)
}

fn path_string(path: &Path) -> Result<CString, String> {
    CString::new(path.to_str().ok_or("Rigging paths must be valid Unicode.")?)
        .map_err(|_| "Invalid rigging path.".into())
}

pub fn run(p: RigRequest, cancel: &AtomicBool) -> Result<(), String> {
    if !(1..=32).contains(&p.beams) { return Err("Invalid rigging beam count.".into()); }
    if cancel.load(Ordering::Relaxed) { return Err("cancelled".into()); }
    if !p.mesh_path.is_file() || !p.model_dir.is_dir() || p.skeleton_path.as_ref().is_some_and(|v| !v.is_file()) {
        return Err("The rigging input or models are missing.".into());
    }
    for name in crate::model_check::SKINTOKENS_FILES {
        crate::model_check::check(&p.model_dir.join(name))?;
    }
    let model = path_string(&p.model_dir)?;
    let mesh = path_string(&p.mesh_path)?;
    let skeleton = p.skeleton_path.as_deref().map(path_string).transpose()?;
    let output = path_string(&p.out_path)?;
    let mut context = Cancellation { flag: cancel, start: Instant::now() };
    let mut error = [0u8; 4096];
    // All strings and the cancellation context outlive this synchronous FFI call.
    let status = unsafe {
        polysprite_skintokens_v1(model.as_ptr(), mesh.as_ptr(),
            skeleton.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()), output.as_ptr(),
            u32::from(p.humanoid), p.beams, interrupted, &mut context as *mut _ as *mut c_void,
            error.as_mut_ptr().cast(), error.len())
    };
    if interrupted(&mut context as *mut _ as *mut c_void) || status == 2 {
        let _ = fs::remove_file(&p.out_path);
        return Err(if cancel.load(Ordering::Relaxed) { "cancelled" } else { "Rigging took too long and was stopped." }.into());
    }
    if status == 0 && p.out_path.is_file() { return Ok(()); }
    let length = error.iter().position(|b| *b == 0).unwrap_or(error.len());
    Err(format!("Rigging failed: {}", String::from_utf8_lossy(&error[..length])))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> RigRequest {
        RigRequest { model_dir: PathBuf::new(), mesh_path: PathBuf::new(),
            skeleton_path: None, out_path: PathBuf::new(), humanoid: true, beams: 10 }
    }
    #[test]
    fn linked_native_call_cancels_before_loading_models() {
        let flag = AtomicBool::new(true);
        let mut context = Cancellation { flag: &flag, start: Instant::now() };
        let mut error = [0u8; 128];
        let missing = b"missing\0".as_ptr().cast();
        let status = unsafe { polysprite_skintokens_v1(missing, missing, std::ptr::null(), missing,
            1, 1, interrupted, &mut context as *mut _ as *mut c_void, error.as_mut_ptr().cast(), error.len()) };
        assert_eq!(status, 2);
        assert_eq!(&error[..9], b"cancelled");
    }
    #[test]
    fn cancellation_and_timeout_use_worker_context() {
        let flag = AtomicBool::new(false);
        let mut context = Cancellation { flag: &flag, start: Instant::now() };
        assert!(!interrupted(&mut context as *mut _ as *mut c_void));
        flag.store(true, Ordering::Relaxed);
        assert!(interrupted(&mut context as *mut _ as *mut c_void));
        flag.store(false, Ordering::Relaxed);
        context.start = Instant::now() - Duration::from_secs(301);
        assert!(interrupted(&mut context as *mut _ as *mut c_void));
    }
    #[test]
    fn rejects_invalid_request_before_loading_native_code() {
        let flag = AtomicBool::new(true);
        assert_eq!(run(request(), &flag).unwrap_err(), "cancelled");
        let mut invalid = request(); invalid.beams = 0;
        assert_eq!(run(invalid, &flag).unwrap_err(), "Invalid rigging beam count.");
        flag.store(false, Ordering::Relaxed);
        assert_eq!(run(request(), &flag).unwrap_err(), "The rigging input or models are missing.");
        assert!(path_string(Path::new("bad\0path")).is_err());
    }
}
