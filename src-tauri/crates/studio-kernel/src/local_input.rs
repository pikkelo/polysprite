//! Checked file arguments for direct import actions.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;

use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::project::{is_link, is_reserved_windows_name};

const LOCAL_FILE: &str = "x-local-file-extension";

pub(crate) fn fields(schema: Option<&Value>) -> impl Iterator<Item = (&str, &Value, &Value)> {
    schema.and_then(|schema| schema.get("properties")).and_then(Value::as_object)
        .into_iter().flatten()
        .filter_map(|(field, schema)| Some((field.as_str(), schema, schema.get(LOCAL_FILE)?)))
}

fn local_only(field: &str) -> KernelError {
    KernelError::bad_request("Use a file on this PC (network and device paths are not supported).")
        .with_field(field)
}

fn network_or_device(raw: &str) -> bool {
    raw.chars().any(char::is_control)
        || raw.as_bytes().get(..2).is_some_and(|prefix| {
            prefix.iter().all(|b| matches!(*b, b'/' | b'\\'))
        })
}

#[cfg(windows)]
fn remote_drive(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;
    const DRIVE_REMOTE: u32 = 4;
    let root = path.ancestors().last().filter(|p| p.has_root()).unwrap_or(path);
    let root: Vec<u16> = root.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // GetDriveTypeW reads the drive type for this NUL-terminated root, without opening the file.
    unsafe { GetDriveTypeW(root.as_ptr()) == DRIVE_REMOTE }
}

#[cfg(not(windows))]
fn remote_drive(_path: &Path) -> bool { false }

pub(crate) fn resolve(raw: &str, field: &str, extension: &str) -> KernelResult<PathBuf> {
    let text = raw.trim().trim_matches('"');
    if network_or_device(text) {
        return Err(local_only(field));
    }
    let expanded = if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\")) {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
        PathBuf::from(home.unwrap_or_default()).join(rest)
    } else {
        PathBuf::from(text)
    };
    let path = std::path::absolute(expanded)
        .map_err(|_| KernelError::bad_request("Enter a local file path.").with_field(field))?;
    if network_or_device(&path.to_string_lossy()) || remote_drive(&path)
        || path.components().any(|component| matches!(component, Component::Normal(name)
            if name.to_string_lossy().contains(':')
                || is_reserved_windows_name(name.to_string_lossy().trim_end_matches([' ', '.']))))
    {
        return Err(local_only(field));
    }
    if !path.extension().and_then(|ext| ext.to_str())
        .is_some_and(|ext| extension.strip_prefix('.').is_some_and(|expected| ext.eq_ignore_ascii_case(expected)))
    {
        return Err(KernelError::bad_request(format!("Choose a {extension} file.")).with_field(field));
    }
    // Check parents before the file so metadata operations cannot follow a linked directory.
    for ancestor in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        if is_link(ancestor) {
            return Err(local_only(field));
        }
    }
    if !path.is_file() {
        return Err(KernelError::bad_request(format!("No such file: {text}")).with_field(field));
    }
    Ok(path)
}

pub(crate) fn read(path: &Path, field: &str, limit: usize) -> KernelResult<Vec<u8>> {
    let too_big = || KernelError::new(ErrorCode::TooBig, "Binary action arguments exceed 64 MiB limit.")
        .with_field(field);
    let cannot_read = || KernelError::bad_request("Cannot read the selected file.").with_field(field);
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file: File = options.open(path).map_err(|_| cannot_read())?;
    let meta = file.metadata().map_err(|_| cannot_read())?;
    if !meta.is_file() || is_link(path) {
        return Err(local_only(field));
    }
    if meta.len() > limit as u64 {
        return Err(too_big());
    }
    let mut bytes = Vec::new();
    file.take((limit + 1) as u64).read_to_end(&mut bytes).map_err(|_| cannot_read())?;
    if bytes.len() > limit {
        return Err(too_big());
    }
    Ok(bytes)
}
