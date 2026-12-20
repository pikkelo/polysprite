//! Per-call host blob store (`{"$blob": "<id>"}`).
//!
//! Keeps large binary buffers in Rust RAM across storage, CPU kernels, and GPU calls
//! without copying them into a plugin's script heap. Bounded per invocation and cleared on return.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::{KernelError, KernelResult};
use crate::project::is_link;

/// Default per-call host memory cap: 1 GiB.
pub const DEFAULT_MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Opaque wire handle for a host-owned binary buffer (`{"$blob": "<id>"}`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlobHandle {
    #[serde(rename = "$blob")]
    pub id: String,
}

impl BlobHandle {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }

    pub fn to_value(&self) -> Value {
        serde_json::json!({ "$blob": self.id })
    }

    pub fn from_value(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        if obj.len() != 1 {
            return None;
        }
        let id = obj.get("$blob")?.as_str()?;
        if id.is_empty() {
            return None;
        }
        Some(Self { id: id.to_string() })
    }
}

pub fn is_blob_value(v: &Value) -> bool {
    BlobHandle::from_value(v).is_some()
}

/// Scoped per-call binary buffer table with an explicit total byte limit.
#[derive(Debug)]
pub struct BlobStore {
    max_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    items: HashMap<String, Arc<Vec<u8>>>,
}

impl Default for BlobStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BlobStore {
    pub fn new() -> Self {
        Self::with_limit(DEFAULT_MAX_BYTES)
    }

    pub fn with_limit(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            next_id: 1,
            items: HashMap::new(),
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn check_capacity(&self, add: usize) -> KernelResult<()> {
        let next = self.used_bytes.checked_add(add);
        if next.map(|n| n > self.max_bytes).unwrap_or(true) {
            return Err(KernelError::out_of_memory(format!(
                "Blob store limit exceeded ({} bytes cap).",
                self.max_bytes
            )));
        }
        Ok(())
    }

    /// Insert owned bytes and return an opaque `BlobHandle`.
    pub fn insert(&mut self, bytes: impl Into<Vec<u8>>) -> KernelResult<BlobHandle> {
        self.insert_shared(Arc::new(bytes.into()))
    }

    /// Insert an already-shared buffer with zero copy and return an opaque `BlobHandle`.
    pub fn insert_shared(&mut self, bytes: Arc<Vec<u8>>) -> KernelResult<BlobHandle> {
        let size = bytes.len();
        self.check_capacity(size)?;
        let id = format!("b{}", self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        self.used_bytes += size;
        self.items.insert(id.clone(), bytes);
        Ok(BlobHandle { id })
    }

    /// Load a regular file (never a symlink/junction) into the store, checking budget first.
    pub fn from_file(&mut self, path: &Path) -> KernelResult<BlobHandle> {
        if is_link(path) {
            return Err(KernelError::bad_request("Refused to read blob from a link."));
        }
        let meta = fs::metadata(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                KernelError::not_found(format!("Blob source file not found: {}", path.display()))
            } else {
                KernelError::from_io(&e, Some(path), None)
            }
        })?;
        if !meta.is_file() {
            return Err(KernelError::bad_request("Blob source is not a file."));
        }
        let file_len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
        self.check_capacity(file_len)?;
        let bytes = fs::read(path).map_err(|e| KernelError::from_io(&e, Some(path), None))?;
        self.insert(bytes)
    }

    /// Borrow a blob's bytes with zero copy.
    pub fn get(&self, id: &str) -> KernelResult<&[u8]> {
        self.items
            .get(id)
            .map(|b| b.as_slice())
            .ok_or_else(|| KernelError::not_found(format!("Unknown or released blob '{id}'.")))
    }

    pub fn get_handle(&self, handle: &BlobHandle) -> KernelResult<&[u8]> {
        self.get(&handle.id)
    }

    /// Clone the `Arc` pointer to share bytes across threads without copying memory.
    pub fn get_shared(&self, id: &str) -> KernelResult<Arc<Vec<u8>>> {
        self.items
            .get(id)
            .cloned()
            .ok_or_else(|| KernelError::not_found(format!("Unknown or released blob '{id}'.")))
    }

    pub fn size(&self, id: &str) -> KernelResult<usize> {
        self.get(id).map(|b| b.len())
    }

    /// Release one handle immediately and reclaim its quota.
    pub fn drop_handle(&mut self, id: &str) -> bool {
        if let Some(buf) = self.items.remove(id) {
            self.used_bytes = self.used_bytes.saturating_sub(buf.len());
            true
        } else {
            false
        }
    }

    /// Release all handles at the end of an action invocation.
    pub fn clear(&mut self) {
        self.items.clear();
        self.used_bytes = 0;
    }
}

/// Hand the blob handles inside `val` from `src` (the caller's store) to `dst` (the callee's), zero
/// copy, rewriting them to the callee's ids. `reverse` maps callee ids back to the caller's.
pub fn transfer_forward(
    val: &mut Value,
    src: &BlobStore,
    dst: &mut BlobStore,
    forward: &mut HashMap<String, String>,
    reverse: &mut HashMap<String, String>,
) -> KernelResult<()> {
    if let Some(handle) = BlobHandle::from_value(val) {
        let id = match forward.get(&handle.id) {
            Some(mapped) => mapped.clone(),
            None => {
                let new_handle = dst.insert_shared(src.get_shared(&handle.id)?)?;
                forward.insert(handle.id.clone(), new_handle.id.clone());
                reverse.insert(new_handle.id.clone(), handle.id);
                new_handle.id
            }
        };
        *val = BlobHandle::new(id).to_value();
        return Ok(());
    }
    match val {
        Value::Array(arr) => {
            for item in arr {
                transfer_forward(item, src, dst, forward, reverse)?;
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                transfer_forward(v, src, dst, forward, reverse)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Hand the blob handles inside a callee's answer back to the caller's store: handles the caller
/// passed in get their old ids, new ones are added to `parent`.
pub fn transfer_back(
    val: &mut Value,
    child: &BlobStore,
    parent: &mut BlobStore,
    reverse: &HashMap<String, String>,
) -> KernelResult<()> {
    let mut added: HashMap<String, String> = HashMap::new();
    transfer_back_inner(val, child, parent, reverse, &mut added)
}

fn transfer_back_inner(
    val: &mut Value,
    child: &BlobStore,
    parent: &mut BlobStore,
    reverse: &HashMap<String, String>,
    added: &mut HashMap<String, String>,
) -> KernelResult<()> {
    if let Some(handle) = BlobHandle::from_value(val) {
        let id = if let Some(orig) = reverse.get(&handle.id).filter(|o| parent.get_shared(o).is_ok()) {
            orig.clone()
        } else if let Some(mapped) = added.get(&handle.id) {
            mapped.clone()
        } else {
            let new_handle = parent.insert_shared(child.get_shared(&handle.id)?)?;
            added.insert(handle.id.clone(), new_handle.id.clone());
            new_handle.id
        };
        *val = BlobHandle::new(id).to_value();
        return Ok(());
    }
    match val {
        Value::Array(arr) => {
            for item in arr {
                transfer_back_inner(item, child, parent, reverse, added)?;
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                transfer_back_inner(v, child, parent, reverse, added)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;

    #[test]
    fn handle_json_wire_format() {
        let h = BlobHandle::new("b7");
        let v = h.to_value();
        assert_eq!(v, serde_json::json!({"$blob": "b7"}));
        assert!(is_blob_value(&v));
        assert_eq!(BlobHandle::from_value(&v), Some(h));
        assert!(!is_blob_value(&serde_json::json!({"$blob": "b7", "extra": 1})));
        assert!(!is_blob_value(&serde_json::json!({"$blob": ""})));
    }

    #[test]
    fn insert_get_drop_clear_and_budget() {
        let mut store = BlobStore::with_limit(16);
        let h1 = store.insert(vec![1u8; 10]).unwrap();
        assert_eq!(store.size(&h1.id).unwrap(), 10);
        assert_eq!(store.get(&h1.id).unwrap(), &[1u8; 10]);
        assert_eq!(store.used_bytes(), 10);

        // Exceeding cap fails with out_of_memory (507) without altering existing entries.
        let err = store.insert(vec![2u8; 7]).unwrap_err();
        assert_eq!(err.code, ErrorCode::OutOfMemory);
        assert_eq!(err.status, 507);
        assert_eq!(store.used_bytes(), 10);

        // Dropping reclaims quota immediately.
        assert!(store.drop_handle(&h1.id));
        assert!(!store.drop_handle(&h1.id));
        assert_eq!(store.used_bytes(), 0);
        assert_eq!(store.get(&h1.id).unwrap_err().code, ErrorCode::NotFound);

        let h2 = store.insert(vec![3u8; 16]).unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.get_handle(&h2).unwrap().len(), 16);

        store.clear();
        assert!(store.is_empty());
        assert_eq!(store.used_bytes(), 0);
    }

    #[test]
    fn from_file_checks_budget_and_reads_bytes() {
        let dir = std::env::temp_dir().join(format!("ps_blob_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sample.bin");
        fs::write(&file, b"hello blob world").unwrap();

        let mut small = BlobStore::with_limit(8);
        assert_eq!(small.from_file(&file).unwrap_err().code, ErrorCode::OutOfMemory);

        let mut ok = BlobStore::with_limit(64);
        let h = ok.from_file(&file).unwrap();
        assert_eq!(ok.get(&h.id).unwrap(), b"hello blob world");

        let _ = fs::remove_dir_all(&dir);
    }
}
