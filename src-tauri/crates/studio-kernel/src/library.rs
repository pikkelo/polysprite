//! Strictly read-only cross-project `Library` scanner and typed asset manifest (Section 3.5).
//!
//! Zero domain methods: only `projects(kind_filter, asset_type_filter)`, `info(project_path)`,
//! and `read_asset(project_path, asset_id)` (plus `read_asset_blob`).
//! Skips `.polysprite/`, all dotfiles/dotdirs, and all symlinks/junctions.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::artifacts;
use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{KernelError, KernelResult};
use crate::project::{
    is_link, list_variants, name_of_rel, parent_rel, read_doc, safe_rel_posix, EntryKind,
    ProjectDoc, ProjectStore, PROJECT_FILE,
};
use crate::registry::Registry;
use crate::storage::ext_of;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetEntry {
    pub id: String,
    #[serde(rename = "type")]
    pub asset_type: String,
    pub label: String,
    pub variant: Option<String>,
    pub rel_path: String,
    pub url: String,
    #[serde(default)]
    pub meta: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VariantSummary {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub meta: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectSummary {
    pub name: String,
    pub path: String,
    pub folder: String,
    pub title: String,
    pub kind: String,
    pub available: bool,
    pub requires_plugin: Option<String>,
    pub stage: String,
    pub mtime: f64,
    pub thumb_url: Option<String>,
    pub active_variant: Option<String>,
    pub variants: Vec<VariantSummary>,
    pub assets: Vec<AssetEntry>,
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Optional plugin-provided override returned by a `ProjectKind.summarize` callback.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CustomSummary {
    pub stage: Option<String>,
    pub thumb_asset_id: Option<String>,
    pub variants: Option<Vec<VariantSummary>>,
    pub assets: Option<Vec<AssetEntry>>,
    pub meta: Option<Map<String, Value>>,
}

pub type Summarizer<'a> = dyn Fn(&Path, &str, &ProjectDoc) -> KernelResult<Option<CustomSummary>> + 'a;

/// Build the canonical `/api/lite/library/asset?project=...&id=...` URL.
pub fn asset_url(project_path: &str, asset_id: &str) -> String {
    let enc_proj = utf8_percent_encode(project_path, NON_ALPHANUMERIC).to_string();
    let enc_id = utf8_percent_encode(asset_id, NON_ALPHANUMERIC).to_string();
    format!("/api/lite/library/asset?project={enc_proj}&id={enc_id}")
}

/// Generic MIME-like asset type inferred purely from file extension.
pub fn infer_asset_type(rel_path: &str) -> &'static str {
    match ext_of(rel_path).as_str() {
        ".png" | ".apng" => "image/png",
        ".jpg" | ".jpeg" => "image/jpeg",
        ".webp" => "image/webp",
        ".gif" => "image/gif",
        ".svg" => "image/svg+xml",
        ".bmp" => "image/bmp",
        ".tif" | ".tiff" => "image/tiff",
        ".json" => "application/json",
        ".txt" | ".log" => "text/plain",
        ".md" => "text/markdown",
        ".html" | ".htm" => "text/html",
        ".css" => "text/css",
        ".js" | ".mjs" => "text/javascript",
        ".xml" => "application/xml",
        ".yaml" | ".yml" => "application/yaml",
        ".toml" => "application/toml",
        ".gltf" => "model/gltf+json",
        ".obj" => "model/obj",
        ".stl" => "model/stl",
        ".ogg" => "audio/ogg",
        ".wav" => "audio/wav",
        ".mp3" => "audio/mpeg",
        ".flac" => "audio/flac",
        ".mp4" => "video/mp4",
        ".webm" => "video/webm",
        ".zip" => "application/zip",
        _ => "application/octet-stream",
    }
}

fn asset_type_matches(actual: &str, filter: &str) -> bool {
    let f = filter.trim().to_ascii_lowercase();
    if f.is_empty() || f == "*" {
        return true;
    }
    let a = actual.to_ascii_lowercase();
    if let Some(prefix) = f.strip_suffix("/*") {
        a.starts_with(&format!("{prefix}/"))
    } else {
        a == f
    }
}

#[derive(Clone, Debug)]
pub struct Library {
    pub store: ProjectStore,
}

impl Library {
    pub fn new(projects_root: PathBuf) -> Self {
        Self {
            store: ProjectStore::new(projects_root),
        }
    }

    pub fn from_store(store: ProjectStore) -> Self {
        Self { store }
    }

    /// Scan all projects under `projects/`, optionally filtering by `kind` and/or `asset_type`.
    /// Returns summaries sorted newest `mtime` first.
    pub fn projects(
        &self,
        registry: Option<&Registry>,
        kind_filter: Option<&str>,
        asset_type_filter: Option<&str>,
    ) -> KernelResult<Vec<ProjectSummary>> {
        self.projects_with_summarizer(registry, kind_filter, asset_type_filter, None)
    }

    pub fn projects_with_summarizer(
        &self,
        registry: Option<&Registry>,
        kind_filter: Option<&str>,
        asset_type_filter: Option<&str>,
        summarizer: Option<&Summarizer<'_>>,
    ) -> KernelResult<Vec<ProjectSummary>> {
        let want_kind = kind_filter.map(|s| s.trim()).filter(|s| !s.is_empty());
        let want_asset = asset_type_filter.map(|s| s.trim()).filter(|s| !s.is_empty());

        let mut out = Vec::new();
        for entry in self.store.walk_visible() {
            if entry.kind != EntryKind::Project {
                continue;
            }
            let Ok(doc) = read_doc(&entry.abs_path) else {
                continue;
            };
            if let Some(k) = want_kind {
                if doc.kind != k {
                    continue;
                }
            }
            let summary = summarize_project(
                &entry.abs_path,
                &entry.rel_path,
                &doc,
                registry,
                summarizer,
            )?;
            if let Some(af) = want_asset {
                if !summary
                    .assets
                    .iter()
                    .any(|a| asset_type_matches(&a.asset_type, af))
                {
                    continue;
                }
            }
            out.push(summary);
        }
        out.sort_by(|a, b| {
            b.mtime
                .partial_cmp(&a.mtime)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
        });
        Ok(out)
    }

    /// Inspect one project by its relative path (strictly read-only and path-fenced).
    pub fn info(
        &self,
        registry: Option<&Registry>,
        project_path: &str,
    ) -> KernelResult<ProjectSummary> {
        self.info_with_summarizer(registry, project_path, None)
    }

    pub fn info_with_summarizer(
        &self,
        registry: Option<&Registry>,
        project_path: &str,
        summarizer: Option<&Summarizer<'_>>,
    ) -> KernelResult<ProjectSummary> {
        let dir = self.store.project_folder(project_path)?;
        let actual_path = self.store.path_of(&dir);
        let doc = read_doc(&dir)?;
        summarize_project(&dir, &actual_path, &doc, registry, summarizer)
    }

    /// Read raw bytes of an asset declared in `project_path`'s asset manifest (strictly read-only).
    pub fn read_asset(
        &self,
        registry: Option<&Registry>,
        project_path: &str,
        asset_id: &str,
    ) -> KernelResult<Vec<u8>> {
        self.read_asset_with_summarizer(registry, project_path, asset_id, None)
    }

    pub fn read_asset_with_summarizer(
        &self,
        registry: Option<&Registry>,
        project_path: &str,
        asset_id: &str,
        summarizer: Option<&Summarizer<'_>>,
    ) -> KernelResult<Vec<u8>> {
        let dir = self.store.project_folder(project_path)?;
        let actual_path = self.store.path_of(&dir);
        let doc = read_doc(&dir)?;
        let summary = summarize_project(&dir, &actual_path, &doc, registry, summarizer)?;
        let asset = summary
            .assets
            .iter()
            .find(|a| a.id == asset_id)
            .ok_or_else(|| {
                KernelError::not_found(format!(
                    "Asset '{asset_id}' not found in project '{actual_path}'."
                ))
                .with_field("id")
            })?;
        let target = safe_asset_path(&dir, &asset.rel_path)?;
        fs::read(&target).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                KernelError::not_found(format!(
                    "Asset file '{}' is missing from '{actual_path}'.",
                    asset.rel_path
                ))
            } else {
                KernelError::from_io(&e, Some(&target), None)
            }
        })
    }

    /// Read a library asset directly into a per-call `BlobStore`.
    pub fn read_asset_blob(
        &self,
        registry: Option<&Registry>,
        project_path: &str,
        asset_id: &str,
        blobs: &mut BlobStore,
    ) -> KernelResult<BlobHandle> {
        let bytes = self.read_asset(registry, project_path, asset_id)?;
        blobs.insert(bytes)
    }
}

// -------------------------------------------------------------------------------------------------
// Generic summary & asset scanning

fn safe_asset_path(project_dir: &Path, rel_posix: &str) -> KernelResult<PathBuf> {
    let parts = safe_rel_posix(rel_posix)?;
    let mut cur = project_dir.to_path_buf();
    for part in parts {
        cur.push(part);
        if is_link(&cur) {
            return Err(KernelError::forbidden(format!(
                "Asset path '{rel_posix}' passes through a link."
            )));
        }
    }
    if !cur.is_file() {
        return Err(KernelError::not_found(format!(
            "Asset path '{rel_posix}' is not a regular file."
        )));
    }
    Ok(cur)
}

fn summarize_project(
    project_dir: &Path,
    rel_path: &str,
    doc: &ProjectDoc,
    registry: Option<&Registry>,
    summarizer: Option<&Summarizer<'_>>,
) -> KernelResult<ProjectSummary> {
    let (available, requires_plugin) = match registry {
        Some(reg) if !reg.kinds.is_empty() => {
            if reg.kinds.contains_key(&doc.kind) {
                (true, None)
            } else {
                (false, Some(doc.kind.clone()))
            }
        }
        _ => (true, None),
    };

    let mtime = fs::metadata(project_dir.join(PROJECT_FILE))
        .or_else(|_| fs::metadata(project_dir))
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs_f64() * 1000.0).round() / 1000.0)
        .unwrap_or(0.0);

    let custom = match summarizer {
        Some(f) => f(project_dir, rel_path, doc)?,
        None => None,
    };

    let variants = match custom.as_ref().and_then(|c| c.variants.clone()) {
        Some(v) => v,
        None => scan_variants(project_dir, doc),
    };

    let assets = match custom.as_ref().and_then(|c| c.assets.clone()) {
        Some(mut list) => {
            for a in &mut list {
                let _ = safe_rel_posix(&a.rel_path)?;
                if a.url.is_empty() {
                    a.url = asset_url(rel_path, &a.id);
                }
            }
            list
        }
        None => scan_generic_assets(project_dir, rel_path),
    };

    let stage = match custom.as_ref().and_then(|c| c.stage.clone()) {
        Some(s) => s,
        None => derive_stage(project_dir, doc, registry),
    };

    let thumb_url = if let Some(tid) = custom.as_ref().and_then(|c| c.thumb_asset_id.as_deref()) {
        Some(asset_url(rel_path, tid))
    } else if assets.iter().any(|a| a.id == "thumb") {
        Some(asset_url(rel_path, "thumb"))
    } else {
        assets
            .iter()
            .find(|a| a.asset_type.starts_with("image/"))
            .map(|a| a.url.clone())
    };

    let meta = custom
        .and_then(|c| c.meta)
        .unwrap_or_default();

    Ok(ProjectSummary {
        name: name_of_rel(rel_path).to_string(),
        path: rel_path.to_string(),
        folder: parent_rel(rel_path).to_string(),
        title: if doc.title.is_empty() {
            name_of_rel(rel_path).to_string()
        } else {
            doc.title.clone()
        },
        kind: doc.kind.clone(),
        available,
        requires_plugin,
        stage,
        mtime,
        thumb_url,
        active_variant: doc.active_variant.clone(),
        variants,
        assets,
        meta,
    })
}

fn scan_variants(project_dir: &Path, doc: &ProjectDoc) -> Vec<VariantSummary> {
    let mut map: BTreeMap<String, VariantSummary> = BTreeMap::new();
    if let Some(obj) = doc.data.get("variants").and_then(|v| v.as_object()) {
        for (vid, val) in obj {
            let vmeta = val.as_object().cloned().unwrap_or_default();
            let vname = vmeta
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or(vid.as_str())
                .to_string();
            map.insert(
                vid.clone(),
                VariantSummary {
                    id: vid.clone(),
                    name: vname,
                    meta: vmeta,
                },
            );
        }
    }
    for vid in list_variants(project_dir) {
        map.entry(vid.clone()).or_insert_with(|| VariantSummary {
            id: vid.clone(),
            name: if vid == "default" {
                "Default".to_string()
            } else {
                vid
            },
            meta: Map::new(),
        });
    }
    map.into_values().collect()
}

fn scan_generic_assets(project_dir: &Path, project_path: &str) -> Vec<AssetEntry> {
    let mut assets = Vec::new();

    // 1) `<project>/data/<owner>/...`
    let data_dir = project_dir.join("data");
    if data_dir.is_dir() && !is_link(&data_dir) {
        let mut files = Vec::new();
        walk_non_dot(&data_dir, "", &mut files);
        for rel in files {
            let id = format!("data/{rel}");
            let full_rel = format!("data/{rel}");
            let label = rel.rsplit('/').next().unwrap_or(&rel).to_string();
            assets.push(AssetEntry {
                url: asset_url(project_path, &id),
                id,
                asset_type: infer_asset_type(&full_rel).to_string(),
                label,
                variant: None,
                rel_path: full_rel,
                meta: Map::new(),
            });
        }
    }

    // 2) `<project>/variants/<vid>/<owner>/...`
    for vid in list_variants(project_dir) {
        let vdir = project_dir.join("variants").join(&vid);
        let mut files = Vec::new();
        walk_non_dot(&vdir, "", &mut files);
        for rel in files {
            let id = format!("variant:{vid}/{rel}");
            let full_rel = format!("variants/{vid}/{rel}");
            let label = format!("{vid}: {}", rel.rsplit('/').next().unwrap_or(&rel));
            assets.push(AssetEntry {
                url: asset_url(project_path, &id),
                id,
                asset_type: infer_asset_type(&full_rel).to_string(),
                label,
                variant: Some(vid.clone()),
                rel_path: full_rel,
                meta: Map::new(),
            });
        }
    }

    assets
}

fn walk_non_dot(dir: &Path, rel: &str, out: &mut Vec<String>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = rd
        .flatten()
        .filter_map(|e| Some((e.file_name().to_str()?.to_string(), e.path())))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, p) in entries {
        if name.starts_with('.') || is_link(&p) {
            continue;
        }
        let cur = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if p.is_dir() {
            walk_non_dot(&p, &cur, out);
        } else if p.is_file() {
            out.push(cur);
        }
    }
}

fn derive_stage(project_dir: &Path, doc: &ProjectDoc, registry: Option<&Registry>) -> String {
    let Some(reg) = registry else {
        return "Empty".to_string();
    };
    let Ok(eval) = artifacts::evaluate(reg, project_dir, doc, doc.active_variant.as_deref()) else {
        return "Empty".to_string();
    };
    let mut stage = "Empty".to_string();
    for id in &reg.artifact_order {
        if let Some(st) = eval.artifacts.get(id) {
            if st.present {
                stage = st.label.clone();
            }
        }
    }
    stage
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;
    use crate::registry::{ProjectKind, Screen, ScreenLayout, ScreenView};

    #[test]
    fn library_scans_filters_reads_assets_and_skips_hidden_polysprite() {
        let dir = std::env::temp_dir().join(format!("ps_lib_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ProjectStore::new(dir.join("projects")).with_max_folder_path(2000);
        store.create_folder("", "Heroes").unwrap();

        let p1 = store.create("unit", true, Some("Knight"), "Heroes").unwrap();
        fs::create_dir_all(p1.dir.join("data/kit")).unwrap();
        fs::write(p1.dir.join("data/kit/preview.png"), b"\x89PNGpreview").unwrap();
        fs::create_dir_all(p1.dir.join("variants/default/kit")).unwrap();
        fs::write(p1.dir.join("variants/default/kit/mesh.gltf"), b"{}").unwrap();
        // Hidden .polysprite files must NEVER appear in library assets.
        fs::create_dir_all(p1.dir.join(".polysprite/undo")).unwrap();
        fs::write(p1.dir.join(".polysprite/undo/secret.png"), b"hidden").unwrap();

        let p2 = store.create("foreign_kind", false, Some("Board"), "").unwrap();
        fs::create_dir_all(p2.dir.join("data/board")).unwrap();
        fs::write(p2.dir.join("data/board/map.json"), b"{\"grid\":8}").unwrap();

        let mut reg = Registry::new();
        reg.register_screen(Screen {
            id: "edit".into(),
            label: "Edit".into(),
            layout: ScreenLayout::Workbench,
            view: ScreenView::Script,
            kinds: None,
            order: 10,
            primary: false,
            owner: "plugin:kit".into(),
            slots: vec![],
            cards: vec![],
            results: None,
            doing: String::new(),
            making: String::new(),
        })
        .unwrap();
        reg.register_kind(ProjectKind {
            id: "unit".into(),
            label: "Unit".into(),
            plural: "Units".into(),
            new_label: "New Unit".into(),
            owner: "plugin:kit".into(),
            doc: String::new(),
            primary_screens: vec!["edit".into()],
            default_screen: "edit".into(),
            uses_variants: true,
            variant_label: "Variant".into(),
            init_data_fn: None,
            protected_variants: Default::default(),
            hydrate_data_fn: None,
            init_variant_fn: None,
            summarize_fn: None,
            export_fn: None,
        })
        .unwrap();

        let lib = Library::from_store(store);

        // Scan all projects: unknown kind stays verbatim with available=false.
        let all = lib.projects(Some(&reg), None, None).unwrap();
        assert_eq!(all.len(), 2);
        let knight = all.iter().find(|p| p.path == "Heroes/Knight").unwrap();
        let board = all.iter().find(|p| p.path == "Board").unwrap();
        assert!(knight.available && knight.requires_plugin.is_none());
        assert!(!board.available && board.requires_plugin.as_deref() == Some("foreign_kind"));
        assert!(!knight.assets.iter().any(|a| a.rel_path.contains(".polysprite")));
        assert_eq!(knight.variants.len(), 1);
        assert_eq!(knight.variants[0].id, "default");

        // Filter by kind and by asset type (exact + wildcard).
        let only_unit = lib.projects(Some(&reg), Some("unit"), None).unwrap();
        assert_eq!(only_unit.len(), 1);
        let only_images = lib.projects(Some(&reg), None, Some("image/*")).unwrap();
        assert_eq!(only_images.len(), 1);
        assert_eq!(only_images[0].path, "Heroes/Knight");
        let only_json = lib
            .projects(Some(&reg), None, Some("application/json"))
            .unwrap();
        assert_eq!(only_json.len(), 1);
        assert_eq!(only_json[0].path, "Board");

        // Read asset bytes and blob handle.
        let raw = lib
            .read_asset(Some(&reg), "Heroes/Knight", "data/kit/preview.png")
            .unwrap();
        assert_eq!(raw, b"\x89PNGpreview");

        let mut blobs = BlobStore::new();
        let handle = lib
            .read_asset_blob(Some(&reg), "Heroes/Knight", "variant:default/kit/mesh.gltf", &mut blobs)
            .unwrap();
        assert_eq!(blobs.get_handle(&handle).unwrap(), b"{}");

        // Path traversal is refused.
        assert_eq!(
            lib.info(Some(&reg), "../escape").unwrap_err().code,
            ErrorCode::BadRequest
        );
        assert_eq!(
            lib.read_asset(Some(&reg), "Heroes/Knight", "nope")
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
