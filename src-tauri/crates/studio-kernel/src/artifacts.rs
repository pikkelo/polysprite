//! Declarative artifact graph evaluation and transitive atomic invalidation.
//!
//! - `evaluate`: inspects registered `Artifact` declarations against a project's files and data keys,
//!   computing `present`, `stale`, `missing_deps`, and `matched_files`.
//! - `invalidate`: walks `depends_on` transitively and wipes owned files/globs + `data_keys` atomically.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::errors::{KernelError, KernelResult};
use crate::project::{
    clean_variant_id, is_link, is_reserved_windows_name, list_variants, write_doc, ProjectDoc,
};
use crate::registry::{Artifact, Registry};
use crate::storage::{ext_of, is_never_type, Broker};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactStatus {
    pub id: String,
    pub label: String,
    pub scoped_to_variant: bool,
    pub present: bool,
    pub stale: bool,
    pub missing_deps: Vec<String>,
    pub matched_files: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactEvaluation {
    pub kind: String,
    pub variant: Option<String>,
    pub artifacts: BTreeMap<String, ArtifactStatus>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidationReport {
    pub invalidated_artifacts: Vec<String>,
    pub removed_files: Vec<String>,
    pub cleared_keys: Vec<String>,
}

// -------------------------------------------------------------------------------------------------
// Safe POSIX glob matching (`*`, `?`, `**`)

/// Validate that a declared artifact file/glob pattern stays inside its root and avoids dotfiles/links.
pub fn validate_glob_pattern(pattern: &str) -> KernelResult<()> {
    if pattern.is_empty()
        || pattern.starts_with('/')
        || pattern.ends_with('/')
        || pattern.contains('\\')
        || pattern.contains(':')
        || pattern.contains('\0')
    {
        return Err(KernelError::bad_request(format!(
            "Unsafe artifact file pattern '{pattern}'."
        )));
    }
    for seg in pattern.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.starts_with('.')
            || seg.ends_with(['.', ' '])
            || is_reserved_windows_name(seg)
        {
            return Err(KernelError::bad_request(format!(
                "Unsafe segment '{seg}' in artifact file pattern '{pattern}'."
            )));
        }
    }
    Ok(())
}

/// Match a POSIX relative path (`a/b/c.png`) against a glob pattern (`a/**/c.*` or `views/*.png`).
pub fn glob_match(pattern: &str, path: &str) -> bool {
    let pat_segs: Vec<&str> = pattern.split('/').collect();
    let path_segs: Vec<&str> = path.split('/').collect();
    glob_segs(&pat_segs, &path_segs)
}

fn glob_segs(pat: &[&str], path: &[&str]) -> bool {
    if pat.is_empty() {
        return path.is_empty();
    }
    if pat[0] == "**" {
        if glob_segs(&pat[1..], path) {
            return true;
        }
        if !path.is_empty() && glob_segs(pat, &path[1..]) {
            return true;
        }
        return false;
    }
    if path.is_empty() {
        return false;
    }
    if seg_match(pat[0], path[0]) {
        glob_segs(&pat[1..], &path[1..])
    } else {
        false
    }
}

fn seg_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// -------------------------------------------------------------------------------------------------
// Evaluation

fn artifact_applies(art: &Artifact, kind: &str) -> bool {
    match &art.kinds {
        None => true,
        Some(ks) => ks.iter().any(|k| k == kind),
    }
}

fn collect_non_dot_rel_files(root: &Path) -> KernelResult<Vec<(String, PathBuf)>> {
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    if is_link(root) {
        return Err(KernelError::bad_request("Artifact search root cannot be a link."));
    }
    let mut out = Vec::new();
    walk_files(root, "", &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn walk_files(dir: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) -> KernelResult<()> {
    let rd = fs::read_dir(dir).map_err(|e| KernelError::from_io(&e, Some(dir), None))?;
    for entry in rd.flatten() {
        let Some(name) = entry.file_name().to_str().map(String::from) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let p = entry.path();
        if is_link(&p) {
            continue;
        }
        let cur = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if p.is_dir() {
            walk_files(&p, &cur, out)?;
        } else if p.is_file() {
            out.push((cur, p));
        }
    }
    Ok(())
}

/// Resolve an artifact's file patterns against disk, returning `(project_relative_posix, abs_path)`.
fn match_artifact_files(
    project_dir: &Path,
    art: &Artifact,
    variant: Option<&str>,
) -> KernelResult<Vec<(String, PathBuf)>> {
    if art.files.is_empty() {
        return Ok(Vec::new());
    }
    let mut matched = BTreeMap::new();
    for raw_pat in &art.files {
        let (search_root, norm_pat, prefix) = if art.scoped_to_variant {
            let Some(vid) = variant else {
                continue;
            };
            let clean_vid = clean_variant_id(vid)?;
            if raw_pat.starts_with("variants/{variant}/") {
                let expanded = raw_pat.replacen("{variant}", &clean_vid, 1);
                validate_glob_pattern(&expanded)?;
                (project_dir.to_path_buf(), expanded, String::new())
            } else {
                validate_glob_pattern(raw_pat)?;
                (
                    project_dir.join("variants").join(&clean_vid),
                    raw_pat.clone(),
                    format!("variants/{clean_vid}/"),
                )
            }
        } else {
            validate_glob_pattern(raw_pat)?;
            (project_dir.to_path_buf(), raw_pat.clone(), String::new())
        };

        if !norm_pat.contains('*') && !norm_pat.contains('?') {
            let mut cur = search_root.clone();
            for seg in norm_pat.split('/') {
                cur.push(seg);
                if is_link(&cur) {
                    return Err(KernelError::bad_request(format!(
                        "Artifact file '{norm_pat}' goes through a link."
                    )));
                }
            }
            if cur.is_file() {
                matched.insert(format!("{prefix}{norm_pat}"), cur);
            }
        } else {
            for (rel, abs) in collect_non_dot_rel_files(&search_root)? {
                if glob_match(&norm_pat, &rel) {
                    matched.insert(format!("{prefix}{rel}"), abs);
                }
            }
        }
    }
    Ok(matched.into_iter().collect())
}

fn data_map_for_variant<'a>(doc: &'a ProjectDoc, variant: Option<&str>) -> Option<&'a Map<String, Value>> {
    let vid = variant?;
    doc.data
        .get("variants")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(vid))
        .and_then(|v| v.as_object())
}

fn has_dotted_key(map: &Map<String, Value>, dotted: &str) -> bool {
    let mut parts = dotted.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(mut cur) = map.get(first) else {
        return false;
    };
    for part in parts {
        match cur.as_object().and_then(|o| o.get(part)) {
            Some(next) => cur = next,
            None => return false,
        }
    }
    !cur.is_null()
}

fn remove_dotted_key(map: &mut Map<String, Value>, dotted: &str) -> bool {
    let parts: Vec<&str> = dotted.split('.').collect();
    if parts.is_empty() {
        return false;
    }
    remove_dotted_inner(map, &parts)
}

fn remove_dotted_inner(map: &mut Map<String, Value>, parts: &[&str]) -> bool {
    if parts.len() == 1 {
        return map.remove(parts[0]).is_some();
    }
    if let Some(Value::Object(child)) = map.get_mut(parts[0]) {
        remove_dotted_inner(child, &parts[1..])
    } else {
        false
    }
}

/// Evaluate all artifacts applicable to `doc.kind` using declared files and `data_keys`.
pub fn evaluate(
    registry: &Registry,
    project_dir: &Path,
    doc: &ProjectDoc,
    variant: Option<&str>,
) -> KernelResult<ArtifactEvaluation> {
    evaluate_with_overrides(registry, project_dir, doc, variant, &|_| None)
}

/// Evaluate artifacts with an optional override callback (e.g. plugin `present_fn` results).
pub fn evaluate_with_overrides(
    registry: &Registry,
    project_dir: &Path,
    doc: &ProjectDoc,
    variant: Option<&str>,
    present_override: &dyn Fn(&Artifact) -> Option<bool>,
) -> KernelResult<ArtifactEvaluation> {
    let active_var = variant
        .map(str::to_string)
        .or_else(|| doc.active_variant.clone());
    if let Some(ref vid) = active_var {
        let _ = clean_variant_id(vid)?;
    }

    let mut present_map: BTreeMap<String, (bool, Vec<String>)> = BTreeMap::new();
    for art in registry.artifacts.values() {
        if !artifact_applies(art, &doc.kind) {
            continue;
        }
        let files = match_artifact_files(project_dir, art, active_var.as_deref())?;
        let matched_rel: Vec<String> = files.into_iter().map(|(r, _)| r).collect();
        let data_hit = if art.scoped_to_variant {
            data_map_for_variant(doc, active_var.as_deref())
                .map(|m| art.data_keys.iter().any(|k| has_dotted_key(m, k)))
                .unwrap_or(false)
        } else {
            art.data_keys.iter().any(|k| has_dotted_key(&doc.data, k))
        };
        let present = present_override(art).unwrap_or(!matched_rel.is_empty() || data_hit);
        present_map.insert(art.id.clone(), (present, matched_rel));
    }

    let mut statuses = BTreeMap::new();
    for art in registry.artifacts.values() {
        if !artifact_applies(art, &doc.kind) {
            continue;
        }
        let (present, matched_files) = present_map.get(&art.id).cloned().unwrap_or((false, vec![]));
        let missing_deps: Vec<String> = art
            .depends_on
            .iter()
            .filter(|dep| {
                registry
                    .artifacts
                    .get(*dep)
                    .map(|d| artifact_applies(d, &doc.kind))
                    .unwrap_or(false)
            })
            .filter(|dep| !present_map.get(*dep).map(|(p, _)| *p).unwrap_or(false))
            .cloned()
            .collect();
        let stale = present && has_missing_ancestor(registry, &doc.kind, &art.id, &present_map);
        statuses.insert(
            art.id.clone(),
            ArtifactStatus {
                id: art.id.clone(),
                label: art.label.clone(),
                scoped_to_variant: art.scoped_to_variant,
                present,
                stale,
                missing_deps,
                matched_files,
            },
        );
    }

    Ok(ArtifactEvaluation {
        kind: doc.kind.clone(),
        variant: active_var,
        artifacts: statuses,
    })
}

fn has_missing_ancestor(
    registry: &Registry,
    kind: &str,
    id: &str,
    present_map: &BTreeMap<String, (bool, Vec<String>)>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<&str> = registry
        .artifacts
        .get(id)
        .map(|a| a.depends_on.iter().map(|s| s.as_str()).collect())
        .unwrap_or_default();
    while let Some(dep) = stack.pop() {
        if !visited.insert(dep) {
            continue;
        }
        let Some(art) = registry.artifacts.get(dep) else {
            continue;
        };
        if !artifact_applies(art, kind) {
            continue;
        }
        if !present_map.get(dep).map(|(p, _)| *p).unwrap_or(false) {
            return true;
        }
        for parent in &art.depends_on {
            stack.push(parent.as_str());
        }
    }
    false
}

// -------------------------------------------------------------------------------------------------
// Transitive atomic invalidation

fn all_known_variants(project_dir: &Path, doc: &ProjectDoc) -> Vec<String> {
    let mut set: BTreeSet<String> = list_variants(project_dir).into_iter().collect();
    if let Some(obj) = doc.data.get("variants").and_then(|v| v.as_object()) {
        for k in obj.keys() {
            if clean_variant_id(k).is_ok() {
                set.insert(k.clone());
            }
        }
    }
    if let Some(ref active) = doc.active_variant {
        if clean_variant_id(active).is_ok() {
            set.insert(active.clone());
        }
    }
    set.into_iter().collect()
}

/// Transitively invalidate `artifact_id` and all artifacts depending on it, wiping owned
/// files/globs and `data_keys` atomically and persisting `project.json`.
pub fn invalidate(
    registry: &Registry,
    project_dir: &Path,
    doc: &mut ProjectDoc,
    artifact_id: &str,
    variant: Option<&str>,
) -> KernelResult<InvalidationReport> {
    let root_art = registry.artifacts.get(artifact_id).ok_or_else(|| {
        KernelError::not_found(format!("Unknown artifact '{artifact_id}'.")).with_field("artifact")
    })?;

    let mut targets: BTreeSet<String> = registry.downstream(&[artifact_id]);
    targets.insert(artifact_id.to_string());
    invalidate_targets(registry, project_dir, doc, root_art, &targets, variant, &BTreeSet::new())
}

/// Invalidate everything strictly downstream of `artifact_id`, not the artifact itself (a new
/// version of it was just written). Data keys in `keep` (dotted paths from the top of the
/// project data, `variants.<vid>.<key>` for variant artifacts) stay: the same write set them.
pub fn invalidate_downstream(
    registry: &Registry,
    project_dir: &Path,
    doc: &mut ProjectDoc,
    artifact_id: &str,
    variant: Option<&str>,
    keep: &BTreeSet<String>,
) -> KernelResult<InvalidationReport> {
    let root_art = registry.artifacts.get(artifact_id).ok_or_else(|| {
        KernelError::not_found(format!("Unknown artifact '{artifact_id}'.")).with_field("artifact")
    })?;
    let targets = registry.downstream(&[artifact_id]);
    invalidate_targets(registry, project_dir, doc, root_art, &targets, variant, keep)
}

fn invalidate_targets(
    registry: &Registry,
    project_dir: &Path,
    doc: &mut ProjectDoc,
    root_art: &Artifact,
    targets: &BTreeSet<String>,
    variant: Option<&str>,
    keep: &BTreeSet<String>,
) -> KernelResult<InvalidationReport> {
    if let Some(vid) = variant {
        let _ = clean_variant_id(vid)?;
    }

    let applicable: Vec<&Artifact> = targets
        .iter()
        .filter_map(|id| registry.artifacts.get(id))
        .filter(|a| artifact_applies(a, &doc.kind))
        .collect();

    // Determine which variants are affected by variant-scoped targets.
    let target_variants: Vec<String> = if let Some(vid) = variant {
        vec![clean_variant_id(vid)?]
    } else if root_art.scoped_to_variant {
        match &doc.active_variant {
            Some(vid) => vec![clean_variant_id(vid)?],
            None => Vec::new(),
        }
    } else {
        all_known_variants(project_dir, doc)
    };

    // Phase 1: Validate and stage everything BEFORE touching disk or mutating caller's `doc`.
    let mut files_to_delete: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut next_doc = doc.clone();
    let mut cleared_keys: Vec<String> = Vec::new();
    let mut invalidated_ids: Vec<String> = Vec::new();

    for art in &applicable {
        invalidated_ids.push(art.id.clone());
        if art.scoped_to_variant {
            for vid in &target_variants {
                for (rel, abs) in match_artifact_files(project_dir, art, Some(vid))? {
                    files_to_delete.insert(rel, abs);
                }
                if let Some(Value::Object(variants_obj)) = next_doc.data.get_mut("variants") {
                    if let Some(Value::Object(vmap)) = variants_obj.get_mut(vid) {
                        for key in &art.data_keys {
                            let path = format!("variants.{vid}.{key}");
                            if !keep.contains(&path) && remove_dotted_key(vmap, key) {
                                cleared_keys.push(path);
                            }
                        }
                    }
                }
            }
        } else {
            for (rel, abs) in match_artifact_files(project_dir, art, None)? {
                files_to_delete.insert(rel, abs);
            }
            for key in &art.data_keys {
                if !keep.contains(key) && remove_dotted_key(&mut next_doc.data, key) {
                    cleared_keys.push(key.clone());
                }
            }
        }
    }

    // Phase 2: Commit metadata atomically and wipe owned files + emptied subdirectories.
    let mut removed_files = Vec::new();
    let mut emptied_dirs = Vec::new();
    for (rel, abs) in files_to_delete {
        if abs.is_file() {
            fs::remove_file(&abs).map_err(|e| KernelError::from_io(&e, Some(&abs), None))?;
            removed_files.push(rel);
            let mut cur = abs.parent();
            while let Some(d) = cur {
                if d == project_dir || !d.starts_with(project_dir)
                    || d.parent() == Some(project_dir.join("variants").as_path())
                {
                    break;
                }
                emptied_dirs.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    emptied_dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    emptied_dirs.dedup();
    for d in emptied_dirs {
        // Keep top-level `data/` and `variants/` roots; prune emptied plugin/sub dirs.
        if d != project_dir
            && d != project_dir.join("data")
            && d != project_dir.join("variants")
            && d.is_dir()
            && !is_link(&d)
        {
            let _ = fs::remove_dir(&d);
        }
    }

    write_doc(project_dir, &mut next_doc)?;
    *doc = next_doc;

    invalidated_ids.sort();
    removed_files.sort();
    cleared_keys.sort();
    Ok(InvalidationReport {
        invalidated_artifacts: invalidated_ids,
        removed_files,
        cleared_keys,
    })
}

// -------------------------------------------------------------------------------------------------
// Open writes through the artifact graph (`ctx.artifacts.write`)

/// What one `ctx.artifacts.write` changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactWriteReport {
    /// Project-relative paths of the files written.
    pub written: Vec<String>,
    /// Project-data paths set (`variants.<vid>.<key>` for variant artifacts).
    pub data_keys: Vec<String>,
    /// What was invalidated downstream of the artifact.
    pub invalidated: InvalidationReport,
}

/// One checked file of an artifact write.
pub struct PlannedFile {
    /// Path relative to the project folder.
    pub rel: String,
    /// The storage folder it goes to, and its name there.
    pub broker: Broker,
    pub name: String,
    pub bytes: Vec<u8>,
}

/// An artifact write checked against the artifact's declaration; nothing is on disk yet.
pub struct WritePlan {
    pub artifact_id: String,
    /// The variant written (variant artifacts only).
    pub variant: Option<String>,
    pub files: Vec<PlannedFile>,
    /// `(dotted path from the top of the project data, value)`; `null` removes the key.
    pub data: Vec<(String, Value)>,
}

/// File types the kernel recognises from their first bytes, by declared extension. A file whose
/// extension isn't listed is accepted as it is.
enum Signature {
    Prefix(&'static [u8]),
    Json,
}

const SIGNATURES: &[(&[u8], Signature)] = &[
    (b"png", Signature::Prefix(b"\x89PNG\r\n\x1a\n")),
    (b"jpg", Signature::Prefix(&[0xFF, 0xD8, 0xFF])),
    (b"jpeg", Signature::Prefix(&[0xFF, 0xD8, 0xFF])),
    (b"json", Signature::Json),
    // The binary 3D scene container: its extension is "gl" + "b", its magic "glTF".
    (&[b'g', b'l', b'b'], Signature::Prefix(b"glTF")),
];

/// Why `bytes` aren't the type `name`'s extension says, if they aren't.
fn signature_problem(name: &str, bytes: &[u8]) -> Option<String> {
    let ext = ext_of(name);
    let ext = ext.trim_start_matches('.').as_bytes();
    let (_, sig) = SIGNATURES.iter().find(|(e, _)| *e == ext)?;
    let ok = match sig {
        Signature::Prefix(magic) => bytes.starts_with(magic),
        Signature::Json => serde_json::from_slice::<Value>(bytes).is_ok(),
    };
    (!ok).then(|| {
        format!(
            "'{name}' isn't a .{} file: its bytes don't match the type.",
            String::from_utf8_lossy(ext)
        )
    })
}

/// The artifact's `files` patterns relative to its root (the variant folder for variant artifacts).
fn root_patterns(art: &Artifact) -> Vec<String> {
    art.files
        .iter()
        .map(|p| {
            if art.scoped_to_variant {
                p.strip_prefix("variants/{variant}/").unwrap_or(p).to_string()
            } else {
                p.clone()
            }
        })
        .collect()
}

/// The plugin storage folder a project-relative path belongs to: `data/<plugin>/...` or
/// `variants/<vid>/<plugin>/...`, as `ctx.projectData` and `ctx.variantData` write them.
fn storage_for(project_dir: &Path, rel: &str, uses_variants: bool) -> KernelResult<(Broker, String)> {
    let parts: Vec<&str> = rel.split('/').collect();
    let outside = || {
        KernelError::bad_request(format!(
            "'{rel}' is outside the plugins' project storage (data/<plugin>/... or variants/<variant>/<plugin>/...)."
        ))
        .with_field("files")
    };
    match parts.as_slice() {
        ["data", owner, rest @ ..] if !rest.is_empty() => {
            Ok((Broker::project_data(project_dir, owner)?, rest.join("/")))
        }
        ["variants", vid, owner, rest @ ..] if !rest.is_empty() => Ok((
            Broker::variant_data(project_dir, vid, owner, uses_variants)?,
            rest.join("/"),
        )),
        _ => Err(outside()),
    }
}

/// Check one `ctx.artifacts.write` against the artifact's declaration: the artifact applies to the
/// project's kind, the variant is right for it and exists, every file matches one of its `files`
/// patterns and is a name plugin storage takes, every data key is one of its `dataKeys`, and (with
/// `check_types`) each file's bytes match its extension. Touches nothing.
#[allow(clippy::too_many_arguments)]
pub fn plan_write(
    registry: &Registry,
    project_dir: &Path,
    doc: &ProjectDoc,
    uses_variants: bool,
    artifact_id: &str,
    variant: Option<&str>,
    files: Vec<(String, Vec<u8>)>,
    data: &Map<String, Value>,
    check_types: bool,
) -> KernelResult<WritePlan> {
    let art = registry.artifacts.get(artifact_id).ok_or_else(|| {
        KernelError::not_found(format!("Unknown artifact '{artifact_id}'.")).with_field("artifact")
    })?;
    if !artifact_applies(art, &doc.kind) {
        return Err(KernelError::bad_request(format!(
            "Artifact '{artifact_id}' isn't part of a '{}' project.",
            doc.kind
        ))
        .with_field("artifact"));
    }
    let variant = variant.map(str::trim).filter(|v| !v.is_empty());
    let vid = if art.scoped_to_variant {
        let raw = variant
            .map(str::to_string)
            .or_else(|| doc.active_variant.clone())
            .ok_or_else(|| {
                KernelError::bad_request(format!(
                    "Artifact '{artifact_id}' belongs to a variant, and none is active: name one."
                ))
                .with_field("variant")
            })?;
        let vid = clean_variant_id(&raw)?;
        if !list_variants(project_dir).contains(&vid) {
            return Err(
                KernelError::not_found(format!("There's no variant '{vid}'.")).with_field("variant")
            );
        }
        Some(vid)
    } else {
        if let Some(v) = variant {
            return Err(KernelError::bad_request(format!(
                "Artifact '{artifact_id}' belongs to the whole project, not to variant '{v}': leave the variant out."
            ))
            .with_field("variant"));
        }
        None
    };
    if files.is_empty() && data.is_empty() {
        return Err(KernelError::bad_request(format!(
            "Nothing to write to artifact '{artifact_id}': give files or data."
        )));
    }

    let patterns = root_patterns(art);
    let prefix = vid
        .as_ref()
        .map(|v| format!("variants/{v}/"))
        .unwrap_or_default();
    let mut planned = Vec::with_capacity(files.len());
    for (name, bytes) in files {
        let declared = !name.contains(['*', '?'])
            && validate_glob_pattern(&name).is_ok()
            && patterns.iter().any(|p| glob_match(p, &name));
        if !declared {
            let allowed = if patterns.is_empty() {
                "none".to_string()
            } else {
                patterns.join(", ")
            };
            return Err(KernelError::bad_request(format!(
                "'{name}' isn't a file of artifact '{artifact_id}'. Its files: {allowed}."
            ))
            .with_field("files"));
        }
        if is_never_type(&name) {
            return Err(KernelError::bad_request(format!(
                "'{name}' is a file type plugins can never write."
            ))
            .with_field("files"));
        }
        let rel = format!("{prefix}{name}");
        let (broker, inner) = storage_for(project_dir, &rel, uses_variants)?;
        // The artifact's declaration names the file, so its extension is allowed there.
        let ext = ext_of(&name);
        let broker = if ext.is_empty() {
            broker
        } else {
            broker.with_extra_data_types([ext])?
        };
        broker.resolve_path(&inner)?;
        if check_types {
            if let Some(why) = signature_problem(&name, &bytes) {
                return Err(KernelError::bad_request(why).with_field("files"));
            }
        }
        planned.push(PlannedFile {
            rel,
            broker,
            name: inner,
            bytes,
        });
    }

    let mut planned_data = Vec::with_capacity(data.len());
    for (key, value) in data {
        if !art.data_keys.iter().any(|k| k == key) {
            let allowed = if art.data_keys.is_empty() {
                "none".to_string()
            } else {
                art.data_keys.join(", ")
            };
            return Err(KernelError::bad_request(format!(
                "'{key}' isn't a data key of artifact '{artifact_id}'. Its keys: {allowed}."
            ))
            .with_field("data"));
        }
        let path = match &vid {
            Some(v) => format!("variants.{v}.{key}"),
            None => key.clone(),
        };
        planned_data.push((path, value.clone()));
    }

    Ok(WritePlan {
        artifact_id: artifact_id.to_string(),
        variant: vid,
        files: planned,
        data: planned_data,
    })
}

/// Carry out a checked write: invalidate everything downstream of the artifact (for its variant,
/// or every variant for a project artifact), write its files and data, save `project.json`.
pub fn apply_write(
    registry: &Registry,
    project_dir: &Path,
    doc: &mut ProjectDoc,
    plan: WritePlan,
) -> KernelResult<ArtifactWriteReport> {
    let invalidated = invalidate_downstream(
        registry,
        project_dir,
        doc,
        &plan.artifact_id,
        plan.variant.as_deref(),
        &BTreeSet::new(),
    )?;
    let mut written = Vec::with_capacity(plan.files.len());
    for file in plan.files {
        file.broker.write(&file.name, &file.bytes)?;
        written.push(file.rel);
    }
    let mut data_keys = Vec::with_capacity(plan.data.len());
    for (path, value) in plan.data {
        set_dotted_key(&mut doc.data, &path, value);
        data_keys.push(path);
    }
    write_doc(project_dir, doc)?;
    written.sort();
    data_keys.sort();
    Ok(ArtifactWriteReport {
        written,
        data_keys,
        invalidated,
    })
}

/// Set (or, with `null`, remove) a dotted key, making the objects on the way.
fn set_dotted_key(map: &mut Map<String, Value>, dotted: &str, value: Value) {
    let parts: Vec<&str> = dotted.split('.').collect();
    if value.is_null() {
        remove_dotted_inner(map, &parts);
        return;
    }
    let mut cur = map;
    for part in &parts[..parts.len() - 1] {
        let slot = cur
            .entry(part.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if !slot.is_object() {
            *slot = Value::Object(Map::new());
        }
        cur = slot.as_object_mut().unwrap();
    }
    cur.insert(parts[parts.len() - 1].to_string(), value);
}

fn dotted_value<'a>(map: Option<&'a Map<String, Value>>, dotted: &str) -> Option<&'a Value> {
    let mut parts = dotted.split('.');
    let mut cur = map?.get(parts.next()?)?;
    for part in parts {
        cur = cur.as_object()?.get(part)?;
    }
    (!cur.is_null()).then_some(cur)
}

/// After project data changed from `before` to `doc.data`: every artifact whose declared data key
/// changed value (top-level keys; `variants.<vid>.<key>` for variant artifacts) invalidates what is
/// downstream of it, as a write through `ctx.artifacts.write` would. Keys the change itself set stay.
pub fn cascade_data_change(
    registry: &Registry,
    project_dir: &Path,
    doc: &mut ProjectDoc,
    before: &Map<String, Value>,
) -> KernelResult<Vec<InvalidationReport>> {
    fn variant_map<'a>(data: &'a Map<String, Value>, vid: &str) -> Option<&'a Map<String, Value>> {
        data.get("variants")
            .and_then(|v| v.get(vid))
            .and_then(|v| v.as_object())
    }
    let mut vids: BTreeSet<String> = BTreeSet::new();
    for data in [before, &doc.data] {
        if let Some(obj) = data.get("variants").and_then(|v| v.as_object()) {
            vids.extend(obj.keys().filter(|k| clean_variant_id(k).is_ok()).cloned());
        }
    }

    let mut changed: Vec<(String, Option<String>)> = Vec::new();
    let mut keep: BTreeSet<String> = BTreeSet::new();
    for art in registry.artifacts.values() {
        if !artifact_applies(art, &doc.kind) {
            continue;
        }
        if art.scoped_to_variant {
            for vid in &vids {
                let old = variant_map(before, vid);
                let new = variant_map(&doc.data, vid);
                let mut hit = false;
                for key in &art.data_keys {
                    if dotted_value(old, key) != dotted_value(new, key) {
                        keep.insert(format!("variants.{vid}.{key}"));
                        hit = true;
                    }
                }
                if hit {
                    changed.push((art.id.clone(), Some(vid.clone())));
                }
            }
        } else {
            let mut hit = false;
            for key in &art.data_keys {
                if dotted_value(Some(before), key) != dotted_value(Some(&doc.data), key) {
                    keep.insert(key.clone());
                    hit = true;
                }
            }
            if hit {
                changed.push((art.id.clone(), None));
            }
        }
    }

    let mut reports = Vec::with_capacity(changed.len());
    for (id, vid) in changed {
        reports.push(invalidate_downstream(
            registry,
            project_dir,
            doc,
            &id,
            vid.as_deref(),
            &keep,
        )?);
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::ProjectStore;
    use serde_json::json;

    fn build_sample_registry() -> Registry {
        let mut reg = Registry::new();
        reg.register_artifact(Artifact {
            id: "base".into(),
            label: "Base".into(),
            owner: "plugin:kit".into(),
            doc: String::new(),
            kinds: Some(vec!["unit".into()]),
            scoped_to_variant: false,
            depends_on: vec![],
            files: vec!["data/kit/base.png".into()],
            data_keys: vec!["base_seed".into()],
            present_fn: None,
            validate_fn: None,
        })
        .unwrap();
        reg.register_artifact(Artifact {
            id: "geometry".into(),
            label: "Geometry".into(),
            owner: "plugin:kit".into(),
            doc: String::new(),
            kinds: Some(vec!["unit".into()]),
            scoped_to_variant: true,
            depends_on: vec!["base".into()],
            files: vec!["kit/mesh.bin".into()],
            data_keys: vec!["mesh.tris".into()],
            present_fn: None,
            validate_fn: None,
        })
        .unwrap();
        reg.register_artifact(Artifact {
            id: "surface".into(),
            label: "Surface".into(),
            owner: "plugin:kit".into(),
            doc: String::new(),
            kinds: Some(vec!["unit".into()]),
            scoped_to_variant: true,
            depends_on: vec!["geometry".into()],
            files: vec!["kit/views/*.png".into(), "kit/tex.png".into()],
            data_keys: vec!["tex_size".into()],
            present_fn: None,
            validate_fn: None,
        })
        .unwrap();
        reg
    }

    #[test]
    fn glob_matching_handles_wildcards_and_doublestar() {
        assert!(glob_match("kit/views/*.png", "kit/views/front.png"));
        assert!(!glob_match("kit/views/*.png", "kit/views/sub/front.png"));
        assert!(glob_match("kit/**/front.png", "kit/front.png"));
        assert!(glob_match("kit/**/front.png", "kit/a/b/front.png"));
        assert!(glob_match("kit/v?.png", "kit/v1.png"));
        assert!(!glob_match("kit/v?.png", "kit/v10.png"));
        assert!(validate_glob_pattern("../escape/*.png").is_err());
        assert!(validate_glob_pattern(".polysprite/*").is_err());
    }

    #[test]
    fn evaluate_and_transitive_invalidate_respect_variants() {
        let dir = std::env::temp_dir().join(format!("ps_art_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ProjectStore::new(dir.join("projects")).with_max_folder_path(2000);
        let mut opened = store.create("unit", true, Some("Scout"), "").unwrap();

        // Populate project-level base + two variants ("default" and "alt").
        fs::create_dir_all(opened.dir.join("data/kit")).unwrap();
        fs::write(opened.dir.join("data/kit/base.png"), b"base").unwrap();
        for vid in ["default", "alt"] {
            let vdir = opened.dir.join("variants").join(vid).join("kit");
            fs::create_dir_all(vdir.join("views")).unwrap();
            fs::write(vdir.join("mesh.bin"), b"mesh").unwrap();
            fs::write(vdir.join("tex.png"), b"tex").unwrap();
            fs::write(vdir.join("views/v0.png"), b"v0").unwrap();
            fs::write(vdir.join("views/v1.png"), b"v1").unwrap();
        }
        opened.doc.data.insert("base_seed".into(), json!(42));
        opened.doc.data.insert(
            "variants".into(),
            json!({
                "default": { "mesh": { "tris": 500 }, "tex_size": 256 },
                "alt": { "mesh": { "tris": 600 }, "tex_size": 512 }
            }),
        );
        store.save(&opened.dir, &mut opened.doc).unwrap();

        let reg = build_sample_registry();

        // Evaluate all present, nothing stale.
        let ev = evaluate(&reg, &opened.dir, &opened.doc, Some("default")).unwrap();
        assert!(ev.artifacts["base"].present && !ev.artifacts["base"].stale);
        assert!(ev.artifacts["geometry"].present && !ev.artifacts["geometry"].stale);
        assert!(ev.artifacts["surface"].present && !ev.artifacts["surface"].stale);
        assert_eq!(ev.artifacts["surface"].matched_files.len(), 3);

        // Invalidate `geometry` ONLY on variant `default`: wipes `geometry` + `surface` on `default`,
        // leaving `base` and variant `alt` untouched!
        let rep = invalidate(&reg, &opened.dir, &mut opened.doc, "geometry", Some("default")).unwrap();
        assert_eq!(rep.invalidated_artifacts, vec!["geometry", "surface"]);
        assert!(opened.dir.join("data/kit/base.png").is_file());
        assert!(!opened.dir.join("variants/default/kit/mesh.bin").exists());
        assert!(!opened.dir.join("variants/default/kit/tex.png").exists());
        assert!(!opened.dir.join("variants/default/kit/views/v0.png").exists());
        // Variant `alt` untouched!
        assert!(opened.dir.join("variants/alt/kit/mesh.bin").is_file());
        assert!(opened.dir.join("variants/alt/kit/tex.png").is_file());
        assert!(opened.doc.data["variants"]["default"]["tex_size"].is_null());
        assert_eq!(opened.doc.data["variants"]["alt"]["tex_size"], json!(512));

        // Now invalidate project-level `base` with `variant = None`: wipes `base` AND all variants' downstream!
        let rep2 = invalidate(&reg, &opened.dir, &mut opened.doc, "base", None).unwrap();
        assert_eq!(rep2.invalidated_artifacts, vec!["base", "geometry", "surface"]);
        assert!(!opened.dir.join("data/kit/base.png").exists());
        assert!(!opened.dir.join("variants/alt/kit/mesh.bin").exists());
        assert!(!opened.dir.join("variants/alt/kit/views/v0.png").exists());
        assert!(opened.doc.data.get("base_seed").is_none());
        assert!(opened.doc.data["variants"]["alt"]["tex_size"].is_null());

        // Stale detection when an ancestor is missing while downstream still exists.
        fs::create_dir_all(opened.dir.join("variants/default/kit")).unwrap();
        fs::write(opened.dir.join("variants/default/kit/mesh.bin"), b"orphan").unwrap();
        let ev2 = evaluate(&reg, &opened.dir, &opened.doc, Some("default")).unwrap();
        assert!(!ev2.artifacts["base"].present);
        assert!(ev2.artifacts["geometry"].present);
        assert!(ev2.artifacts["geometry"].stale);
        assert_eq!(ev2.artifacts["geometry"].missing_deps, vec!["base"]);

        let _ = fs::remove_dir_all(&dir);
    }
}
