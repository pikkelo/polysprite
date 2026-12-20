//! Strict `plugin.toml` manifest parser and plugin directory scanner.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::errors::{KernelError, KernelResult};
use crate::frames::{validate_rel_asset_path, FrameKit};
use crate::model_sources::{validate_bases, FileSource};
use crate::models::{clean_model_rel_path, is_valid_model_id, ModelFile, ModelItem};
use crate::project::is_link;
use crate::settings::SettingSpec;
use crate::storage::{ext_of, is_never_type, NEVER_TYPES};

/// Allowlist of plugin permissions enforced by the Studio Kernel.
pub const ALLOWED_PERMISSIONS: &[&str] = &[
    "library", "projects", "gpu", "llm", "exports", "agent",
];

/// The line the user reads for each permission; enforced on every call.
pub fn permission_line(perm: &str) -> &'static str {
    match perm {
        "library" => "Reads your other projects",
        "projects" => "Changes your projects (any step's results) and can start new ones",
        "gpu" => "Uses the graphics card",
        "llm" => "Uses the language model",
        "exports" => "Saves files to your exports folder",
        "agent" => "Act as the agent: run any agent tool and ask you first, as an agent would",
        _ => "",
    }
}

/// The engine's files (`.js`, `.mjs`, `.json` outside `ui/`): at most this many, this many bytes in all.
pub const MAX_ENGINE_FILES: usize = 500;
pub const MAX_TOTAL_CODE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_WASM_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// Folders a plugin's `main` can't live under: page files, and the host's own engine files.
const RESERVED_DIRS: &[&str] = &["ui", "__ps"];

/// Static UI page declared in `plugin.toml` (`[[pages]]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManifestPage {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub slot: Option<String>,
    #[serde(default)]
    pub screen: Option<String>,
    #[serde(default)]
    pub step: Option<String>,
    #[serde(default)]
    pub tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub kit: FrameKit,
    #[serde(default)]
    pub scripts: Vec<String>,
    #[serde(default)]
    pub styles: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestDrawer {
    pub id: String,
    pub title: String,
    pub icon: String,
    pub page: String,
}

/// Validated plugin manifest loaded from `plugin.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub api: String,
    pub name: String,
    pub title: String,
    pub version: String,
    pub main: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub extra_data_types: Vec<String>,
    #[serde(default)]
    pub models: Vec<ModelItem>,
    /// Models required only while one of the plugin's settings has a given value: id -> (key, value).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_requirements: BTreeMap<String, (String, String)>,
    #[serde(default)]
    pub settings: Vec<SettingSpec>,
    #[serde(default)]
    pub pages: Vec<ManifestPage>,
    #[serde(default)]
    pub drawers: Vec<ManifestDrawer>,
    #[serde(default)]
    pub llm: BTreeMap<String, Value>,
    /// `default = "on"`: on until the user turns it off (the same rule for every plugin).
    #[serde(default)]
    pub default_on: bool,
    /// `library = true`: only modules, added under `<name>/` to each plugin that requires it.
    #[serde(default)]
    pub library: bool,
    #[serde(skip)]
    pub folder: PathBuf,
}

impl PluginManifest {
    pub fn owner(&self) -> String {
        format!("plugin:{}", self.name)
    }

    pub fn has_permission(&self, perm: &str) -> bool {
        self.permissions.iter().any(|p| p == perm)
    }

    pub fn extra_data_type_set(&self) -> HashSet<String> {
        self.extra_data_types.iter().cloned().collect()
    }
}

/// Scanned in-memory plugin files ready for `polysprite_plugin_engine::Engine::new`.
#[derive(Clone, Debug)]
pub struct ScannedPluginFiles {
    pub js_files: HashMap<String, String>,
    pub wasm_files: HashMap<String, Vec<u8>>,
    pub ui_dir: PathBuf,
}

/// Parse and strictly validate `<folder>/plugin.toml`.
pub fn load_manifest(folder: &Path, expect_name: bool) -> KernelResult<PluginManifest> {
    if is_link(folder) || !folder.is_dir() {
        return Err(KernelError::bad_request("Plugin folder must be a real directory."));
    }
    let manifest_path = folder.join("plugin.toml");
    if is_link(&manifest_path) || !manifest_path.is_file() {
        return Err(KernelError::not_found("plugin.toml is missing."));
    }
    let raw_text = fs::read_to_string(&manifest_path)
        .map_err(|e| KernelError::from_io(&e, Some(&manifest_path), None))?;
    let parsed: toml::Value = toml::from_str(&raw_text).map_err(|e| {
        KernelError::bad_request(format!("plugin.toml could not be parsed: {e}"))
    })?;
    let Some(table) = parsed.as_table() else {
        return Err(KernelError::bad_request("plugin.toml root must be a table."));
    };

    const KNOWN_KEYS: &[&str] = &[
        "api",
        "name",
        "title",
        "version",
        "main",
        "description",
        "author",
        "kinds",
        "requires",
        "default",
        "permissions",
        "extra_data_types",
        "sources",
        "models",
        "settings",
        "pages",
        "drawers",
        "llm",
        "library",
    ];

    let name = table.get("name").and_then(|v| v.as_str()).unwrap_or("");
    validate_plugin_name(name)?;
    let name = name.to_string();
    if expect_name {
        let folder_name = folder.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if folder_name != name {
            return Err(KernelError::bad_request(format!(
                "Plugin '{name}': its folder is '{folder_name}' but its manifest names '{name}'."
            )));
        }
    }
    for k in ["version", "api"] {
        if table.get(k).and_then(|v| v.as_str()).map(str::trim).unwrap_or("").is_empty() {
            return Err(KernelError::bad_request(format!(
                "Plugin '{name}': its manifest needs {k} = \"...\"."
            )));
        }
    }
    let title = opt_str(table, "title")?.filter(|t| !t.is_empty()).unwrap_or_else(|| name.clone());
    let api = req_str(table, "api")?;
    if let Some(major) = check_api(&api).map_err(|why| KernelError::bad_request(format!("Plugin '{name}': {why}.")))? {
        return Err(KernelError::bad_request(format!(
            "Plugin '{name}': its api '{api}' is for plugin API {major}, and this Polysprite runs plugin API 1.",
        )).with_extra("needs_update", json!(true)).with_extra("title", json!(title)));
    }

    let mut unknown: Vec<&str> = table
        .keys()
        .map(String::as_str)
        .filter(|k| !KNOWN_KEYS.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return Err(KernelError::bad_request(format!(
            "Plugin '{name}': its manifest has unknown keys: {}.",
            unknown.join(", ")
        )));
    }

    let version = req_str(table, "version")?;
    let library = match table.get("library") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| {
            KernelError::bad_request(format!("Plugin '{name}': library is true or false."))
        })?,
    };
    // A library runs only inside the plugins that require it, with their permissions: it declares nothing.
    if let Some(key) = ["main", "requires", "permissions", "models", "settings", "pages", "drawers", "llm", "kinds"]
        .into_iter().find(|key| library && table.contains_key(*key))
    {
        return Err(KernelError::bad_request(format!(
            "Plugin '{name}': a library holds only modules, so it can't have {key}."
        )));
    }
    let main = if library {
        String::new()
    } else {
        check_main(folder, table.get("main"))
            .map_err(|why| KernelError::bad_request(format!("Plugin '{name}': {why}.")))?
    };

    let description = opt_str(table, "description")?.unwrap_or_default();
    let author = opt_str(table, "author")?.unwrap_or_default();

    let kinds = match table.get("kinds") {
        None => None,
        Some(v) => {
            let arr = v
                .as_array()
                .filter(|kinds| !kinds.is_empty())
                .ok_or_else(|| KernelError::bad_request("kinds is a list of the project kinds it's for."))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        KernelError::bad_request("plugin.toml 'kinds' entries must be text.")
                    })?;
                out.push(s.to_string());
            }
            Some(out)
        }
    };

    let mut requires = Vec::new();
    if let Some(rv) = table.get("requires") {
        let arr = rv.as_array().ok_or_else(|| {
            KernelError::bad_request("plugin.toml 'requires' must be a list of plugin names.")
        })?;
        for item in arr {
            let dep = item.as_str().ok_or_else(|| {
                KernelError::bad_request("plugin.toml 'requires' entries must be plugin names.")
            })?;
            validate_plugin_name(dep)?;
            if dep == name {
                return Err(KernelError::bad_request(format!(
                    "Plugin '{name}': it can't require itself."
                )));
            }
            if !requires.iter().any(|existing| existing == dep) {
                requires.push(dep.to_string());
            }
        }
    }

    let default_on = match table.get("default") {
        None => false,
        Some(v) => match v.as_str() {
            Some("on") => true,
            Some("off") => false,
            _ => {
                return Err(KernelError::bad_request(format!(
                    "Plugin '{name}': default is \"on\" or \"off\"."
                )))
            }
        },
    };

    let permission_error = || KernelError::bad_request(format!(
        "permissions is a list of different ones of: {}", ALLOWED_PERMISSIONS.join(", "),
    ));
    let mut permissions = Vec::new();
    let mut perm_seen = HashSet::new();
    if let Some(pv) = table.get("permissions") {
        let arr = pv.as_array().ok_or_else(permission_error)?;
        for item in arr {
            let p = item.as_str().ok_or_else(permission_error)?;
            if !ALLOWED_PERMISSIONS.contains(&p) || !perm_seen.insert(p) {
                return Err(permission_error());
            }
            permissions.push(p.to_string());
        }
    }

    let mut extra_data_types = Vec::new();
    if let Some(ev) = table.get("extra_data_types") {
        let arr = ev.as_array().ok_or_else(|| {
            KernelError::bad_request("plugin.toml 'extra_data_types' must be an array.")
        })?;
        for item in arr {
            let raw = item.as_str().ok_or_else(|| {
                KernelError::bad_request("plugin.toml 'extra_data_types' entries must be strings.")
            })?;
            let ext = raw.trim().to_ascii_lowercase();
            let valid = ext.starts_with('.')
                && ext.len() >= 2
                && ext.len() <= 13
                && ext[1..].bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
            if !valid {
                return Err(KernelError::bad_request(format!(
                    "Invalid extra_data_types entry '{raw}'."
                )));
            }
            if NEVER_TYPES.contains(&ext.as_str()) {
                return Err(KernelError::forbidden(format!(
                    "File type '{ext}' is never allowed in extra_data_types."
                )));
            }
            if !extra_data_types.contains(&ext) {
                extra_data_types.push(ext);
            }
        }
    }

    let owner = format!("plugin:{name}");
    let sources = parse_sources(table.get("sources"))?;
    let models = parse_models(table.get("models"), &sources, &owner)?;
    let model_requirements = parse_model_requirements(table.get("models"), &name)?;
    let settings = parse_settings(table.get("settings").map(toml_to_json).as_ref(), &name, &owner, "plugin.toml")?;
    for (id, (key, _)) in &model_requirements {
        if !settings.iter().any(|setting| &setting.key == key) {
            return Err(KernelError::bad_request(format!(
                "Model '{id}' requires an undeclared setting '{key}'."
            )));
        }
    }
    let pages = parse_pages(table.get("pages"))?;
    let drawers: Vec<ManifestDrawer> = table.get("drawers").cloned()
        .map(|value| value.try_into().map_err(|err| KernelError::bad_request(format!("Invalid [[drawers]]: {err}"))))
        .transpose()?.unwrap_or_default();
    let mut ids = HashSet::new();
    let mut drawer_pages = HashSet::new();
    for drawer in &drawers {
        if drawer.id.is_empty() || drawer.id.len() > 64 ||
            !drawer.id.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'_')) ||
            drawer.title.trim().is_empty() || drawer.title.chars().count() > 80 ||
            !drawer.icon.strip_prefix("ps-icon-").is_some_and(|icon|
                !icon.is_empty() && icon.len() <= 40 && icon.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')) ||
            !ids.insert(&drawer.id) || !drawer_pages.insert(&drawer.page)
        {
            return Err(KernelError::bad_request(format!("Invalid or duplicate drawer '{}'.", drawer.id)));
        }
    }
    let llm = parse_llm_table(table.get("llm"))?;

    Ok(PluginManifest {
        api,
        name,
        title,
        version,
        main,
        description,
        author,
        kinds,
        requires,
        permissions,
        extra_data_types,
        models,
        model_requirements,
        settings,
        pages,
        drawers,
        llm,
        default_on,
        library,
        folder: folder.to_path_buf(),
    })
}

/// Scan plugin folder enforcing security invariants:
/// - No symlinks/junctions anywhere in the plugin folder.
/// - No `__ps/` internal folder.
/// - No `NEVER_TYPES` executables/scripts/libraries anywhere in the plugin folder.
/// - Collects `.js` / `.mjs` / `.json` code modules (outside `ui/`) and `.wasm` binaries.
pub fn scan_plugin_files(manifest: &PluginManifest) -> KernelResult<ScannedPluginFiles> {
    let root = &manifest.folder;
    let canon_root =
        fs::canonicalize(root).map_err(|e| KernelError::from_io(&e, Some(root), None))?;
    let mut js_files = HashMap::new();
    let mut wasm_files = HashMap::new();
    let mut total_code: u64 = 0;

    let mut stack = vec![(root.clone(), String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| KernelError::from_io(&e, Some(&dir), None))?;
        for entry in entries {
            let entry = entry.map_err(|e| KernelError::from_io(&e, Some(&dir), None))?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if is_link(&path) {
                let rel = if prefix.is_empty() { name.to_string() } else { format!("{prefix}/{name}") };
                return Err(KernelError::forbidden(format!(
                    "Plugin '{}': '{rel}' is a link; a plugin's folder holds only its own files.",
                    manifest.name
                )));
            }
            if name.starts_with('.') || (name == "__pycache__" && path.is_dir()) {
                continue;
            }
            let rel = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            };
            if rel == "__ps" || rel.starts_with("__ps/") {
                return Err(KernelError::forbidden(format!(
                    "Plugin '{}': '{rel}' is under __ps/, which is the app's own.",
                    manifest.name
                )));
            }
            if path.is_dir() {
                let canon_d = fs::canonicalize(&path)
                    .map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
                if !canon_d.starts_with(&canon_root) {
                    return Err(KernelError::forbidden("Plugin path escapes folder."));
                }
                stack.push((path, rel));
                continue;
            }
            if !path.is_file() {
                continue;
            }
            if is_never_type(name) {
                return Err(KernelError::forbidden(format!(
                    "Plugin '{}': '{rel}' is a type of file a plugin can't hold.",
                    manifest.name
                )));
            }
            if rel == "plugin.toml" || rel.starts_with("ui/") {
                continue;
            }
            let ext = ext_of(name);
            let meta = fs::metadata(&path).map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
            let len = meta.len();
            if matches!(ext.as_str(), ".js" | ".mjs" | ".json") {
                if js_files.len() >= MAX_ENGINE_FILES {
                    return Err(KernelError::bad_request(format!(
                        "Plugin '{}': it has more than {MAX_ENGINE_FILES} .js and .json files.",
                        manifest.name
                    )));
                }
                total_code = total_code.saturating_add(len);
                if total_code > MAX_TOTAL_CODE_BYTES {
                    return Err(KernelError::bad_request(format!(
                        "Plugin '{}': its .js and .json files come to more than {} MB.",
                        manifest.name,
                        MAX_TOTAL_CODE_BYTES / (1024 * 1024)
                    )));
                }
                let bytes = fs::read(&path).map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
                let src = String::from_utf8(bytes).map_err(|_| {
                    KernelError::bad_request(format!(
                        "Plugin '{}': '{rel}' isn't UTF-8 text.",
                        manifest.name
                    ))
                })?;
                js_files.insert(rel, src);
            } else if ext == ".wasm" {
                if len > MAX_WASM_FILE_BYTES {
                    return Err(KernelError::bad_request(format!(
                        "Plugin '{}': '{rel}' is bigger than {} MB.",
                        manifest.name,
                        MAX_WASM_FILE_BYTES / (1024 * 1024)
                    )));
                }
                let bytes = fs::read(&path)
                    .map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
                wasm_files.insert(rel, bytes);
            }
        }
    }

    if !manifest.library && !js_files.contains_key(&manifest.main) {
        return Err(KernelError::not_found(format!(
            "Plugin main entry '{}' was not found.",
            manifest.main
        )));
    }

    Ok(ScannedPluginFiles {
        js_files,
        wasm_files,
        ui_dir: root.join("ui"),
    })
}

fn req_str(table: &toml::map::Map<String, toml::Value>, key: &str) -> KernelResult<String> {
    table
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| KernelError::bad_request(format!("plugin.toml is missing '{key}'.")))
}

fn opt_str(table: &toml::map::Map<String, toml::Value>, key: &str) -> KernelResult<Option<String>> {
    match table.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.trim().to_string()))
            .ok_or_else(|| KernelError::bad_request(format!("plugin.toml '{key}' must be text."))),
    }
}

/// A version `"X"` or `"X.Y"`.
fn parse_ver(raw: &str) -> Option<(u64, u64)> {
    let mut parts = raw.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = match parts.next() {
        Some(m) => m.parse().ok()?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor))
}

/// `api` as comparisons: a major or major.minor admits that version up to the next major; a range is
/// comma-separated `>=`, `<=`, `==`, `!=`, `>`, `<` clauses.
fn api_range(spec: &str) -> Result<Vec<(&'static str, (u64, u64))>, String> {
    let s = spec.trim();
    let not_a_version = || format!("its api '{spec}' isn't a version or range like \"1\" or \">=1.0,<2\"");
    if s.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        let lo = parse_ver(s).ok_or_else(not_a_version)?;
        return Ok(vec![(">=", lo), ("<", (lo.0 + 1, 0))]);
    }
    let mut out = Vec::new();
    for clause in s.split(',') {
        let c = clause.trim();
        let op = [">=", "<=", "==", "!=", ">", "<"]
            .into_iter()
            .find(|op| c.starts_with(op))
            .ok_or_else(not_a_version)?;
        let ver = parse_ver(&c[op.len()..]).ok_or_else(not_a_version)?;
        out.push((op, ver));
    }
    Ok(out)
}

/// The kernel runs plugin API 1.0: `api` must admit some version and stay within one plugin API
/// (one major), and that major must be 1.
fn check_api(spec: &str) -> Result<Option<u64>, String> {
    let mut lower = (0u64, 0u64);
    let mut upper: Option<(u64, u64)> = None;
    let mut excluded = Vec::new();
    for (op, v) in api_range(spec)? {
        let after = (v.0, v.1 + 1);
        if matches!(op, ">=" | "==" | ">") {
            lower = lower.max(if op == ">" { after } else { v });
        }
        if matches!(op, "<" | "<=" | "==") {
            let end = if op == "<" { v } else { after };
            upper = Some(upper.map_or(end, |u| u.min(end)));
        }
        if op == "!=" {
            excluded.push(v);
        }
    }
    while excluded.contains(&lower) {
        lower = (lower.0, lower.1 + 1);
    }
    if let Some(u) = upper {
        if lower >= u {
            return Err(format!("its api '{spec}' admits no version"));
        }
    }
    let mut next_major = (lower.0 + 1, 0);
    while excluded.contains(&next_major) {
        next_major = (next_major.0, next_major.1 + 1);
    }
    if upper.map_or(true, |u| u > next_major) {
        return Err(format!("its api '{spec}' must stay within one plugin API"));
    }
    Ok((lower.0 != 1).then_some(lower.0))
}

/// 2 to 40 lower case letters, digits and dashes, starting with a letter and not ending with a dash.
pub(crate) fn validate_plugin_name(name: &str) -> KernelResult<()> {
    let b = name.as_bytes();
    let ok = (2..=40).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b.iter().all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        && b[b.len() - 1] != b'-';
    if !ok {
        return Err(KernelError::bad_request(format!(
            "Plugin '{}': its name must be 2 to 40 lower case letters, digits and dashes, like 'export-helper'.",
            name.chars().take(60).collect::<String>()
        )));
    }
    Ok(())
}

/// `main`: a `.js` file inside the plugin folder, not under `ui/` or `__ps/`, reached through no
/// link, and present. Returns it with `/` between folders.
fn check_main(folder: &Path, raw: Option<&toml::Value>) -> Result<String, String> {
    let main = raw
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "main is the path of its code, like \"plugin.js\"".to_string())?;
    let rel = main.replace('\\', "/");
    let parts: Vec<&str> = rel.split('/').collect();
    if rel.starts_with('/')
        || rel.contains(':')
        || !rel.ends_with(".js")
        || parts.iter().any(|p| matches!(*p, "" | "." | ".."))
    {
        return Err(format!("main '{main}' must be a .js file inside its folder"));
    }
    if RESERVED_DIRS.contains(&parts[0]) {
        return Err(format!("main '{main}' can't be under {}/", parts[0]));
    }
    let mut here = folder.to_path_buf();
    for part in &parts {
        here.push(part);
        if is_link(&here) {
            return Err(format!("main '{main}' goes through a link"));
        }
    }
    if !here.is_file() {
        return Err(format!("its main file '{rel}' is missing"));
    }
    Ok(rel)
}

fn parse_sources(raw: Option<&toml::Value>) -> KernelResult<BTreeMap<String, Vec<String>>> {
    let Some(raw) = raw else { return Ok(BTreeMap::new()) };
    let table = raw.as_table().ok_or_else(|| KernelError::bad_request("plugin.toml [sources] must be a table."))?;
    table.iter().map(|(name, value)| {
        let invalid = || KernelError::bad_request(format!("Invalid model source '{name}': expected a name and a list of HTTPS base URLs."));
        if !is_valid_model_id(name) { return Err(invalid()); }
        let bases = value.as_array().ok_or_else(invalid)?.iter()
            .map(|value| value.as_str().map(str::to_owned).ok_or_else(invalid))
            .collect::<KernelResult<Vec<_>>>()?;
        validate_bases(&bases)?;
        Ok((name.clone(), bases))
    }).collect()
}

fn parse_models(raw: Option<&toml::Value>, sources: &BTreeMap<String, Vec<String>>, owner: &str) -> KernelResult<Vec<ModelItem>> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    let Some(tbl) = v.as_table() else {
        return Err(KernelError::bad_request("plugin.toml [models] must be a table."));
    };
    let mut out = Vec::new();
    for (id, item_v) in tbl {
        let Some(mt) = item_v.as_table() else {
            return Err(KernelError::bad_request(format!(
                "plugin.toml [models.{id}] must be a table."
            )));
        };
        let label = mt
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_string();
        if mt.contains_key("repo") || mt.contains_key("revision") {
            return Err(KernelError::bad_request(format!("Model '{id}' must declare download bases in [sources].")));
        }
        let license = mt
            .get("license")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut files = Vec::new();
        if let Some(farr) = mt.get("files").and_then(|v| v.as_array()) {
            for fv in farr {
                let Some(ft) = fv.as_table() else {
                    return Err(KernelError::bad_request(format!(
                        "plugin.toml [models.{id}] files entries must be tables."
                    )));
                };
                let rel_path = req_str(ft, "path")?;
                if ft.contains_key("url") || ft.contains_key("source") {
                    return Err(KernelError::bad_request(format!("Model '{id}' file '{rel_path}' must use from = \"source:path\".")));
                }
                let local_only = ft.get("local_only").and_then(|v| v.as_bool()).unwrap_or(false);
                let from = match opt_str(ft, "from")? {
                    None if local_only => None,
                    Some(reference) if !local_only => {
                        let (name, path) = reference.split_once(':').ok_or_else(|| {
                            KernelError::bad_request(format!("Model '{id}' file '{rel_path}' must use from = \"source:path\"."))
                        })?;
                        let bases = sources.get(name).ok_or_else(|| KernelError::bad_request(format!("Unknown model source '{name}'.")))?;
                        Some(FileSource { name: name.to_owned(), path: clean_model_rel_path(path)?, bases: bases.clone() })
                    }
                    _ => return Err(KernelError::bad_request(format!("Model '{id}' file '{rel_path}' must declare exactly one of from or local_only."))),
                };
                let sha256 = opt_str(ft, "sha256")?.unwrap_or_default();
                let size_mb = ft
                    .get("size_mb")
                    .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
                    .unwrap_or(0.0);
                let size_bytes = ft
                    .get("size_bytes")
                    .and_then(|v| v.as_integer())
                    .and_then(|i| u64::try_from(i).ok());
                let readable_side_file = ft
                    .get("readable_side_file")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let alt = match ft.get("alt") {
                    None => Vec::new(),
                    Some(v) => v
                        .as_array()
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                        .ok_or_else(|| {
                            KernelError::bad_request(format!(
                                "plugin.toml [models.{id}] file '{rel_path}': alt is a list of file names."
                            ))
                        })?,
                };
                let optional = ft.get("optional").and_then(|v| v.as_bool()).unwrap_or(false);
                let discover = ft.get("discover").map(|value| {
                    serde_json::from_value(toml_to_json(value)).map_err(|error| {
                        KernelError::bad_request(format!("Model '{id}', file '{rel_path}': invalid discovery: {error}"))
                    })
                }).transpose()?;
                files.push(ModelFile {
                    rel_path,
                    from,
                    alt,
                    discover,
                    optional,
                    local_only,
                    sha256,
                    size_mb,
                    size_bytes,
                    pin_sha256: ft.get("pin_sha256").and_then(|v| v.as_bool()).unwrap_or(false),
                    readable_side_file,
                });
            }
        }
        let dir = mt.get("dir").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let lookup_preinstalled = mt.get("lookup_preinstalled").and_then(|v| v.as_bool()).unwrap_or(false);
        if lookup_preinstalled && !crate::models::is_valid_model_id(&dir) {
            return Err(KernelError::bad_request("A preinstalled model needs a single directory name."));
        }
        let sampling = mt.get("sampling").map(|value| {
            let table = value.as_table()
                .ok_or_else(|| KernelError::bad_request(format!("plugin.toml [models.{id}.sampling] must be a table.")))?;
            let number = |name: &str, valid: fn(f64) -> bool| -> KernelResult<Option<f64>> {
                let Some(raw) = table.get(name) else { return Ok(None) };
                raw.as_float().or_else(|| raw.as_integer().map(|n| n as f64)).filter(|n| valid(*n)).map(Some)
                    .ok_or_else(|| KernelError::bad_request(format!("Model '{id}' sampling.{name} is out of range.")))
            };
            Ok::<_, KernelError>(crate::models::Sampling {
                temperature: number("temperature", |n| (0.0..=2.0).contains(&n))?,
                top_p: number("top_p", |n| n > 0.0 && n <= 1.0)?,
            })
        }).transpose()?;
        let group = mt.get("group").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if group == "llm" && !crate::llm::HAS_BUILTIN { continue; }
        let required = mt.get("required").and_then(|v| v.as_bool()).unwrap_or(false);
        let default = mt.get("default").and_then(|v| v.as_bool()).unwrap_or(false);
        out.push(ModelItem {
            id: id.clone(),
            dir,
            lookup_preinstalled,
            group,
            required,
            label,
            files,
            license,
            sampling,
            default,
            owner: owner.to_string(),
        });
    }
    Ok(out)
}

#[cfg(test)]
#[test]
fn named_model_sources_parse_in_order_and_refuse_the_old_format() {
    let manifest: toml::Table = toml::from_str(r#"
        [sources]
        weights = ["https://huggingface.co/org/repo/resolve/1234567", "https://backup.example/files"]
        [models.small]
        license = "MIT"
        default = true
        files = [{path = "local.onnx", from = "weights:nested/model.onnx", size_bytes = 4, sha256 = "aaaa"}]
    "#).unwrap();
    let sources = parse_sources(manifest.get("sources")).unwrap();
    let items = parse_models(manifest.get("models"), &sources, "plugin:example").unwrap();
    assert!(items[0].default);
    let file = &items[0].files[0];
    assert_eq!(file.size_bytes, Some(4));
    assert_eq!(file.sha256, "aaaa");
    let from = file.from.as_ref().unwrap();
    assert_eq!(from.name, "weights");
    assert_eq!(from.path, "nested/model.onnx");
    assert_eq!(from.bases, sources["weights"]);

    for value in ["from = 'unknown:small.onnx'", "from = 'weights'", "from = 'weights:'", "url = 'https://huggingface.co/file.onnx'"] {
        let raw = format!("[small]\nfiles = [{{path = 'local.onnx', {value}}}]");
        let table: toml::Value = toml::from_str(&raw).unwrap();
        assert!(parse_models(Some(&table), &sources, "plugin:example").is_err(), "{value}");
    }
    for value in ["[]", "'https://huggingface.co'", "['http://huggingface.co']", "['https://huggingface.co/org/repo/resolve/main']"] {
        let table: toml::Value = toml::from_str(&format!("weights = {value}")).unwrap();
        assert!(parse_sources(Some(&table)).is_err(), "{value}");
    }
}

/// `required_when = { <setting> = "<value>" }` on a model: required while that setting has that value.
fn parse_model_requirements(raw: Option<&toml::Value>, name: &str) -> KernelResult<BTreeMap<String, (String, String)>> {
    let mut requirements = BTreeMap::new();
    for (id, item) in raw.and_then(|v| v.as_table()).into_iter().flatten() {
        let Some(condition) = item.as_table().and_then(|table| table.get("required_when")) else { continue };
        let pair = condition.as_table().filter(|table| table.len() == 1)
            .and_then(|table| table.iter().next())
            .and_then(|(key, value)| Some((key, value.as_str()?)));
        let Some((key, value)) = pair else {
            return Err(KernelError::bad_request(format!(
                "Model '{id}' requires one setting and string value in required_when."
            )));
        };
        requirements.insert(id.clone(), (format!("{name}.{key}"), value.to_owned()));
    }
    Ok(requirements)
}

pub(super) fn parse_settings(
    raw: Option<&serde_json::Value>,
    plugin_name: &str,
    owner: &str,
    source: &str,
) -> KernelResult<Vec<SettingSpec>> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    let Some(tbl) = v.as_object() else {
        return Err(KernelError::bad_request(format!("{source} [settings] must be a table.")));
    };
    let mut out = Vec::new();
    for (k, sv) in tbl {
        let Some(st) = sv.as_object() else {
            return Err(KernelError::bad_request(format!(
                "{source} [settings.{k}] must be a table."
            )));
        };
        let full_key = if k.contains('.') {
            if !k.starts_with(&format!("{plugin_name}.")) {
                return Err(KernelError::bad_request(format!(
                    "Plugin '{plugin_name}' can't declare another plugin's setting '{k}'."
                )));
            }
            k.clone()
        } else {
            format!("{plugin_name}.{k}")
        };
        let kind = st
            .get("type")
            .or_else(|| st.get("kind"))
            .and_then(|v| v.as_str())
            .unwrap_or("string")
            .to_string();
        let title = st
            .get("title")
            .or_else(|| st.get("label"))
            .and_then(|v| v.as_str())
            .unwrap_or(k)
            .to_string();
        let description = st
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let default = st
            .get("default")
            .cloned()
            .unwrap_or_else(|| json!(null));
        let choices = st
            .get("choices")
            .or_else(|| st.get("enum"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let min = st
            .get("min")
            .and_then(|v| v.as_f64());
        let max = st
            .get("max")
            .and_then(|v| v.as_f64());
        let secret = st.get("secret").and_then(|v| v.as_bool()).unwrap_or(false);
        // B1 (CONTRACTS.md §1): a tuned heuristic and when it applies.
        let heuristic = st.get("heuristic").and_then(|v| v.as_bool()).unwrap_or(false);
        let applies = st.get("applies").and_then(|v| v.as_str()).unwrap_or("").to_string();
        out.push(SettingSpec {
            key: full_key,
            owner: owner.to_string(),
            kind,
            title,
            description,
            default,
            choices,
            min,
            max,
            secret,
            heuristic,
            applies,
        });
    }
    Ok(out)
}

fn parse_pages(raw: Option<&toml::Value>) -> KernelResult<Vec<ManifestPage>> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    let Some(arr) = v.as_array() else {
        return Err(KernelError::bad_request("plugin.toml [[pages]] must be an array."));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(t) = item.as_table() else {
            return Err(KernelError::bad_request("plugin.toml [[pages]] entry must be a table."));
        };
        let id = req_str(t, "id")?;
        let title = opt_str(t, "title")?.unwrap_or_else(|| id.clone());
        let kit = match opt_str(t, "kit")? {
            Some(k) => FrameKit::parse(&k)?,
            None => FrameKit::Core,
        };
        let scripts = str_array(t.get("scripts"))?;
        let styles = str_array(t.get("styles"))?;
        for rel in scripts.iter().chain(styles.iter()) {
            validate_rel_asset_path(rel)?;
        }
        let kinds = match t.get("kinds") {
            None => None,
            Some(_) => Some(str_array(t.get("kinds"))?),
        };
        out.push(ManifestPage {
            id,
            title,
            slot: opt_str(t, "slot")?,
            screen: opt_str(t, "screen")?,
            step: opt_str(t, "step")?,
            tool: opt_str(t, "tool")?,
            kinds,
            kit,
            scripts,
            styles,
        });
    }
    Ok(out)
}

fn parse_llm_table(raw: Option<&toml::Value>) -> KernelResult<BTreeMap<String, Value>> {
    let Some(v) = raw else {
        return Ok(BTreeMap::new());
    };
    let Some(t) = v.as_table() else {
        return Err(KernelError::bad_request("plugin.toml [llm] must be a table."));
    };
    let mut out = BTreeMap::new();
    for (k, val) in t {
        out.insert(k.clone(), toml_to_json(val));
    }
    Ok(out)
}

fn str_array(raw: Option<&toml::Value>) -> KernelResult<Vec<String>> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    let Some(arr) = v.as_array() else {
        return Err(KernelError::bad_request("Expected an array of strings."));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| KernelError::bad_request("Array entries must be strings."))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn toml_to_json(v: &toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s.clone()),
        toml::Value::Integer(i) => json!(i),
        toml::Value::Float(f) => json!(f),
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(dt) => Value::String(dt.to_string()),
        toml::Value::Array(arr) => Value::Array(arr.iter().map(toml_to_json).collect()),
        toml::Value::Table(tbl) => {
            let mut m = serde_json::Map::new();
            for (k, val) in tbl {
                m.insert(k.clone(), toml_to_json(val));
            }
            Value::Object(m)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_validates_permissions_and_rejects_bad_keys() {
        let dir = std::env::temp_dir().join(format!("ps_manifest_{}", std::process::id()));
        let plug = dir.join("demo-plug");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&plug).unwrap();
        fs::write(
            plug.join("plugin.toml"),
            r#"
api = "1"
name = "demo-plug"
title = "Demo Plugin"
version = "0.1.0"
main = "index.js"
permissions = ["library", "exports"]
extra_data_types = [".vrm2"]

[settings.scale]
type = "integer"
default = 4
min = 1
max = 16
"#,
        )
        .unwrap();
        fs::write(plug.join("index.js"), "definePlugin({});").unwrap();

        let m = load_manifest(&plug, true).unwrap();
        assert_eq!(m.name, "demo-plug");
        assert!(m.has_permission("exports"));
        assert_eq!(m.settings.len(), 1);
        assert_eq!(m.settings[0].key, "demo-plug.scale");

        let scanned = scan_plugin_files(&m).unwrap();
        assert!(scanned.js_files.contains_key("index.js"));

        // Unknown permission rejected.
        fs::write(
            plug.join("plugin.toml"),
            "api=\"1\"\nname=\"demo-plug\"\ntitle=\"X\"\nversion=\"1\"\nmain=\"index.js\"\npermissions=[\"shell\"]\n",
        )
        .unwrap();
        assert!(load_manifest(&plug, true).is_err());

        // NEVER_TYPES file in folder rejected.
        fs::write(
            plug.join("plugin.toml"),
            "api=\"1\"\nname=\"demo-plug\"\ntitle=\"X\"\nversion=\"1\"\nmain=\"index.js\"\n",
        )
        .unwrap();
        fs::write(plug.join("bad.exe"), b"nope").unwrap();
        let m2 = load_manifest(&plug, true).unwrap();
        assert!(scan_plugin_files(&m2).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    fn plugin_dir(tag: &str, folder: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ps_manifest_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let plug = dir.join(folder);
        fs::create_dir_all(&plug).unwrap();
        fs::write(plug.join("plugin.js"), "definePlugin({});").unwrap();
        (dir, plug)
    }

    fn toml_with(name: &str, api: &str, main: &str, extra: &str) -> String {
        format!("api = \"{api}\"\nname = \"{name}\"\nversion = \"1.0.0\"\nmain = \"{main}\"\n{extra}")
    }

    fn refusal(plug: &Path, toml: &str) -> String {
        fs::write(plug.join("plugin.toml"), toml).unwrap();
        load_manifest(plug, true).expect_err(toml).message
    }

    #[test]
    fn main_must_be_a_js_file_inside_the_folder() {
        let (dir, plug) = plugin_dir("main", "demo");
        for bad in ["../x.js", "C:/x.js", "/x.js", "plugin.ts", "plugin.mjs", "sub/./plugin.js"] {
            let msg = refusal(&plug, &toml_with("demo", "1", bad, ""));
            assert!(msg.contains("must be a .js file inside its folder"), "{bad}: {msg}");
        }
        fs::create_dir_all(plug.join("ui")).unwrap();
        fs::write(plug.join("ui").join("x.js"), "").unwrap();
        let msg = refusal(&plug, &toml_with("demo", "1", "ui/x.js", ""));
        assert!(msg.contains("can't be under ui/"), "{msg}");
        let msg = refusal(&plug, &toml_with("demo", "1", "__ps/x.js", ""));
        assert!(msg.contains("can't be under __ps/"), "{msg}");
        let msg = refusal(&plug, &toml_with("demo", "1", "gone.js", ""));
        assert!(msg.contains("its main file 'gone.js' is missing"), "{msg}");
        let msg = refusal(&plug, "api = \"1\"\nname = \"demo\"\nversion = \"1\"\n");
        assert!(msg.contains("main is the path of its code"), "{msg}");
        // `entry` is not a key.
        let msg = refusal(&plug, "api = \"1\"\nname = \"demo\"\nversion = \"1\"\nentry = \"plugin.js\"\n");
        assert!(msg.contains("unknown keys: entry"), "{msg}");
        fs::write(plug.join("plugin.toml"), toml_with("demo", "1", "plugin.js", "")).unwrap();
        assert_eq!(load_manifest(&plug, true).unwrap().main, "plugin.js");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_must_be_valid_and_match_its_folder() {
        let (dir, plug) = plugin_dir("name", "demo");
        let msg = refusal(&plug, &toml_with("other", "1", "plugin.js", ""));
        assert!(msg.contains("its folder is 'demo' but its manifest names 'other'"), "{msg}");
        for bad in ["Demo", "d", "-demo", "demo-", "de mo", "1demo"] {
            let msg = refusal(&plug, &toml_with(bad, "1", "plugin.js", ""));
            assert!(msg.contains("its name must be"), "{bad}: {msg}");
        }
        // A plugin installed from elsewhere doesn't need its folder's name.
        fs::write(plug.join("plugin.toml"), toml_with("other", "1", "plugin.js", "")).unwrap();
        assert_eq!(load_manifest(&plug, false).unwrap().name, "other");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn api_must_be_a_range_within_plugin_api_1() {
        let (dir, plug) = plugin_dir("api", "demo");
        for ok in ["1", "1.0", "1.2", ">=1.0,<2", ">=1.1, <1.9", "==1.0", ">=1,<2,!=1.3"] {
            fs::write(plug.join("plugin.toml"), toml_with("demo", ok, "plugin.js", "")).unwrap();
            load_manifest(&plug, true).unwrap_or_else(|e| panic!("{ok}: {}", e.message));
        }
        for (bad, why) in [
            ("2", "plugin API 2"),
            (">=1.0", "within one plugin API"),
            (">=1.0,<3", "within one plugin API"),
            ("<2", "within one plugin API"),
            ("<1", "plugin API 0"),
            (">=2,<1", "admits no version"),
            ("one", "isn't a version or range"),
            ("1.x", "isn't a version or range"),
            ("~1", "isn't a version or range"),
            ("1.0.0", "isn't a version or range"),
        ] {
            let msg = refusal(&plug, &toml_with("demo", bad, "plugin.js", ""));
            assert!(msg.contains(why), "{bad}: {msg}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_keys_and_main_window_scripts_are_refused() {
        let (dir, plug) = plugin_dir("keys", "demo");
        let msg = refusal(&plug, &toml_with("demo", "1", "plugin.js", "colour = \"red\"\nzeta = 1\n"));
        assert!(msg.contains("unknown keys: colour, zeta"), "{msg}");
        for extra in ["scripts = [\"ui/a.js\"]\n", "[ui]\nscripts = [\"ui/a.js\"]\n"] {
            let msg = refusal(&plug, &toml_with("demo", "1", "plugin.js", extra));
            assert!(msg.contains("unknown keys"), "{extra}: {msg}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_must_be_utf8_and_within_its_size_caps() {
        let (dir, plug) = plugin_dir("code", "demo");
        fs::write(plug.join("plugin.toml"), toml_with("demo", "1", "plugin.js", "")).unwrap();
        let m = load_manifest(&plug, true).unwrap();
        fs::write(plug.join("lib.js"), [0x66u8, 0x6f, 0xff, 0xfe]).unwrap();
        let msg = scan_plugin_files(&m).unwrap_err().message;
        assert!(msg.contains("'lib.js' isn't UTF-8"), "{msg}");
        fs::remove_file(plug.join("lib.js")).unwrap();

        let chunk = "/* padding */".repeat(1024 * 1024 / 13 + 1);
        for i in 0..=(MAX_TOTAL_CODE_BYTES / (1024 * 1024)) {
            fs::write(plug.join(format!("pad{i}.js")), &chunk).unwrap();
        }
        let msg = scan_plugin_files(&m).unwrap_err().message;
        assert!(msg.contains("more than 16 MB"), "{msg}");
        for i in 0..=(MAX_TOTAL_CODE_BYTES / (1024 * 1024)) {
            fs::remove_file(plug.join(format!("pad{i}.js"))).unwrap();
        }

        fs::create_dir_all(plug.join("lib")).unwrap();
        for i in 0..MAX_ENGINE_FILES {
            fs::write(plug.join("lib").join(format!("m{i}.json")), "{}").unwrap();
        }
        let msg = scan_plugin_files(&m).unwrap_err().message;
        assert!(msg.contains("more than 500"), "{msg}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn links_inside_the_plugin_folder_are_refused() {
        let (dir, plug) = plugin_dir("links", "demo");
        fs::write(plug.join("plugin.toml"), toml_with("demo", "1", "plugin.js", "")).unwrap();
        let outside = dir.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("x.js"), "").unwrap();
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J", &plug.join("lib").to_string_lossy(), &outside.to_string_lossy()])
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success());
        let m = load_manifest(&plug, true).unwrap();
        let msg = scan_plugin_files(&m).unwrap_err().message;
        assert!(msg.contains("'lib' is a link"), "{msg}");
        // A main reached through the link is refused when the manifest loads.
        let msg = refusal(&plug, &toml_with("demo", "1", "lib/x.js", ""));
        assert!(msg.contains("goes through a link"), "{msg}");
        let _ = fs::remove_dir(plug.join("lib"));
        let _ = fs::remove_dir_all(&dir);
    }
}
