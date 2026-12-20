//! Generic settings & secrets persistence plus plugin-declared `[settings.*]` schemas.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::errors::{KernelError, KernelResult};
use crate::project::{atomic_write_json, is_link};

pub const SETTINGS_FILE: &str = "settings.json";
pub const SECRETS_FILE: &str = "secrets.json";

/// Schema for a plugin-declared or kernel setting entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettingSpec {
    pub key: String,
    pub owner: String,
    /// `"string" | "integer" | "number" | "boolean" | "enum" | "object"`
    pub kind: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub default: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default)]
    pub secret: bool,
    /// A tuned value that changes what the app makes: listed by
    /// `heuristics_list`, and `POLYSPRITE_H_<ID>` (the id after `<plugin>.`, upper case) overrides it.
    #[serde(default)]
    pub heuristic: bool,
    /// When a heuristic is used.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub applies: String,
}

impl SettingSpec {
    pub fn kernel(key: &str, kind: &str, title: &str, default: Value, secret: bool) -> Self {
        Self {
            key: key.into(), owner: "kernel".into(), kind: kind.into(), title: title.into(),
            default, secret, description: String::new(), choices: vec![], min: None, max: None,
            heuristic: false, applies: String::new(),
        }
    }

    pub fn validate_value(&self, val: &Value) -> KernelResult<Value> {
        if val.is_null() {
            return Ok(self.default.clone());
        }
        match self.kind.as_str() {
            "string" => {
                if !val.is_string() {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be text.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                }
            }
            "boolean" => {
                if !val.is_boolean() {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be true or false.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                }
            }
            "integer" => {
                let Some(n) = val.as_i64() else {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be a whole number.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                };
                if let Some(lo) = self.min {
                    if (n as f64) < lo {
                        return Err(KernelError::bad_request(format!(
                            "Setting '{}' must be at least {lo}.",
                            self.key
                        ))
                        .with_field(self.key.clone()));
                    }
                }
                if let Some(hi) = self.max {
                    if (n as f64) > hi {
                        return Err(KernelError::bad_request(format!(
                            "Setting '{}' must be at most {hi}.",
                            self.key
                        ))
                        .with_field(self.key.clone()));
                    }
                }
            }
            "number" => {
                let Some(n) = val.as_f64().filter(|f| f.is_finite()) else {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be a finite number.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                };
                if let Some(lo) = self.min {
                    if n < lo {
                        return Err(KernelError::bad_request(format!(
                            "Setting '{}' must be at least {lo}.",
                            self.key
                        ))
                        .with_field(self.key.clone()));
                    }
                }
                if let Some(hi) = self.max {
                    if n > hi {
                        return Err(KernelError::bad_request(format!(
                            "Setting '{}' must be at most {hi}.",
                            self.key
                        ))
                        .with_field(self.key.clone()));
                    }
                }
            }
            "enum" => {
                if !self.choices.is_empty() && !self.choices.contains(val) {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be one of the allowed choices.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                }
            }
            "object" => {
                if !val.is_object() {
                    return Err(KernelError::bad_request(format!(
                        "Setting '{}' must be an object.",
                        self.key
                    ))
                    .with_field(self.key.clone()));
                }
            }
            _ => {}
        }
        Ok(val.clone())
    }
}

/// Mask a secret for display without exposing it: `••••` plus its last four symbols when it is eight
/// symbols or longer, `••••` when shorter, empty for none.
pub fn mask_secret(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let count = raw.chars().count();
    if count < 8 {
        return "••••".to_string();
    }
    let tail: String = raw.chars().skip(count - 4).collect();
    format!("••••{tail}")
}

/// Callback invoked whenever settings change.
pub type SettingsHook = Arc<dyn Fn(&Map<String, Value>) + Send + Sync>;

struct Inner {
    values: Map<String, Value>,
    secrets: HashMap<String, String>,
    specs: BTreeMap<String, SettingSpec>,
    hooks: Vec<SettingsHook>,
}

/// Thread-safe persistence for `settings.json` and `secrets.json`.
pub struct SettingsManager {
    settings_path: PathBuf,
    secrets_path: PathBuf,
    inner: RwLock<Inner>,
}

impl SettingsManager {
    pub fn new(data_dir: PathBuf) -> Self {
        let settings_path = data_dir.join(SETTINGS_FILE);
        let secrets_path = data_dir.join(SECRETS_FILE);
        let values = read_json_file(&settings_path, SETTINGS_FILE).unwrap_or_default();
        let secrets = read_secrets_file(&secrets_path)
            .map(|raw| readable_secrets(&raw))
            .unwrap_or_default();

        Self {
            settings_path,
            secrets_path,
            inner: RwLock::new(Inner {
                values,
                secrets,
                specs: BTreeMap::new(),
                hooks: Vec::new(),
            }),
        }
    }

    pub fn register_spec(&self, spec: SettingSpec) -> KernelResult<()> {
        if spec.key.trim().is_empty() {
            return Err(KernelError::bad_request("Setting key cannot be empty."));
        }
        if let Some(plugin) = spec.owner.strip_prefix("plugin:") {
            if !spec.key.starts_with(&format!("{plugin}.")) {
                return Err(KernelError::bad_request("A plugin may only declare settings in its own namespace."));
            }
        }
        let mut guard = self.inner.write().unwrap();
        if let Some(existing) = guard.specs.get(&spec.key) {
            if existing.owner != spec.owner {
                return Err(KernelError::bad_request(format!(
                    "Setting '{}' is already declared by '{}'.",
                    spec.key, existing.owner
                )));
            }
        }
        guard.specs.insert(spec.key.clone(), spec);
        Ok(())
    }

    pub fn unregister_owner(&self, owner: &str) {
        let mut guard = self.inner.write().unwrap();
        guard.specs.retain(|_, s| s.owner != owner);
    }

    pub fn specs(&self) -> Vec<SettingSpec> {
        self.inner.read().unwrap().specs.values().cloned().collect()
    }

    pub fn on_change(&self, hook: SettingsHook) {
        self.inner.write().unwrap().hooks.push(hook);
    }

    /// Every declared setting (stored value or default) with secrets masked (`<key>` masked and
    /// `<key>_set`). Values stored under keys nothing declares are not returned.
    pub fn get_all_public(&self) -> Map<String, Value> {
        let guard = self.inner.read().unwrap();
        let mut out = Map::new();
        for (k, spec) in &guard.specs {
            if spec.secret {
                let raw = guard.secrets.get(k).map(|s| s.as_str()).unwrap_or("");
                out.insert(k.clone(), Value::String(mask_secret(raw)));
                out.insert(format!("{k}_set"), Value::Bool(!raw.is_empty()));
            } else {
                out.insert(k.clone(), current_value(spec, &guard.values));
            }
        }
        out
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        let guard = self.inner.read().unwrap();
        if is_secret_key(&guard.specs, key) {
            return guard
                .secrets
                .get(key)
                .map(|s| Value::String(mask_secret(s)));
        }
        if let Some(spec) = guard.specs.get(key) {
            return Some(current_value(spec, &guard.values));
        }
        guard.values.get(key).cloned()
    }

    /// Retrieve an unmasked secret value for internal runtime use only.
    pub fn get_secret(&self, key: &str) -> Option<String> {
        self.inner
            .read()
            .unwrap()
            .secrets
            .get(key)
            .filter(|s| !s.is_empty())
            .cloned()
    }

    /// Read a credential and check its binding under the same lock.
    pub(crate) fn get_bound_secret(&self, key: &str, binding: &str, target: &str) -> Option<String> {
        let guard = self.inner.read().unwrap();
        if guard.secrets.get(binding).map(String::as_str) != Some(target) {
            return None;
        }
        guard.secrets.get(key).filter(|value| !value.is_empty()).cloned()
    }

    /// Return all settings scoped to a plugin (`plugin.<name>.<key>` and `<name>.<key>`).
    pub fn plugin_settings(&self, plugin_name: &str) -> Map<String, Value> {
        let guard = self.inner.read().unwrap();
        let owner = format!("plugin:{plugin_name}");
        let prefix = format!("{plugin_name}.");
        let mut out = Map::new();
        for (k, spec) in &guard.specs {
            if spec.owner == owner {
                let short = k.strip_prefix(&prefix).unwrap_or(k).to_string();
                let val = if spec.secret {
                    let raw = guard.secrets.get(k).map(|s| s.as_str()).unwrap_or("");
                    Value::String(mask_secret(raw))
                } else {
                    current_value(spec, &guard.values)
                };
                out.insert(short, val);
            }
        }
        out
    }

    /// Apply a partial settings update. Every key must be a declared setting (a `<key>_set` echo of
    /// the public view is ignored); values are checked against their schema. Secrets go to
    /// `secrets.json` (protected with Windows DPAPI for the current user), never to `settings.json`.
    /// Neither file is overwritten when it can't be read, and secrets.json entries this update doesn't
    /// name (other features' keys, entries from another machine) are kept as they are.
    pub fn update(&self, patch: Map<String, Value>) -> KernelResult<Map<String, Value>> {
        self.update_with(|_| patch)
    }

    pub(crate) fn update_object_entry(&self, key: &str, entry: &str, value: Value) -> KernelResult<Map<String, Value>> {
        self.update_with(|values| {
            let mut object = values.get(key).and_then(Value::as_object).cloned().unwrap_or_default();
            object.insert(entry.to_owned(), value);
            Map::from_iter([(key.to_owned(), Value::Object(object))])
        })
    }

    fn update_with(
        &self,
        build: impl FnOnce(&Map<String, Value>) -> Map<String, Value>,
    ) -> KernelResult<Map<String, Value>> {
        let hooks: Vec<SettingsHook>;
        {
            let mut guard = self.inner.write().unwrap();
            let patch = build(&guard.values);

            let mut public_changes: Vec<(String, Value)> = Vec::new();
            let mut secret_changes: Vec<(String, String)> = Vec::new();
            for (k, raw_v) in &patch {
                if let Some(base) = k.strip_suffix("_set") {
                    if guard.specs.get(base).map(|s| s.secret).unwrap_or(false) {
                        continue;
                    }
                }
                let Some(spec) = guard.specs.get(k) else {
                    return Err(KernelError::bad_request(format!(
                        "'{}' isn't a setting Polysprite knows; nothing was saved.",
                        k.chars().take(80).collect::<String>()
                    ))
                    .with_field(k.clone()));
                };
                let v = spec.validate_value(raw_v)?;
                if spec.secret {
                    let s = v.as_str().unwrap_or("").trim().to_string();
                    // A masked value sent back unchanged by a form keeps the stored secret.
                    if !s.starts_with("••••") {
                        secret_changes.push((k.clone(), s));
                    }
                } else {
                    public_changes.push((k.clone(), v));
                }
            }

            let secret_keys: Vec<String> = guard
                .specs
                .values()
                .filter(|s| s.secret)
                .map(|s| s.key.clone())
                .collect();

            if !public_changes.is_empty() {
                let mut on_disk = read_json_file(&self.settings_path, SETTINGS_FILE)?;
                for k in &secret_keys {
                    on_disk.remove(k);
                }
                for (k, v) in &public_changes {
                    on_disk.insert(k.clone(), v.clone());
                }
                atomic_write_json(&self.settings_path, &Value::Object(on_disk.clone()))?;
                guard.values = on_disk;
            }
            if !secret_changes.is_empty() {
                let readable = write_secrets_file(&self.secrets_path, &secret_changes)?;
                guard.secrets = readable;
            }
            hooks = guard.hooks.clone();
        }

        let public = self.get_all_public();
        for hook in hooks {
            hook(&public);
        }
        Ok(public)
    }
}

impl SettingsManager {
    /// A plugin saves its own declared settings (`ctx.me.setSettings(patch)`): short keys as in its
    /// plugin.toml, each validated like the Plugins dialog's settings. Another plugin's key or an
    /// undeclared one is refused and nothing is saved.
    pub fn update_own(&self, plugin_name: &str, patch: &Map<String, Value>) -> KernelResult<Map<String, Value>> {
        let owner = format!("plugin:{plugin_name}");
        let mut full = Map::new();
        {
            let guard = self.inner.read().unwrap();
            for (k, v) in patch {
                let key = if k.contains('.') { k.clone() } else { format!("{plugin_name}.{k}") };
                match guard.specs.get(&key) {
                    Some(spec) if spec.owner == owner => {
                        full.insert(key, v.clone());
                    }
                    _ => {
                        return Err(KernelError::bad_request(format!(
                            "'{}' isn't a setting this plugin declares; nothing was saved.",
                            k.chars().take(80).collect::<String>()
                        ))
                        .with_field(k.clone()))
                    }
                }
            }
        }
        self.update(full)?;
        Ok(self.plugin_settings(plugin_name))
    }

    /// Every declared heuristic: `{heuristics: [{id, what, value,
    /// default, from, allowed, applies}]}`, `from` being "env", "settings" or "default".
    pub fn heuristics_list(&self) -> Value {
        let guard = self.inner.read().unwrap();
        let mut items: Vec<Value> = guard
            .specs
            .values()
            .filter(|s| s.heuristic)
            .map(|spec| {
                let (value, from) = resolve_heuristic(spec, guard.values.get(&spec.key));
                let allowed = if spec.kind == "enum" {
                    json!({ "choices": spec.choices })
                } else {
                    json!({ "min": spec.min, "max": spec.max })
                };
                json!({
                    "id": heuristic_id(&spec.key),
                    "what": spec.title,
                    "value": value,
                    "default": spec.default,
                    "from": from,
                    "allowed": allowed,
                    "applies": spec.applies,
                })
            })
            .collect();
        items.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        json!({ "heuristics": items })
    }

    /// Set one heuristic by its id; `null` goes back to the default.
    pub fn heuristics_set(&self, id: &str, value: &Value) -> KernelResult<Value> {
        let hid = id.trim();
        let spec = {
            let guard = self.inner.read().unwrap();
            guard.specs.values().find(|s| s.heuristic && heuristic_id(&s.key) == hid).cloned()
        };
        let Some(spec) = spec else {
            return Err(KernelError::bad_request(format!("No heuristic '{hid}'."))
                .with_fix(json!({ "tool": "settings_heuristics_list", "args": {}, "needs_user_ok": false })));
        };
        if value.is_null() {
            let hooks = {
                let mut guard = self.inner.write().unwrap();
                let mut on_disk = read_json_file(&self.settings_path, SETTINGS_FILE)?;
                on_disk.remove(&spec.key);
                atomic_write_json(&self.settings_path, &Value::Object(on_disk.clone()))?;
                guard.values = on_disk;
                guard.hooks.clone()
            };
            let public = self.get_all_public();
            for hook in hooks {
                hook(&public);
            }
        } else {
            let Some(v) = check_heuristic(&spec, value) else {
                return Err(KernelError::bad_request(if spec.kind == "enum" {
                    let names: Vec<String> =
                        spec.choices.iter().map(|c| c.as_str().unwrap_or("").to_string()).collect();
                    format!("{hid} takes one of: {}.", names.join(", "))
                } else {
                    format!(
                        "{hid} takes a number from {} to {}.",
                        format_bound(spec.min.unwrap_or(f64::NEG_INFINITY)),
                        format_bound(spec.max.unwrap_or(f64::INFINITY))
                    )
                }));
            };
            let mut patch = Map::new();
            patch.insert(spec.key.clone(), v);
            self.update(patch)?;
        }
        Ok(self.heuristics_list())
    }
}

/// A heuristic's id: its key after `<plugin>.`.
fn heuristic_id(key: &str) -> &str {
    key.split_once('.').map(|(_, rest)| rest).unwrap_or(key)
}

/// A float as text with at least one decimal: `0.0`, `0.1`, `30.0`.
fn format_bound(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// The value as stored, or None when it isn't allowed: a number within
/// min..max (text is read as a number), or one of the choices (lower case).
fn check_heuristic(spec: &SettingSpec, v: &Value) -> Option<Value> {
    if spec.kind == "enum" {
        let w = v.as_str()?.trim().to_lowercase();
        let ok = spec.choices.iter().any(|c| c.as_str() == Some(w.as_str()));
        return ok.then(|| Value::String(w));
    }
    let x = match v {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    let lo = spec.min.unwrap_or(f64::NEG_INFINITY);
    let hi = spec.max.unwrap_or(f64::INFINITY);
    (x.is_finite() && lo <= x && x <= hi).then(|| json!(x))
}

/// What a heuristic is now: `POLYSPRITE_H_<ID>` when allowed, else the saved value
/// when allowed, else the default.
fn resolve_heuristic(spec: &SettingSpec, saved: Option<&Value>) -> (Value, &'static str) {
    let env = format!("POLYSPRITE_H_{}", heuristic_id(&spec.key).to_uppercase());
    if let Ok(raw) = std::env::var(&env) {
        if let Some(v) = check_heuristic(spec, &Value::String(raw)) {
            return (v, "env");
        }
    }
    if let Some(v) = saved.and_then(|s| check_heuristic(spec, s)) {
        return (v, "settings");
    }
    (spec.default.clone(), "default")
}

/// A setting's current value: a heuristic resolves from env, saved, default; any other the
/// saved value or its default.
fn current_value(spec: &SettingSpec, values: &Map<String, Value>) -> Value {
    if spec.heuristic {
        return resolve_heuristic(spec, values.get(&spec.key)).0;
    }
    values.get(&spec.key).cloned().unwrap_or_else(|| spec.default.clone())
}

fn is_secret_key(specs: &BTreeMap<String, SettingSpec>, key: &str) -> bool {
    specs.get(key).map(|s| s.secret).unwrap_or(false)
}

/// A JSON object file: empty when it doesn't exist; an error (and nothing changed) when it is a link
/// or can't be read as a JSON object, so a damaged file is never overwritten.
fn read_json_file(path: &Path, name: &str) -> KernelResult<Map<String, Value>> {
    if is_link(path) {
        return Err(KernelError::forbidden(format!(
            "{name} is a link; Polysprite only uses a real file there."
        )));
    }
    let raw = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(e) => return Err(KernelError::from_io(&e, Some(path), None)),
    };
    match serde_json::from_slice::<Value>(&raw) {
        Ok(Value::Object(m)) => Ok(m),
        _ => Err(KernelError::bad_request(format!(
            "{name} in the data folder can't be read (it isn't a JSON object), so nothing was saved. \
             Fix the file or move it away, then try again."
        ))),
    }
}

fn read_secrets_file(path: &Path) -> KernelResult<Map<String, Value>> {
    read_json_file(path, SECRETS_FILE)
}

/// The secrets this user can read: plain strings, and `dpapi:` strings that decrypt here. Other
/// entries (non-strings, another user's or machine's `dpapi:`) stay on disk untouched.
fn readable_secrets(raw: &Map<String, Value>) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (k, v) in raw {
        let Some(s) = v.as_str() else {
            continue;
        };
        let plain = if s.starts_with(DPAPI_PREFIX) {
            match dpapi::unprotect(s) {
                Some(p) => p,
                None => continue,
            }
        } else {
            s.to_string()
        };
        if !plain.is_empty() {
            out.insert(k.clone(), plain);
        }
    }
    out
}

/// Set (non-empty) or remove (empty) the named secrets in `secrets.json` with one file replacement,
/// keeping every other entry. On Windows values are protected with DPAPI, and plain-text strings
/// already in the file are protected on the way. Returns the readable secrets afterwards.
fn write_secrets_file(
    path: &Path,
    changes: &[(String, String)],
) -> KernelResult<HashMap<String, String>> {
    let mut data = read_secrets_file(path)?;
    if dpapi::AVAILABLE {
        let names: HashSet<&str> = changes.iter().map(|(k, _)| k.as_str()).collect();
        let keys: Vec<String> = data.keys().cloned().collect();
        for k in keys {
            if names.contains(k.as_str()) {
                continue;
            }
            if let Some(s) = data.get(&k).and_then(|v| v.as_str()) {
                if !s.is_empty() && !s.starts_with(DPAPI_PREFIX) {
                    let protected = dpapi::protect(s)?;
                    data.insert(k, Value::String(protected));
                }
            }
        }
    }
    for (k, v) in changes {
        if v.is_empty() {
            data.remove(k);
        } else if dpapi::AVAILABLE {
            data.insert(k.clone(), Value::String(dpapi::protect(v)?));
        } else {
            data.insert(k.clone(), Value::String(v.clone()));
        }
    }
    atomic_write_json(path, &Value::Object(data.clone()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(readable_secrets(&data))
}

/// Prefix of a value protected with Windows DPAPI (`"dpapi:<base64>"`), shared with the host's
/// worker-token reader.
pub const DPAPI_PREFIX: &str = "dpapi:";

/// Windows DPAPI (current user, no UI) for values at rest in `secrets.json`.
mod dpapi {
    use super::DPAPI_PREFIX;
    use crate::errors::{KernelError, KernelResult};

    #[cfg(windows)]
    pub const AVAILABLE: bool = true;
    #[cfg(not(windows))]
    pub const AVAILABLE: bool = false;

    #[cfg(windows)]
    fn run(input: &[u8], encrypt: bool) -> Option<Vec<u8>> {
        use windows_sys::Win32::Foundation::LocalFree;
        use windows_sys::Win32::Security::Cryptography::{
            CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
        };
        let data_in = CRYPT_INTEGER_BLOB {
            cbData: u32::try_from(input.len()).ok()?,
            pbData: input.as_ptr() as *mut u8,
        };
        let mut data_out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        // SAFETY: the input blob points at `input` for the call; the output buffer is
        // allocated by DPAPI, copied out, then released with LocalFree.
        let ok = unsafe {
            if encrypt {
                CryptProtectData(
                    &data_in,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    CRYPTPROTECT_UI_FORBIDDEN,
                    &mut data_out,
                )
            } else {
                CryptUnprotectData(
                    &data_in,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    CRYPTPROTECT_UI_FORBIDDEN,
                    &mut data_out,
                )
            }
        };
        if ok == 0 || data_out.pbData.is_null() {
            return None;
        }
        let out = unsafe {
            std::slice::from_raw_parts(data_out.pbData, data_out.cbData as usize).to_vec()
        };
        unsafe {
            LocalFree(data_out.pbData as _);
        }
        Some(out)
    }

    #[cfg(not(windows))]
    fn run(_input: &[u8], _encrypt: bool) -> Option<Vec<u8>> {
        None
    }

    /// `"dpapi:<base64>"` for `plain`, readable only by this Windows user.
    pub fn protect(plain: &str) -> KernelResult<String> {
        use base64::Engine as _;
        let sealed = run(plain.as_bytes(), true).ok_or_else(|| {
            KernelError::internal("Windows couldn't protect the secret (DPAPI); nothing was saved.")
        })?;
        Ok(format!(
            "{DPAPI_PREFIX}{}",
            base64::engine::general_purpose::STANDARD.encode(sealed)
        ))
    }

    /// The plain text of a `"dpapi:<base64>"` value, or `None` when this user can't read it.
    pub fn unprotect(value: &str) -> Option<String> {
        use base64::Engine as _;
        let b64 = value.trim().strip_prefix(DPAPI_PREFIX)?;
        let sealed = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
        if sealed.is_empty() {
            return None;
        }
        String::from_utf8(run(&sealed, false)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ps_settings_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A manager with a secret (`t.key`) and a switch (`t.flag`), as a plugin would declare them.
    fn manager(dir: &Path) -> SettingsManager {
        let mgr = SettingsManager::new(dir.to_path_buf());
        for (key, kind, secret) in [("t.key", "string", true), ("t.flag", "boolean", false)] {
            mgr.register_spec(SettingSpec {
                key: key.into(),
                owner: "plugin:t".into(),
                kind: kind.into(),
                title: key.into(),
                description: String::new(),
                default: if secret { json!("") } else { json!(false) },
                choices: vec![],
                min: None,
                max: None,
                secret,
                heuristic: false,
                applies: String::new(),
            })
            .unwrap();
        }
        mgr
    }

    fn patch(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn heuristic_settings_validate_saved_values_and_apply_valid_environment_overrides() {
        let dir = fresh_dir("heuristic");
        let mgr = manager(&dir);
        mgr.register_spec(SettingSpec {
            key: "t.test_tuning".into(),
            owner: "plugin:t".into(),
            kind: "number".into(),
            title: "Test tuning".into(),
            description: String::new(),
            default: json!(0.25),
            choices: vec![],
            min: Some(0.0),
            max: Some(1.0),
            secret: false,
            heuristic: true,
            applies: "When tuning is enabled".into(),
        }).unwrap();
        let row = || mgr.heuristics_list()["heuristics"][0].clone();
        assert_eq!(row()["from"], "default");
        mgr.heuristics_set("test_tuning", &json!(0.75)).unwrap();
        assert_eq!(row()["from"], "settings");
        assert_eq!(row()["value"], 0.75);
        assert!(mgr.heuristics_set("test_tuning", &json!(1.5)).is_err());
        let env = "POLYSPRITE_H_TEST_TUNING";
        std::env::set_var(env, "bad");
        let invalid = row();
        std::env::set_var(env, "0.5");
        let valid = row();
        let effective = mgr.plugin_settings("t")["test_tuning"].clone();
        std::env::remove_var(env);
        assert_eq!(invalid["from"], "settings");
        assert_eq!(valid["from"], "env");
        assert_eq!(effective, 0.5);
        mgr.heuristics_set("test_tuning", &Value::Null).unwrap();
        assert_eq!(row()["from"], "default");
        assert_eq!(row()["value"], 0.25);
        assert!(mgr.update_own("other", &patch(&[("t.flag", json!(true))])).is_err());
        assert_eq!(mgr.get("t.flag"), Some(json!(false)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn secrets_are_protected_at_rest_and_read_back() {
        let dir = fresh_dir("dpapi");
        let mgr = manager(&dir);
        mgr.update(patch(&[("t.key", json!("sk-supersecret1234"))])).unwrap();
        let path = dir.join(SECRETS_FILE);
        #[cfg(windows)]
        {
            let raw = fs::read_to_string(&path).unwrap();
            assert!(!raw.contains("sk-supersecret1234"), "{raw}");
            assert!(raw.contains("\"dpapi:"), "{raw}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        let again = manager(&dir);
        assert_eq!(again.get_secret("t.key").as_deref(), Some("sk-supersecret1234"));
        assert_eq!(again.get_all_public()["t.key"], "••••1234");
        assert_eq!(mask_secret("short"), "••••");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn other_secrets_entries_are_kept_untouched() {
        let dir = fresh_dir("foreign");
        let foreign = json!({
            "remote_worker_token": "dpapi:AAAAbm90LWZyb20tdGhpcy11c2Vy",
            "nested": { "keep": 1 },
            "count": 3,
            "plain_token": "abc123",
        });
        fs::write(dir.join(SECRETS_FILE), serde_json::to_vec(&foreign).unwrap()).unwrap();
        let mgr = manager(&dir);
        mgr.update(patch(&[("t.key", json!("sk-another-secret-9876"))])).unwrap();
        let after: Value = serde_json::from_slice(&fs::read(dir.join(SECRETS_FILE)).unwrap()).unwrap();
        assert_eq!(after["remote_worker_token"], foreign["remote_worker_token"]);
        assert_eq!(after["nested"], foreign["nested"]);
        assert_eq!(after["count"], 3);
        if cfg!(windows) {
            assert!(after["plain_token"].as_str().unwrap().starts_with("dpapi:"));
        }
        let again = manager(&dir);
        assert_eq!(again.get_secret("plain_token").as_deref(), Some("abc123"));
        assert_eq!(again.get_secret("remote_worker_token"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_file_is_never_overwritten() {
        let dir = fresh_dir("corrupt");
        fs::write(dir.join(SECRETS_FILE), b"{ not json").unwrap();
        fs::write(dir.join(SETTINGS_FILE), b"[1, 2").unwrap();
        let mgr = manager(&dir);
        let err = mgr.update(patch(&[("t.key", json!("sk-12345678"))])).unwrap_err();
        assert!(err.message.contains("secrets.json"), "{}", err.message);
        assert!(err.message.contains("nothing was saved"), "{}", err.message);
        assert_eq!(fs::read(dir.join(SECRETS_FILE)).unwrap(), b"{ not json");
        let err = mgr.update(patch(&[("t.flag", json!(true))])).unwrap_err();
        assert!(err.message.contains("settings.json"), "{}", err.message);
        assert_eq!(fs::read(dir.join(SETTINGS_FILE)).unwrap(), b"[1, 2");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_or_nested_keys_are_refused_and_never_echoed() {
        let dir = fresh_dir("unknown");
        // A value stored under an undeclared key (say by an older build) is never returned.
        fs::write(
            dir.join(SETTINGS_FILE),
            serde_json::to_vec(&json!({ "settings": { "t.key": "sk-leaked-0001" } })).unwrap(),
        )
        .unwrap();
        let mgr = manager(&dir);
        let public = Value::Object(mgr.get_all_public()).to_string();
        assert!(!public.contains("sk-leaked-0001"), "{public}");

        for bad in [
            patch(&[("settings", json!({ "t.key": "sk-smuggled-0002" }))]),
            patch(&[("t.flag", json!(true)), ("made_up", json!(1))]),
        ] {
            let err = mgr.update(bad).unwrap_err();
            assert_eq!(err.status, 400);
            assert!(err.message.contains("isn't a setting Polysprite knows"), "{}", err.message);
        }
        let on_disk = fs::read_to_string(dir.join(SETTINGS_FILE)).unwrap();
        assert!(!on_disk.contains("sk-smuggled-0002"));
        assert!(!on_disk.contains("t.flag"), "a refused update saved part of itself");
        assert!(!dir.join(SECRETS_FILE).exists());

        // The `_set` echo of the public view is ignored.
        mgr.update(patch(&[("t.key_set", json!(true)), ("t.flag", json!(true))])).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
