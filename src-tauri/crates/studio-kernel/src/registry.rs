//! Domain-agnostic Studio Kernel Registry + JSON Schema subset validator (`jschema`).
//!
//! Holds all runtime declarations: `ProjectKind`, `Screen`, `Slot`, `Artifact`, `Stage`, `Hook`,
//! `Step`, `Method`, `Exporter`, `ModelSpec`, `Action`, and `Route`.
//!
//! Key invariants:
//! - Every `Action` MUST declare `Effect::{Read, Project, Global}`.
//! - Every `Effect::Project` action MUST declare `UndoPolicy::{Snapshot, Keep, Clear}`.
//! - No reserved screen IDs or order bans: every screen registers through `Registry::screens`.
//! - Deferred validation: hook stage targets and cross-plugin references are validated in
//!   `Registry::validate()` after all plugins finish registering.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::errors::{KernelError, KernelResult};
pub use crate::models::{ModelFile, ModelItem as ModelSpec};

pub const STUDIO_MOUNT: &str = "/api/lite";
pub const ASSET_SCOPES: &[&str] = &["project", "library"];

// -------------------------------------------------------------------------------------------------
// JSON Schema subset validator (`jschema`)

pub mod jschema {
    use std::collections::{HashMap, HashSet};
    use std::sync::{Mutex, OnceLock};

    use regex::Regex;
    use serde_json::{Map, Number, Value};

    use crate::errors::KernelError;

    pub const MAX_DEPTH: usize = 16;
    pub const MAX_PATTERN: usize = 200;

    pub const TYPES: &[&str] = &[
        "object", "array", "string", "number", "integer", "boolean", "null",
    ];

    pub const KEYWORDS: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "default",
        "title",
        "description",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "anyOf",
        "oneOf",
        "format",
    ];

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct SchemaError {
        pub problems: Vec<String>,
        pub unknown_properties: Vec<String>,
    }

    impl SchemaError {
        pub fn one(msg: impl Into<String>) -> Self {
            Self {
                problems: vec![msg.into()],
                unknown_properties: Vec::new(),
            }
        }

        pub fn many(problems: Vec<String>) -> Self {
            Self {
                problems: if problems.is_empty() {
                    vec!["it doesn't fit".to_string()]
                } else {
                    problems
                },
                unknown_properties: Vec::new(),
            }
        }

        pub fn with_unknown(mut self, unknown: Vec<String>) -> Self {
            self.unknown_properties = unknown;
            self
        }

        pub fn to_kernel_error(&self) -> KernelError {
            let mut err = KernelError::bad_request(self.problems.join("; "))
                .with_extra("problems", serde_json::json!(self.problems));
            if !self.unknown_properties.is_empty() {
                err = err.with_extra("unknown", serde_json::json!(self.unknown_properties));
            }
            err
        }
    }

    impl std::fmt::Display for SchemaError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.problems.join("; "))
        }
    }

    impl std::error::Error for SchemaError {}

    fn pattern_cache() -> &'static Mutex<HashMap<String, Regex>> {
        static CACHE: OnceLock<Mutex<HashMap<String, Regex>>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn compile_fullmatch(pattern: &str) -> Result<Regex, regex::Error> {
        let mut guard = pattern_cache().lock().unwrap();
        if let Some(re) = guard.get(pattern) {
            return Ok(re.clone());
        }
        // Validate raw pattern syntax first, then anchor whole-string match.
        let _ = Regex::new(pattern)?;
        let anchored = format!(r"\A(?:{pattern})\z");
        let re = Regex::new(&anchored)?;
        if guard.len() > 512 {
            guard.clear();
        }
        guard.insert(pattern.to_string(), re.clone());
        Ok(re)
    }

    fn is_finite_number(v: &Value) -> bool {
        v.as_f64().map(|f| f.is_finite()).unwrap_or(false)
    }

    fn is_count(v: &Value) -> bool {
        v.as_u64().is_some()
    }

    /// Check that `schema` belongs to the supported JSON Schema subset.
    pub fn check_schema(schema: &Value, where_label: &str) -> Result<(), SchemaError> {
        check_inner(schema, where_label, 0)
    }

    /// Check that `schema` is an object JSON Schema.
    pub fn check_object_schema(schema: &Value, where_label: &str) -> Result<(), SchemaError> {
        check_schema(schema, where_label)?;
        let ty = schema
            .as_object()
            .and_then(|o| o.get("type"))
            .and_then(|v| v.as_str());
        if ty != Some("object") {
            return Err(SchemaError::one(format!(
                "{where_label} must be an object schema (type: \"object\")"
            )));
        }
        Ok(())
    }

    /// Normalize and close an action's arguments schema (`type: "object"`, `additionalProperties: false`).
    pub fn args_schema(schema: &Value, where_label: &str) -> Result<Value, SchemaError> {
        check_schema(schema, where_label)?;
        let obj = schema.as_object().unwrap();
        if let Some(ty) = obj.get("type") {
            if ty.as_str() != Some("object") {
                return Err(SchemaError::one(format!(
                    "{where_label} must be an object schema (type: \"object\")"
                )));
            }
        }
        let mut out = obj.clone();
        out.insert("type".into(), Value::String("object".into()));
        out.entry("properties".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        out.insert("additionalProperties".into(), Value::Bool(false));
        Ok(Value::Object(out))
    }

    fn check_inner(schema: &Value, where_label: &str, depth: usize) -> Result<(), SchemaError> {
        if depth > MAX_DEPTH {
            return Err(SchemaError::one(format!(
                "{where_label} is nested more than {MAX_DEPTH} deep"
            )));
        }
        let Some(obj) = schema.as_object() else {
            return Err(SchemaError::one(format!(
                "{where_label} must be an object (a JSON Schema)"
            )));
        };
        for key in obj.keys() {
            if matches!(key.as_str(), "$ref" | "$defs" | "definitions") {
                return Err(SchemaError::one(format!(
                    "{where_label} uses {key}: write the schema out in full"
                )));
            }
            if !KEYWORDS.contains(&key.as_str()) && !key.starts_with("x-") {
                return Err(SchemaError::one(format!(
                    "{where_label} has an unknown keyword '{key}'"
                )));
            }
        }
        if let Some(t) = obj.get("type") {
            let names: Vec<&str> = match t {
                Value::String(s) => vec![s.as_str()],
                Value::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        match item.as_str() {
                            Some(s) => out.push(s),
                            None => {
                                return Err(SchemaError::one(format!(
                                    "{where_label}: type is one of {} (or a list of them)",
                                    TYPES.join(", ")
                                )));
                            }
                        }
                    }
                    out
                }
                _ => {
                    return Err(SchemaError::one(format!(
                        "{where_label}: type is one of {} (or a list of them)",
                        TYPES.join(", ")
                    )));
                }
            };
            let uniq: HashSet<&str> = names.iter().copied().collect();
            if names.is_empty()
                || uniq.len() != names.len()
                || !names.iter().all(|n| TYPES.contains(n))
            {
                return Err(SchemaError::one(format!(
                    "{where_label}: type is one of {} (or a list of them)",
                    TYPES.join(", ")
                )));
            }
        }
        if let Some(properties) = obj.get("properties") {
            let Some(pmap) = properties.as_object() else {
                return Err(SchemaError::one(format!(
                    "{where_label}: properties must be an object"
                )));
            };
            for (name, sub) in pmap {
                check_inner(sub, &format!("{where_label} property '{name}'"), depth + 1)?;
            }
        }
        if let Some(req) = obj.get("required") {
            let valid = req.as_array().map(|arr| {
                let mut seen = HashSet::new();
                arr.iter()
                    .all(|v| v.as_str().map(|s| seen.insert(s)).unwrap_or(false))
            });
            if valid != Some(true) {
                return Err(SchemaError::one(format!(
                    "{where_label}: required is a list of different property names"
                )));
            }
        }
        if let Some(extra) = obj.get("additionalProperties") {
            if !extra.is_boolean() {
                check_inner(
                    extra,
                    &format!("{where_label} additionalProperties"),
                    depth + 1,
                )?;
            }
        }
        if let Some(items) = obj.get("items") {
            check_inner(items, &format!("{where_label} items"), depth + 1)?;
        }
        if let Some(en) = obj.get("enum") {
            if en.as_array().map(|a| a.is_empty()).unwrap_or(true) {
                return Err(SchemaError::one(format!(
                    "{where_label}: enum is a list of at least one value"
                )));
            }
        }
        for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
            if let Some(v) = obj.get(key) {
                if !is_finite_number(v) {
                    return Err(SchemaError::one(format!(
                        "{where_label}: {key} must be a number"
                    )));
                }
            }
        }
        for key in ["minLength", "maxLength", "minItems", "maxItems"] {
            if let Some(v) = obj.get(key) {
                if !is_count(v) {
                    return Err(SchemaError::one(format!(
                        "{where_label}: {key} must be a whole number, 0 or more"
                    )));
                }
            }
        }
        if let Some(u) = obj.get("uniqueItems") {
            if !u.is_boolean() {
                return Err(SchemaError::one(format!(
                    "{where_label}: uniqueItems is true or false"
                )));
            }
        }
        for key in ["title", "description", "format"] {
            if let Some(v) = obj.get(key) {
                if !v.is_string() {
                    return Err(SchemaError::one(format!(
                        "{where_label}: {key} must be text"
                    )));
                }
            }
        }
        if let Some(pat) = obj.get("pattern") {
            let Some(p) = pat.as_str() else {
                return Err(SchemaError::one(format!(
                    "{where_label}: pattern must be text of at most {MAX_PATTERN} symbols"
                )));
            };
            if p.chars().count() > MAX_PATTERN {
                return Err(SchemaError::one(format!(
                    "{where_label}: pattern must be text of at most {MAX_PATTERN} symbols"
                )));
            }
            if let Err(e) = compile_fullmatch(p) {
                return Err(SchemaError::one(format!(
                    "{where_label}: pattern isn't a regular expression ({e})"
                )));
            }
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(opts) = obj.get(key) {
                let Some(arr) = opts.as_array() else {
                    return Err(SchemaError::one(format!(
                        "{where_label}: {key} is a list of at least one schema"
                    )));
                };
                if arr.is_empty() {
                    return Err(SchemaError::one(format!(
                        "{where_label}: {key} is a list of at least one schema"
                    )));
                }
                for (idx, sub) in arr.iter().enumerate() {
                    check_inner(
                        sub,
                        &format!("{where_label} {key} option {}", idx + 1),
                        depth + 1,
                    )?;
                }
            }
        }
        if let Some(default_val) = obj.get("default") {
            let empty_coerce = HashSet::new();
            if let Err(err) =
                validate_inner(obj, default_val.clone(), "its default", false, &empty_coerce, &[])
            {
                let prefixed = err
                    .problems
                    .into_iter()
                    .map(|p| format!("{where_label}: {p}"))
                    .collect();
                return Err(SchemaError::many(prefixed));
            }
        }
        Ok(())
    }

    #[derive(Clone, Debug)]
    enum PathPart {
        Key(String),
        Index(usize),
    }

    fn render_path(path: &[PathPart], where_label: &str) -> String {
        if path.is_empty() {
            return where_label.to_string();
        }
        if let PathPart::Index(i) = path[0] {
            let head = format!("item {} of {where_label}", i + 1);
            return if path.len() == 1 {
                head
            } else {
                format!("{} in {head}", render_path(&path[1..], where_label))
            };
        }
        let mut out = String::new();
        for part in path {
            match part {
                PathPart::Index(i) => out.push_str(&format!("[{i}]")),
                PathPart::Key(k) => {
                    if !out.is_empty() {
                        out.push('.');
                    }
                    out.push_str(k);
                }
            }
        }
        out
    }

    fn type_phrase(name: &str) -> &'static str {
        match name {
            "object" => "an object",
            "array" => "a list",
            "string" => "text",
            "number" => "a number",
            "integer" => "a whole number",
            "boolean" => "true or false",
            "null" => "null",
            _ => "valid",
        }
    }

    fn fits_type(v: &Value, expected: &str) -> bool {
        match expected {
            "null" => v.is_null(),
            "boolean" => v.is_boolean(),
            "string" => v.is_string(),
            "array" => v.is_array(),
            "object" => v.is_object(),
            "number" => v.as_f64().map(|f| f.is_finite()).unwrap_or(false),
            "integer" => {
                if v.is_i64() || v.is_u64() {
                    true
                } else if let Some(f) = v.as_f64() {
                    f.is_finite() && f.fract() == 0.0
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Canonical JSON representation for JSON-level equality (`1 == 1.0`, `true != 1`).
    fn canon_json(v: &Value) -> String {
        fn norm(x: &Value) -> Value {
            match x {
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        Value::Number(Number::from(i))
                    } else if let Some(u) = n.as_u64() {
                        Value::Number(Number::from(u))
                    } else if let Some(f) = n.as_f64() {
                        if f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                            Value::Number(Number::from(f as i64))
                        } else {
                            x.clone()
                        }
                    } else {
                        x.clone()
                    }
                }
                Value::Array(arr) => Value::Array(arr.iter().map(norm).collect()),
                Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    let mut out = Map::new();
                    for k in keys {
                        out.insert(k.clone(), norm(&map[k]));
                    }
                    Value::Object(out)
                }
                _ => x.clone(),
            }
        }
        serde_json::to_string(&norm(v)).unwrap_or_default()
    }

    fn format_num(v: &Value) -> String {
        if let Some(i) = v.as_i64() {
            return i.to_string();
        }
        if let Some(u) = v.as_u64() {
            return u.to_string();
        }
        if let Some(f) = v.as_f64() {
            if f.fract() == 0.0 && f.abs() < (i64::MAX as f64) {
                return (f as i64).to_string();
            }
            return f.to_string();
        }
        v.to_string()
    }

    fn coerce_url_string(schema: &Map<String, Value>, raw: &str) -> Value {
        let names: Vec<&str> = match schema.get("type") {
            Some(Value::String(s)) => vec![s.as_str()],
            Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str()).collect(),
            _ => Vec::new(),
        };
        if names.is_empty() || names.contains(&"string") {
            return Value::String(raw.to_string());
        }
        let trimmed = raw.trim();
        let low = trimmed.to_ascii_lowercase();
        for name in names {
            match name {
                "integer" => {
                    if let Ok(i) = trimmed.parse::<i64>() {
                        return Value::Number(Number::from(i));
                    }
                }
                "number" => {
                    if let Ok(i) = trimmed.parse::<i64>() {
                        return Value::Number(Number::from(i));
                    }
                    if let Ok(f) = trimmed.parse::<f64>() {
                        if f.is_finite() {
                            if let Some(n) = Number::from_f64(f) {
                                return Value::Number(n);
                            }
                        }
                    }
                }
                "boolean" => {
                    if matches!(low.as_str(), "true" | "1") {
                        return Value::Bool(true);
                    }
                    if matches!(low.as_str(), "false" | "0") {
                        return Value::Bool(false);
                    }
                }
                "null" => {
                    if low.is_empty() || low == "null" {
                        return Value::Null;
                    }
                }
                _ => {}
            }
        }
        Value::String(raw.to_string())
    }

    /// Validate `value` against a checked JSON Schema, filling defaults when `fill_defaults` is true.
    pub fn validate(
        schema: &Value,
        value: &Value,
        fill_defaults: bool,
        coerce_strings: &HashSet<String>,
        where_label: &str,
    ) -> Result<Value, SchemaError> {
        let Some(obj) = schema.as_object() else {
            return Err(SchemaError::one(format!(
                "{where_label} schema must be an object"
            )));
        };
        validate_inner(obj, value.clone(), where_label, fill_defaults, coerce_strings, &[])
    }

    fn validate_inner(
        schema: &Map<String, Value>,
        mut value: Value,
        where_label: &str,
        fill: bool,
        coerce: &HashSet<String>,
        path: &[PathPart],
    ) -> Result<Value, SchemaError> {
        let here = render_path(path, where_label);

        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(options)) = schema.get(key) {
                let mut fits = Vec::new();
                let mut problems: Vec<Vec<String>> = Vec::new();
                for opt in options {
                    if let Some(opt_obj) = opt.as_object() {
                        match validate_inner(opt_obj, value.clone(), where_label, fill, coerce, path) {
                            Ok(v) => {
                                fits.push(v);
                                if key == "anyOf" {
                                    break;
                                }
                            }
                            Err(e) => problems.push(e.problems),
                        }
                    }
                }
                if fits.is_empty() {
                    if problems.len() == 1 {
                        return Err(SchemaError::many(problems.remove(0)));
                    }
                    let first = problems
                        .first()
                        .and_then(|p| p.first())
                        .cloned()
                        .unwrap_or_else(|| "invalid value".into());
                    return Err(SchemaError::one(format!(
                        "{here} doesn't fit any of its allowed forms ({first})"
                    )));
                }
                if key == "oneOf" && fits.len() > 1 {
                    return Err(SchemaError::one(format!(
                        "{here} fits more than one of its allowed forms"
                    )));
                }
                value = fits.remove(0);
            }
        }

        let is_binary_wire = schema.get("format").and_then(|v| v.as_str()) == Some("binary")
            && value.as_object().is_some_and(|m| {
                m.len() == 1
                    && (m.get("$b64").and_then(|v| v.as_str()).is_some()
                        || m.get("$buf").and_then(|v| v.as_u64()).is_some())
            });

        if is_binary_wire {
            return Ok(value);
        }

        if let Some(t) = schema.get("type") {
            let names: Vec<&str> = match t {
                Value::String(s) => vec![s.as_str()],
                Value::Array(arr) => arr.iter().filter_map(|v| v.as_str()).collect(),
                _ => Vec::new(),
            };
            if !names.iter().any(|n| fits_type(&value, n)) {
                let expected = names
                    .iter()
                    .map(|n| type_phrase(n))
                    .collect::<Vec<_>>()
                    .join(" or ");
                return Err(SchemaError::one(format!("{here} must be {expected}")));
            }
            if !names.contains(&"number") && names.contains(&"integer") {
                if let Some(f) = value.as_f64() {
                    if !value.is_i64() && !value.is_u64() && f.fract() == 0.0 {
                        value = Value::Number(Number::from(f as i64));
                    }
                }
            }
        }

        if let Some(c) = schema.get("const") {
            if canon_json(&value) != canon_json(c) {
                return Err(SchemaError::one(format!(
                    "{here} must be {}",
                    serde_json::to_string(c).unwrap_or_default()
                )));
            }
        }

        if let Some(Value::Array(variants)) = schema.get("enum") {
            let got = canon_json(&value);
            if !variants.iter().any(|e| canon_json(e) == got) {
                let list = variants
                    .iter()
                    .map(|e| serde_json::to_string(e).unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(SchemaError::one(format!("{here} must be one of {list}")));
            }
        }

        if fits_type(&value, "number") {
            let v = value.as_f64().unwrap();
            if let Some(min_v) = schema.get("minimum") {
                if v < min_v.as_f64().unwrap() {
                    return Err(SchemaError::one(format!(
                        "{here} must be at least {}",
                        format_num(min_v)
                    )));
                }
            }
            if let Some(max_v) = schema.get("maximum") {
                if v > max_v.as_f64().unwrap() {
                    return Err(SchemaError::one(format!(
                        "{here} must be at most {}",
                        format_num(max_v)
                    )));
                }
            }
            if let Some(ex_min) = schema.get("exclusiveMinimum") {
                if v <= ex_min.as_f64().unwrap() {
                    return Err(SchemaError::one(format!(
                        "{here} must be more than {}",
                        format_num(ex_min)
                    )));
                }
            }
            if let Some(ex_max) = schema.get("exclusiveMaximum") {
                if v >= ex_max.as_f64().unwrap() {
                    return Err(SchemaError::one(format!(
                        "{here} must be less than {}",
                        format_num(ex_max)
                    )));
                }
            }
        } else if let Some(s) = value.as_str() {
            let len = s.chars().count() as u64;
            if let Some(min_len) = schema.get("minLength").and_then(|v| v.as_u64()) {
                if len < min_len {
                    return Err(SchemaError::one(if min_len == 1 {
                        format!("{here} is empty")
                    } else {
                        format!("{here} must be at least {min_len} symbols")
                    }));
                }
            }
            if let Some(max_len) = schema.get("maxLength").and_then(|v| v.as_u64()) {
                if len > max_len {
                    return Err(SchemaError::one(format!(
                        "{here} must be at most {max_len} symbols"
                    )));
                }
            }
            if let Some(pat) = schema.get("pattern").and_then(|v| v.as_str()) {
                let re = compile_fullmatch(pat)
                    .map_err(|e| SchemaError::one(format!("{here}: invalid pattern ({e})")))?;
                if !re.is_match(s) {
                    return Err(SchemaError::one(format!(
                        "{here} doesn't have the expected form"
                    )));
                }
            }
        } else if let Value::Array(arr) = value {
            let lo = schema.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let hi = schema
                .get("maxItems")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            if arr.len() < lo || hi.map(|h| arr.len() > h).unwrap_or(false) {
                return Err(SchemaError::one(match hi {
                    None => format!("{here} needs at least {lo} item{}", if lo == 1 { "" } else { "s" }),
                    Some(h) if h == lo => {
                        format!("{here} needs {lo} item{}", if lo == 1 { "" } else { "s" })
                    }
                    Some(h) => format!("{here} needs {lo} to {h} items"),
                }));
            }
            let mut out = Vec::with_capacity(arr.len());
            let empty_coerce = HashSet::new();
            if let Some(Value::Object(item_schema)) = schema.get("items") {
                for (i, item) in arr.into_iter().enumerate() {
                    let mut child_path = path.to_vec();
                    child_path.push(PathPart::Index(i));
                    out.push(validate_inner(
                        item_schema,
                        item,
                        where_label,
                        fill,
                        &empty_coerce,
                        &child_path,
                    )?);
                }
            } else {
                out = arr;
            }
            if schema
                .get("uniqueItems")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                let mut seen = HashSet::new();
                for item in &out {
                    if !seen.insert(canon_json(item)) {
                        return Err(SchemaError::one(format!(
                            "{here} has the same item twice"
                        )));
                    }
                }
            }
            return Ok(Value::Array(out));
        } else if let Value::Object(mut map) = value {
            let empty_fields = Map::new();
            let schema_fields = schema
                .get("properties")
                .and_then(|v| v.as_object())
                .unwrap_or(&empty_fields);
            if fill {
                for (k, sub) in schema_fields {
                    if !map.contains_key(k) {
                        if let Some(def) = sub.as_object().and_then(|o| o.get("default")) {
                            map.insert(k.clone(), def.clone());
                        }
                    }
                }
            }
            if let Some(Value::Array(req)) = schema.get("required") {
                let missing: Vec<String> = req
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter(|k| !map.contains_key(*k))
                    .map(|k| format!("{here} is missing '{k}'"))
                    .collect();
                if !missing.is_empty() {
                    return Err(SchemaError::many(missing));
                }
            }
            let extra = schema.get("additionalProperties");
            let mut problems = Vec::new();
            let mut unknown = Vec::new();
            let keys: Vec<String> = map.keys().cloned().collect();
            let empty_coerce = HashSet::new();
            for key in keys {
                let sub_opt = if let Some(sub) = schema_fields.get(&key) {
                    sub.as_object()
                } else {
                    match extra {
                        Some(Value::Bool(false)) => {
                            problems.push(if here == "arguments" {
                                format!("Unknown field: {key}.")
                            } else {
                                format!("{here} has an unknown property '{key}'")
                            });
                            unknown.push(key);
                            continue;
                        }
                        None | Some(Value::Bool(true)) => continue,
                        Some(Value::Object(extra_schema)) => Some(extra_schema),
                        _ => continue,
                    }
                };
                if let Some(sub_obj) = sub_opt {
                    let mut val = map.remove(&key).unwrap();
                    if coerce.contains(&key) {
                        if let Some(s) = val.as_str() {
                            val = coerce_url_string(sub_obj, s);
                        }
                    }
                    let mut child_path = path.to_vec();
                    child_path.push(PathPart::Key(key.clone()));
                    match validate_inner(
                        sub_obj,
                        val,
                        where_label,
                        fill,
                        &empty_coerce,
                        &child_path,
                    ) {
                        Ok(validated) => {
                            map.insert(key, validated);
                        }
                        Err(e) => {
                            problems.extend(e.problems);
                            unknown.extend(e.unknown_properties);
                        }
                    }
                }
            }
            if !problems.is_empty() {
                return Err(SchemaError::many(problems).with_unknown(unknown));
            }
            return Ok(Value::Object(map));
        }

        Ok(value)
    }
}

// -------------------------------------------------------------------------------------------------
// Core Registry types (Section 3.2)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    Read,
    Project,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoPolicy {
    Snapshot,
    Keep,
    Clear,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AgentPolicy {
    Allowed(bool),
    DisabledReason(String),
}

impl Default for AgentPolicy {
    fn default() -> Self {
        Self::Allowed(true)
    }
}

impl AgentPolicy {
    /// `agent: false` only keeps the action out of tool search; agents and the plugins they write
    /// may still call it. A reason string is the one ban.
    pub fn is_listed(&self) -> bool {
        matches!(self, Self::Allowed(true))
    }

    /// Why agents may not call the action, when it is user-only.
    pub fn ban(&self) -> Option<&str> {
        match self {
            Self::Allowed(_) => None,
            Self::DisabledReason(s) => Some(s.as_str()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectKind {
    pub id: String,
    pub label: String,
    pub plural: String,
    pub new_label: String,
    pub owner: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    pub primary_screens: Vec<String>,
    pub default_screen: String,
    pub uses_variants: bool,
    pub variant_label: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub protected_variants: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_data_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hydrate_data_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_variant_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summarize_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_fn: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenLayout {
    Workbench,
    Gallery,
    Split,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenView {
    Image,
    Script,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gallery {
    pub name: String,
    pub label: String,
    pub tile: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenCard {
    pub id: String,
    pub screen: String,
    pub card: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_action: Option<String>,
    pub main_label: String,
    pub owner: String,
    #[serde(default)]
    pub needs: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Screen {
    pub id: String,
    pub label: String,
    pub layout: ScreenLayout,
    pub view: ScreenView,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    pub order: i32,
    #[serde(default)]
    pub primary: bool,
    pub owner: String,
    #[serde(default)]
    pub slots: Vec<String>,
    #[serde(default)]
    pub cards: Vec<ScreenCard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results: Option<Gallery>,
    #[serde(default)]
    pub doing: String,
    #[serde(default)]
    pub making: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<String>,
    pub region: String,
    pub owner: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub example: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Artifact {
    pub id: String,
    pub label: String,
    pub owner: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub scoped_to_variant: bool,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default)]
    pub data_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present_fn: Option<String>,
    /// Owner check for `ctx.artifacts.write`: returns a message to refuse the write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validate_fn: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    #[serde(default)]
    pub doc: String,
    #[serde(default)]
    pub continue_on_error: bool,
    pub owner: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hook {
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_fn: Option<String>,
    #[serde(default)]
    pub after: Vec<String>,
    #[serde(default)]
    pub before: Vec<String>,
    pub owner: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub id: String,
    pub card: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    #[serde(default)]
    pub produces: Vec<String>,
    #[serde(default)]
    pub needs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub optional: bool,
    pub owner: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_fn: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Method {
    pub step: String,
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_fn: Option<String>,
    #[serde(default)]
    pub default: bool,
    #[serde(default)]
    pub needs: Map<String, Value>,
    pub owner: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exporter {
    pub id: String,
    pub label: String,
    pub ext: String,
    #[serde(default)]
    pub accepts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_fn: Option<String>,
    pub owner: String,
}

/// Input declaration for registering an `Action` (enforces mandatory `effect` and `undo`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActionDecl {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub doc: String,
    #[serde(default)]
    pub http: Vec<String>,
    pub effect: Option<Effect>,
    pub undo: Option<UndoPolicy>,
    #[serde(default)]
    pub plugin_perm: Option<String>,
    #[serde(default)]
    pub agent: AgentPolicy,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub gpu: bool,
    #[serde(default)]
    pub long: bool,
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default)]
    pub writes: Vec<String>,
    #[serde(default)]
    pub apply_before: Vec<String>,
    #[serde(default)]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub api: Option<String>,
    pub owner: String,
    #[serde(default)]
    pub args_schema: Option<Value>,
    #[serde(default)]
    pub result_schema: Option<Value>,
    #[serde(default)]
    pub version_label: Option<String>,
    #[serde(default)]
    pub asset: Option<String>,
    #[serde(default)]
    pub handler_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks_first_fn: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub id: String,
    pub title: String,
    pub doc: String,
    pub http: Vec<(String, String)>,
    pub effect: Effect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<UndoPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_perm: Option<String>,
    pub agent: AgentPolicy,
    pub group: String,
    pub gpu: bool,
    pub long: bool,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub apply_before: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<String>,
    pub owner: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_fn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks_first_fn: Option<String>,
}

impl Action {
    /// Convert action id (`mesh.generate`) into agent tool name (`mesh_generate`, <= 64 chars).
    pub fn tool_name(&self) -> String {
        tool_name(&self.id)
    }

    /// True when this action modifies the open project (acquires project write lock & bumps version).
    pub fn mutates_project(&self) -> bool {
        self.effect == Effect::Project
    }

    /// Validate call arguments against `self.args_schema` (filling defaults; refusing unknown fields).
    pub fn validate_args(
        &self,
        value: &Value,
        coerce_strings: &HashSet<String>,
    ) -> KernelResult<Value> {
        let Some(schema) = &self.args_schema else {
            return Ok(value.clone());
        };
        jschema::validate(schema, value, true, coerce_strings, "arguments")
            .map_err(|e| e.to_kernel_error())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteDecl {
    pub spec: String,
    pub owner: String,
    pub effect: Option<Effect>,
    pub undo: Option<UndoPolicy>,
    #[serde(default)]
    pub asset: Option<String>,
    #[serde(default)]
    pub handler_fn: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Route {
    pub method: String,
    pub pattern: String,
    pub owner: String,
    pub effect: Effect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<UndoPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_fn: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpHandlerRef {
    Action(String),
    Route(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpTableRow {
    pub method: String,
    pub pattern: String,
    pub target: HttpHandlerRef,
}

// -------------------------------------------------------------------------------------------------
// Identifier & HTTP spec helpers

fn is_dotted_id(id: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$").unwrap());
    re.is_match(id)
}

fn is_kind_id(id: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[a-z][a-z0-9_-]{0,40}$").unwrap());
    re.is_match(id)
}

fn is_screen_id(id: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,40}$").unwrap());
    re.is_match(id)
}

fn is_slot_id(id: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[a-z0-9][a-z0-9_-]*(\.[a-z0-9_-]+)*$").unwrap());
    re.is_match(id)
}

/// Agent tool names no action may have: the job envelope `call_action` (which `/jobs` unwraps for the
/// studio page) and the MCP bridge's own job tools.
pub const RESERVED_TOOL_NAMES: &[&str] = &["call_action", "wait_job", "cancel_job", "list_jobs"];

pub fn tool_name(action_id: &str) -> String {
    action_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect()
}

fn parse_http_specs(specs: &[String], owner: &str) -> KernelResult<Vec<(String, String)>> {
    let mut out = Vec::new();
    for spec in specs {
        let trimmed = spec.trim();
        let Some((method_raw, path_raw)) = trimmed.split_once(' ') else {
            return Err(KernelError::bad_request(format!(
                "http must look like 'POST /mesh/generate', got '{spec}'"
            )));
        };
        let method = method_raw.trim().to_ascii_uppercase();
        let path = path_raw.trim();
        if !matches!(method.as_str(), "GET" | "POST" | "PUT" | "DELETE" | "PATCH")
            || !path.starts_with('/')
        {
            return Err(KernelError::bad_request(format!(
                "http must look like 'POST /mesh/generate', got '{spec}'"
            )));
        }
        if let Some(plugin_name) = owner.strip_prefix("plugin:") {
            if path.starts_with("/api/") {
                return Err(KernelError::bad_request(format!(
                    "A plugin's routes are paths under its own prefix, like 'POST /run', not '{path}'"
                )));
            }
            out.push((method, format!("/api/plugins/{plugin_name}{path}")));
        } else if path.starts_with("/api/") {
            out.push((method, path.to_string()));
        } else {
            out.push((method, format!("{STUDIO_MOUNT}{path}")));
        }
    }
    Ok(out)
}

fn check_asset_flag(asset: Option<&str>, _owner: &str, methods: &[&str]) -> KernelResult<()> {
    let Some(scope) = asset else {
        return Ok(());
    };
    if !ASSET_SCOPES.contains(&scope) {
        return Err(KernelError::bad_request(format!(
            "asset must be one of {}",
            ASSET_SCOPES.join(", ")
        )));
    }
    if methods.is_empty() || methods.iter().any(|m| *m != "GET") {
        return Err(KernelError::bad_request("An asset route must use GET."));
    }
    Ok(())
}

fn route_sort_key(pattern: &str) -> (Vec<u8>, isize) {
    let segs: Vec<&str> = pattern
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let weights: Vec<u8> = segs
        .iter()
        .map(|s| {
            if s.starts_with("{*") {
                2
            } else if s.starts_with('{') {
                1
            } else {
                0
            }
        })
        .collect();
    (weights, -(segs.len() as isize))
}

// -------------------------------------------------------------------------------------------------
// Registry

#[derive(Clone, Debug, Default)]
pub struct Registry {
    pub kinds: BTreeMap<String, ProjectKind>,
    pub kind_order: Vec<String>,
    pub screens: BTreeMap<String, Screen>,
    pub slots: BTreeMap<String, Slot>,
    pub artifacts: BTreeMap<String, Artifact>,
    pub artifact_order: Vec<String>,
    pub stages: BTreeMap<String, Stage>,
    pub hooks: BTreeMap<String, Vec<Hook>>,
    pub steps: BTreeMap<String, Step>,
    pub step_order: Vec<String>,
    pub methods: BTreeMap<String, Vec<Method>>,
    pub exporters: BTreeMap<String, Exporter>,
    pub exporter_order: Vec<String>,
    pub models: BTreeMap<(String, String), ModelSpec>,
    pub actions: BTreeMap<String, Action>,
    pub routes: Vec<Route>,
    pub disabled_owners: HashSet<String>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_kind(&mut self, kind: ProjectKind) -> KernelResult<()> {
        if !is_kind_id(&kind.id) {
            return Err(KernelError::bad_request(format!(
                "Project kind id '{}' must match ^[a-z][a-z0-9_-]{{0,40}}$.",
                kind.id
            )));
        }
        if kind.label.trim().is_empty()
            || kind.plural.trim().is_empty()
            || kind.new_label.trim().is_empty()
        {
            return Err(KernelError::bad_request(format!(
                "Project kind '{}' needs non-empty label, plural, and new_label.",
                kind.id
            )));
        }
        if !kind.primary_screens.is_empty()
            && !kind.primary_screens.contains(&kind.default_screen)
        {
            return Err(KernelError::bad_request(format!(
                "Project kind '{}': default_screen '{}' must be listed in primary_screens.",
                kind.id, kind.default_screen
            )));
        }
        if kind.uses_variants && kind.variant_label.trim().is_empty() {
            return Err(KernelError::bad_request(format!(
                "Project kind '{}' uses variants and must set variant_label.",
                kind.id
            )));
        }
        for (id, label) in &kind.protected_variants {
            if !kind.uses_variants || label.trim().is_empty()
                || !crate::project::clean_variant_id(id).is_ok_and(|clean| clean == *id)
            {
                return Err(KernelError::bad_request(format!(
                    "Project kind '{}': a protected variant needs a valid id and label.",
                    kind.id
                )));
            }
        }
        if let Some(existing) = self.kinds.get_mut(&kind.id) {
            if existing.owner == kind.owner {
                return Err(KernelError::bad_request(format!(
                    "Project kind '{}' is declared twice.",
                    kind.id
                )));
            }
            if existing.uses_variants != kind.uses_variants {
                return Err(KernelError::bad_request(format!(
                    "Project kind '{}' is declared twice with different uses_variants settings.",
                    kind.id
                )));
            }
            for sc in kind.primary_screens {
                if !existing.primary_screens.contains(&sc) {
                    existing.primary_screens.push(sc);
                }
            }
            if existing.default_screen.is_empty() && !kind.default_screen.is_empty() {
                existing.default_screen = kind.default_screen;
            }
            if existing.doc.is_empty() && !kind.doc.is_empty() {
                existing.doc = kind.doc;
            }
            for (vid, label) in kind.protected_variants {
                existing.protected_variants.entry(vid).or_insert(label);
            }
            return Ok(());
        }
        self.kind_order.push(kind.id.clone());
        self.kinds.insert(kind.id.clone(), kind);
        Ok(())
    }

    /// Compute the effective primary screens and default screen for a project kind:
    /// explicit `kind.primary_screens` (present in registry) unioned with enabled `Screen`s
    /// marked `primary: true` that apply to `kind.id` (sorted by `(order, id)`).
    pub fn effective_primary_screens(&self, kind: &ProjectKind) -> (Vec<String>, String) {
        let mut screens = Vec::new();
        for sc in &kind.primary_screens {
            if self.screens.contains_key(sc) && !screens.contains(sc) {
                screens.push(sc.clone());
            }
        }
        let mut declared: Vec<&Screen> = self
            .screens
            .values()
            .filter(|s| s.primary && s.kinds.as_ref().is_none_or(|ks| ks.contains(&kind.id)))
            .collect();
        declared.sort_by_key(|s| (s.order, s.id.as_str()));
        for s in declared {
            if !screens.contains(&s.id) {
                screens.push(s.id.clone());
            }
        }
        let default_screen = if !kind.default_screen.is_empty()
            && self.screens.contains_key(&kind.default_screen)
        {
            kind.default_screen.clone()
        } else {
            screens.first().cloned().unwrap_or_default()
        };
        (screens, default_screen)
    }

    pub fn register_screen(&mut self, mut screen: Screen) -> KernelResult<()> {
        if !is_screen_id(&screen.id) {
            return Err(KernelError::bad_request(format!(
                "Screen id '{}' must be one lowercase word (letters, digits, '-' or '_').",
                screen.id
            )));
        }
        if screen.label.trim().is_empty() {
            return Err(KernelError::bad_request(format!(
                "Screen '{}' needs a label.",
                screen.id
            )));
        }
        if self.screens.contains_key(&screen.id) {
            return Err(KernelError::bad_request(format!(
                "Screen '{}' is declared twice.",
                screen.id
            )));
        }
        for card in &screen.cards {
            if let Some(fields) = &card.fields {
                jschema::check_object_schema(fields, &format!("Card '{}': fields", card.id))
                    .map_err(|e| e.to_kernel_error())?;
            }
        }
        screen.label = screen.label.trim().to_string();
        self.screens.insert(screen.id.clone(), screen);
        Ok(())
    }

    pub fn register_screen_card(&mut self, card: ScreenCard) -> KernelResult<()> {
        if !is_dotted_id(&card.id) {
            return Err(KernelError::bad_request(format!(
                "Screen card id '{}' must be lowercase words joined by dots.",
                card.id
            )));
        }
        let Some(sc) = self.screens.get_mut(&card.screen) else {
            return Err(KernelError::bad_request(format!(
                "Card '{}' is on a screen nobody declared: '{}'.",
                card.id, card.screen
            )));
        };
        if sc.owner != card.owner {
            return Err(KernelError::forbidden(format!(
                "Card '{}': screen '{}' belongs to '{}'.",
                card.id, card.screen, sc.owner
            )));
        }
        if sc.cards.iter().any(|c| c.id == card.id) || self.steps.contains_key(&card.id) {
            return Err(KernelError::bad_request(format!(
                "Card '{}' is declared twice.",
                card.id
            )));
        }
        if let Some(fields) = &card.fields {
            jschema::check_object_schema(fields, &format!("Card '{}': fields", card.id))
                .map_err(|e| e.to_kernel_error())?;
        }
        sc.cards.push(card);
        Ok(())
    }

    pub fn register_slot(&mut self, slot: Slot) -> KernelResult<()> {
        if !is_slot_id(&slot.id) {
            return Err(KernelError::bad_request(format!(
                "Slot id '{}' is invalid.",
                slot.id
            )));
        }
        if slot.region.trim().is_empty() {
            return Err(KernelError::bad_request(format!(
                "Slot '{}' needs a region.",
                slot.id
            )));
        }
        if self.slots.contains_key(&slot.id) {
            return Err(KernelError::bad_request(format!(
                "Slot '{}' is declared twice.",
                slot.id
            )));
        }
        self.slots.insert(slot.id.clone(), slot);
        Ok(())
    }

    pub fn register_artifact(&mut self, artifact: Artifact) -> KernelResult<()> {
        if !is_dotted_id(&artifact.id) {
            return Err(KernelError::bad_request(format!(
                "Artifact id '{}' must be lowercase words joined by dots.",
                artifact.id
            )));
        }
        if artifact.label.trim().is_empty() {
            return Err(KernelError::bad_request(format!(
                "Artifact '{}' needs a label.",
                artifact.id
            )));
        }
        if !artifact.scoped_to_variant && artifact.data_keys.iter().any(|key| {
            key == "results" || key.starts_with("results.")
        }) {
            return Err(KernelError::bad_request(format!(
                "Artifact '{}' cannot declare private results keys.",
                artifact.id
            )));
        }
        if self.artifacts.contains_key(&artifact.id) {
            return Err(KernelError::bad_request(format!(
                "Artifact '{}' is declared twice.",
                artifact.id
            )));
        }
        self.artifact_order.push(artifact.id.clone());
        self.artifacts.insert(artifact.id.clone(), artifact);
        Ok(())
    }

    pub fn register_stage(&mut self, stage: Stage) -> KernelResult<()> {
        if !is_dotted_id(&stage.id) {
            return Err(KernelError::bad_request(format!(
                "Stage id '{}' must be lowercase words joined by dots.",
                stage.id
            )));
        }
        if let Some(schema) = &stage.schema {
            jschema::check_schema(schema, &format!("Stage '{}' schema", stage.id))
                .map_err(|e| e.to_kernel_error())?;
        }
        if self.stages.contains_key(&stage.id) {
            return Err(KernelError::bad_request(format!(
                "Stage '{}' is declared twice.",
                stage.id
            )));
        }
        self.stages.insert(stage.id.clone(), stage);
        Ok(())
    }

    /// Register a hook on `hook.stage`.
    /// Target stage existence is intentionally deferred to `Registry::validate()` so plugin load order never matters.
    pub fn register_hook(&mut self, hook: Hook) -> KernelResult<()> {
        if !is_dotted_id(&hook.stage) {
            return Err(KernelError::bad_request(format!(
                "Hook stage id '{}' must be lowercase words joined by dots.",
                hook.stage
            )));
        }
        self.hooks.entry(hook.stage.clone()).or_default().push(hook);
        Ok(())
    }

    pub fn register_step(&mut self, step: Step) -> KernelResult<()> {
        if !is_dotted_id(&step.id) {
            return Err(KernelError::bad_request(format!(
                "Step id '{}' must be lowercase words joined by dots.",
                step.id
            )));
        }
        if self.steps.contains_key(&step.id) {
            return Err(KernelError::bad_request(format!(
                "Step '{}' is declared twice.",
                step.id
            )));
        }
        self.step_order.push(step.id.clone());
        self.steps.insert(step.id.clone(), step);
        Ok(())
    }

    pub fn register_method(&mut self, method: Method) -> KernelResult<()> {
        if !is_dotted_id(&method.id) {
            return Err(KernelError::bad_request(format!(
                "Method id '{}' must be lowercase words joined by dots.",
                method.id
            )));
        }
        if !is_dotted_id(&method.step) {
            return Err(KernelError::bad_request(format!(
                "Method '{}' names an invalid step id '{}'.",
                method.id, method.step
            )));
        }
        self.methods
            .entry(method.step.clone())
            .or_default()
            .push(method);
        Ok(())
    }

    pub fn register_exporter(&mut self, mut exporter: Exporter) -> KernelResult<()> {
        if !is_dotted_id(&exporter.id) {
            return Err(KernelError::bad_request(format!(
                "Exporter id '{}' must be lowercase words joined by dots.",
                exporter.id
            )));
        }
        if let Some(opts) = &exporter.options_schema {
            jschema::check_object_schema(opts, &format!("Exporter '{}': options", exporter.id))
                .map_err(|e| e.to_kernel_error())?;
        }
        exporter.ext = exporter.ext.trim_start_matches('.').to_string();
        if self.exporters.contains_key(&exporter.id) {
            return Err(KernelError::bad_request(format!(
                "Exporter '{}' is declared twice.",
                exporter.id
            )));
        }
        self.exporter_order.push(exporter.id.clone());
        self.exporters.insert(exporter.id.clone(), exporter);
        Ok(())
    }

    pub fn register_model(&mut self, spec: ModelSpec) -> KernelResult<()> {
        let key = (spec.owner.clone(), spec.id.clone());
        if self.models.contains_key(&key) {
            return Err(KernelError::bad_request(format!(
                "Model '{}' for '{}' is declared twice.",
                spec.id, spec.owner
            )));
        }
        self.models.insert(key, spec);
        Ok(())
    }

    /// Register an `Action` with mandatory `effect` and (when `Effect::Project`) mandatory `undo`.
    pub fn register_action(&mut self, decl: ActionDecl) -> KernelResult<()> {
        if !is_dotted_id(&decl.id) {
            return Err(KernelError::bad_request(format!(
                "Action id '{}' must be lowercase words joined by dots.",
                decl.id
            )));
        }
        if self.actions.contains_key(&decl.id) {
            return Err(KernelError::bad_request(format!(
                "Action '{}' is declared twice.",
                decl.id
            )));
        }
        let tool = tool_name(&decl.id);
        if decl.owner != "kernel" && RESERVED_TOOL_NAMES.contains(&tool.as_str()) {
            return Err(KernelError::bad_request(format!(
                "Action '{}' would be the agent tool '{tool}', which Polysprite keeps for itself; rename it.",
                decl.id
            )));
        }
        if let Some(other) = self.actions.keys().find(|id| tool_name(id) == tool) {
            return Err(KernelError::bad_request(format!(
                "Action '{}' has the same agent tool name ('{tool}') as '{other}'; rename one.",
                decl.id
            )));
        }
        let effect = decl.effect.ok_or_else(|| {
            KernelError::bad_request(format!(
                "Action '{}' must declare an explicit effect ('read', 'project', or 'global').",
                decl.id
            ))
            .with_field("effect")
        })?;
        match effect {
            Effect::Project => {
                if decl.undo.is_none() {
                    return Err(KernelError::bad_request(format!(
                        "Action '{}' has effect 'project' and must declare an undo policy ('snapshot', 'keep', or 'clear').",
                        decl.id
                    ))
                    .with_field("undo"));
                }
            }
            Effect::Read | Effect::Global => {
                if !decl.writes.is_empty() {
                    return Err(KernelError::bad_request(format!(
                        "Action '{}' declares artifact writes and must have effect 'project'.",
                        decl.id
                    ))
                    .with_field("effect"));
                }
            }
        }
        if decl.version_label.is_some() && !(effect == Effect::Project && !decl.writes.is_empty()) {
            return Err(KernelError::bad_request(format!(
                "Action '{}': version_label is only for project actions that write artifacts.",
                decl.id
            )));
        }
        let http = parse_http_specs(&decl.http, &decl.owner)?;
        let methods: Vec<&str> = http.iter().map(|(m, _)| m.as_str()).collect();
        check_asset_flag(decl.asset.as_deref(), &decl.owner, &methods)?;

        let args_schema = match decl.args_schema {
            Some(s) => Some(
                jschema::args_schema(&s, &format!("Action '{}' arguments", decl.id))
                    .map_err(|e| e.to_kernel_error())?,
            ),
            None => None,
        };
        if let Some(res) = &decl.result_schema {
            jschema::check_schema(res, &format!("Action '{}' result", decl.id))
                .map_err(|e| e.to_kernel_error())?;
        }
        let title = if !decl.title.trim().is_empty() {
            decl.title.trim().to_string()
        } else if !decl.doc.trim().is_empty() {
            decl.doc
                .trim()
                .lines()
                .next()
                .unwrap_or(&decl.id)
                .trim_end_matches('.')
                .to_string()
        } else {
            decl.id.clone()
        };
        let group = decl
            .group
            .filter(|g| !g.trim().is_empty())
            .unwrap_or_else(|| decl.id.split('.').next().unwrap_or(&decl.id).to_string());

        let action = Action {
            id: decl.id.clone(),
            title,
            doc: decl.doc,
            http,
            effect,
            undo: if effect == Effect::Project {
                decl.undo
            } else {
                None
            },
            plugin_perm: decl.plugin_perm,
            agent: decl.agent,
            group,
            gpu: decl.gpu,
            long: decl.long,
            reads: decl.reads,
            writes: decl.writes,
            apply_before: decl.apply_before,
            kinds: decl.kinds,
            api: decl.api,
            owner: decl.owner,
            args_schema,
            result_schema: decl.result_schema,
            version_label: decl.version_label,
            asset: decl.asset,
            handler_fn: decl.handler_fn,
            asks_first_fn: decl.asks_first_fn,
        };
        self.actions.insert(action.id.clone(), action);
        Ok(())
    }

    pub fn register_route(&mut self, decl: RouteDecl) -> KernelResult<()> {
        let effect = decl.effect.ok_or_else(|| {
            KernelError::bad_request(format!(
                "Route '{}' must declare an explicit effect.",
                decl.spec
            ))
            .with_field("effect")
        })?;
        if effect == Effect::Project && decl.undo.is_none() {
            return Err(KernelError::bad_request(format!(
                "Route '{}' has effect 'project' and must declare an undo policy.",
                decl.spec
            ))
            .with_field("undo"));
        }
        let specs = parse_http_specs(&[decl.spec], &decl.owner)?;
        let methods: Vec<&str> = specs.iter().map(|(m, _)| m.as_str()).collect();
        check_asset_flag(decl.asset.as_deref(), &decl.owner, &methods)?;
        for (method, pattern) in specs {
            self.routes.push(Route {
                method,
                pattern,
                owner: decl.owner.clone(),
                effect,
                undo: if effect == Effect::Project {
                    decl.undo
                } else {
                    None
                },
                asset: decl.asset.clone(),
                handler_fn: decl.handler_fn.clone(),
            });
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------
    // Queries & graph algorithms

    /// All artifacts that depend directly or transitively on any id in `ids` (excluding `ids` themselves).
    pub fn downstream(&self, ids: &[&str]) -> BTreeSet<String> {
        let seeds: HashSet<&str> = ids.iter().copied().collect();
        let mut out: BTreeSet<String> = BTreeSet::new();
        let mut frontier: HashSet<String> = ids.iter().map(|s| (*s).to_string()).collect();
        while !frontier.is_empty() {
            let mut next = HashSet::new();
            for art in self.artifacts.values() {
                if !out.contains(&art.id)
                    && art.depends_on.iter().any(|d| frontier.contains(d))
                {
                    out.insert(art.id.clone());
                    next.insert(art.id.clone());
                }
            }
            frontier = next;
        }
        for seed in seeds {
            out.remove(seed);
        }
        out
    }

    /// What an action changes: everything it writes plus every downstream artifact.
    pub fn affected(&self, action: &Action) -> BTreeSet<String> {
        let refs: Vec<&str> = action.writes.iter().map(|s| s.as_str()).collect();
        let mut out = self.downstream(&refs);
        for w in &action.writes {
            out.insert(w.clone());
        }
        out
    }

    /// Steps ordered by `after` / `before` constraints (registration order breaks ties).
    pub fn steps_in_order(&self, kind: Option<&str>) -> KernelResult<Vec<&Step>> {
        let steps: Vec<&Step> = self
            .step_order
            .iter()
            .filter_map(|id| self.steps.get(id))
            .filter(|s| match (kind, &s.kinds) {
                (None, _) | (_, None) => true,
                (Some(k), Some(ks)) => ks.iter().any(|x| x == k),
            })
            .collect();
        let id_set: HashSet<&str> = steps.iter().map(|s| s.id.as_str()).collect();
        let mut edges: HashMap<&str, HashSet<&str>> =
            steps.iter().map(|s| (s.id.as_str(), HashSet::new())).collect();
        for s in &steps {
            if let Some(after) = s.after.as_deref() {
                if id_set.contains(after) {
                    edges.get_mut(s.id.as_str()).unwrap().insert(after);
                }
            }
            if let Some(before) = s.before.as_deref() {
                if id_set.contains(before) {
                    edges.get_mut(before).unwrap().insert(s.id.as_str());
                }
            }
        }
        let mut out = Vec::with_capacity(steps.len());
        let mut placed: HashSet<&str> = HashSet::new();
        while out.len() < steps.len() {
            let next = steps
                .iter()
                .find(|s| {
                    !placed.contains(s.id.as_str())
                        && edges[s.id.as_str()].iter().all(|dep| placed.contains(dep))
                })
                .copied();
            let Some(chosen) = next else {
                let cycle: Vec<&str> = steps
                    .iter()
                    .filter(|s| !placed.contains(s.id.as_str()))
                    .map(|s| s.id.as_str())
                    .collect();
                return Err(KernelError::bad_request(format!(
                    "Steps order each other in a circle: {}",
                    cycle.join(", ")
                )));
            };
            placed.insert(chosen.id.as_str());
            out.push(chosen);
        }
        Ok(out)
    }

    /// Available methods for `step`, filtered by `disabled_owners` and hardware capabilities.
    pub fn methods_for(&self, step: &str, capabilities: &Map<String, Value>) -> Vec<&Method> {
        let Some(list) = self.methods.get(step) else {
            return Vec::new();
        };
        let cap_gpu = capabilities.get("gpu").and_then(|v| v.as_str());
        let cap_vram = capabilities.get("vram_gb").and_then(|v| v.as_f64());
        list.iter()
            .filter(|m| {
                if self.disabled_owners.contains(&m.owner) {
                    return false;
                }
                if let Some(req_gpu) = m.needs.get("gpu").and_then(|v| v.as_str()) {
                    if req_gpu != "any" && cap_gpu.is_some() && cap_gpu != Some(req_gpu) {
                        return false;
                    }
                }
                if let Some(req_vram) = m.needs.get("vram_gb").and_then(|v| v.as_f64()) {
                    if let Some(avail) = cap_vram {
                        if avail < req_vram {
                            return false;
                        }
                    }
                }
                true
            })
            .collect()
    }

    /// Hooks registered on `stage` ordered by owner `after` / `before` constraints (skipping disabled owners).
    pub fn hooks_for(&self, stage: &str) -> Vec<&Hook> {
        let Some(all) = self.hooks.get(stage) else {
            return Vec::new();
        };
        let hooks: Vec<&Hook> = all
            .iter()
            .filter(|h| !self.disabled_owners.contains(&h.owner))
            .collect();
        let owners: HashSet<&str> = hooks.iter().map(|h| h.owner.as_str()).collect();
        let mut out: Vec<&Hook> = Vec::with_capacity(hooks.len());
        let mut placed_idx: HashSet<usize> = HashSet::new();
        let mut placed_owners: HashSet<&str> = HashSet::new();
        while out.len() < hooks.len() {
            let mut chosen: Option<usize> = None;
            for (idx, h) in hooks.iter().enumerate() {
                if placed_idx.contains(&idx) {
                    continue;
                }
                let after_ok = h
                    .after
                    .iter()
                    .all(|a| !owners.contains(a.as_str()) || placed_owners.contains(a.as_str()));
                let before_ok = hooks.iter().enumerate().all(|(oidx, other)| {
                    oidx == idx
                        || !other.before.iter().any(|b| b == &h.owner)
                        || placed_idx.contains(&oidx)
                });
                if after_ok && before_ok {
                    chosen = Some(idx);
                    break;
                }
            }
            let idx = chosen.unwrap_or_else(|| {
                (0..hooks.len())
                    .find(|i| !placed_idx.contains(i))
                    .unwrap()
            });
            placed_idx.insert(idx);
            placed_owners.insert(hooks[idx].owner.as_str());
            out.push(hooks[idx]);
        }
        out
    }

    /// Build sorted HTTP route dispatch table (literal segments before `{param}` before `{*rest}`).
    pub fn http_table(&self) -> KernelResult<Vec<HttpTableRow>> {
        let mut rows = Vec::new();
        for a in self.actions.values() {
            for (method, pattern) in &a.http {
                rows.push(HttpTableRow {
                    method: method.clone(),
                    pattern: pattern.clone(),
                    target: HttpHandlerRef::Action(a.id.clone()),
                });
            }
        }
        for (idx, r) in self.routes.iter().enumerate() {
            rows.push(HttpTableRow {
                method: r.method.clone(),
                pattern: r.pattern.clone(),
                target: HttpHandlerRef::Route(idx),
            });
        }
        let mut seen: HashMap<(String, String), String> = HashMap::new();
        for row in &rows {
            let who = match &row.target {
                HttpHandlerRef::Action(id) => format!("action '{id}'"),
                HttpHandlerRef::Route(idx) => format!("route from {}", self.routes[*idx].owner),
            };
            let key = (row.method.clone(), row.pattern.clone());
            if let Some(prev) = seen.insert(key, who.clone()) {
                return Err(KernelError::bad_request(format!(
                    "Two handlers for {} {}: {prev} and {who}",
                    row.method, row.pattern
                )));
            }
        }
        rows.sort_by(|a, b| route_sort_key(&a.pattern).cmp(&route_sort_key(&b.pattern)));
        Ok(rows)
    }

    /// Deferred cross-reference validation run after all core items and plugins finish registering.
    pub fn validate(&self) -> KernelResult<()> {
        for kind in self.kinds.values() {
            for sc in &kind.primary_screens {
                if !self.screens.contains_key(sc) {
                    return Err(KernelError::bad_request(format!(
                        "Project kind '{}' names an undeclared primary screen '{sc}'.",
                        kind.id
                    )));
                }
            }
        }
        for slot in self.slots.values() {
            if let Some(sc) = &slot.screen {
                if !self.screens.contains_key(sc) {
                    return Err(KernelError::bad_request(format!(
                        "Slot '{}' names an undeclared screen '{sc}'.",
                        slot.id
                    )));
                }
            }
        }
        for art in self.artifacts.values() {
            for dep in &art.depends_on {
                if !self.artifacts.contains_key(dep) {
                    return Err(KernelError::bad_request(format!(
                        "Artifact '{}' depends on an undeclared artifact '{dep}'.",
                        art.id
                    )));
                }
            }
        }
        self.check_artifact_cycles()?;

        for step in self.steps.values() {
            for a in step.produces.iter().chain(step.needs.iter()) {
                if !self.artifacts.contains_key(a) {
                    return Err(KernelError::bad_request(format!(
                        "Step '{}' names an undeclared artifact '{a}'.",
                        step.id
                    )));
                }
            }
            if let Some(act) = &step.main_action {
                if !self.actions.contains_key(act) {
                    return Err(KernelError::bad_request(format!(
                        "Step '{}' has a main action nobody declared: '{act}'.",
                        step.id
                    )));
                }
            }
        }
        for act in self.actions.values() {
            for a in act.writes.iter().chain(act.reads.iter()) {
                if !self.artifacts.contains_key(a) {
                    return Err(KernelError::bad_request(format!(
                        "Action '{}' names an undeclared artifact '{a}'.",
                        act.id
                    )));
                }
            }
        }
        for (step, ms) in &self.methods {
            if !self.steps.contains_key(step) {
                let mid = ms.first().map(|m| m.id.as_str()).unwrap_or("?");
                return Err(KernelError::bad_request(format!(
                    "Method '{mid}' is for a step nobody declared: '{step}'."
                )));
            }
        }
        // Deferred hook stage validation: valid no matter what order plugins registered.
        for stage_id in self.hooks.keys() {
            if !self.stages.contains_key(stage_id) {
                return Err(KernelError::bad_request(format!(
                    "A hook is on a stage nobody declared: '{stage_id}'."
                )));
            }
        }
        for sc in self.screens.values() {
            for card in &sc.cards {
                if let Some(act) = &card.main_action {
                    if !self.actions.contains_key(act) {
                        return Err(KernelError::bad_request(format!(
                            "Card '{}' on screen '{}' has a main action nobody declared: '{act}'.",
                            card.id, sc.id
                        )));
                    }
                }
                for a in &card.needs {
                    if !self.artifacts.contains_key(a) {
                        return Err(KernelError::bad_request(format!(
                            "Card '{}' on screen '{}' needs an undeclared artifact '{a}'.",
                            card.id, sc.id
                        )));
                    }
                }
            }
        }
        self.steps_in_order(None)?;
        self.http_table()?;
        Ok(())
    }

    fn check_artifact_cycles(&self) -> KernelResult<()> {
        // 0 = unvisited, 1 = visiting, 2 = done
        let mut state: HashMap<&str, u8> = HashMap::new();
        fn dfs<'a>(
            reg: &'a Registry,
            id: &'a str,
            state: &mut HashMap<&'a str, u8>,
        ) -> KernelResult<()> {
            state.insert(id, 1);
            if let Some(art) = reg.artifacts.get(id) {
                for dep in &art.depends_on {
                    match state.get(dep.as_str()).copied().unwrap_or(0) {
                        1 => {
                            return Err(KernelError::bad_request(format!(
                                "Artifact dependency cycle detected involving '{id}' -> '{dep}'."
                            )));
                        }
                        0 => dfs(reg, dep.as_str(), state)?,
                        _ => {}
                    }
                }
            }
            state.insert(id, 2);
            Ok(())
        }
        for id in self.artifacts.keys() {
            if state.get(id.as_str()).copied().unwrap_or(0) == 0 {
                dfs(self, id.as_str(), &mut state)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;
    use serde_json::json;

    #[test]
    fn actions_whose_tool_names_collide_are_refused() {
        let mut reg = Registry::new();
        let decl = |id: &str| ActionDecl {
            id: id.into(),
            owner: "plugin:alpha".into(),
            effect: Some(Effect::Read),
            ..Default::default()
        };
        reg.register_action(decl("a.b_c")).unwrap();
        let err = reg.register_action(decl("a_b.c")).unwrap_err();
        assert_eq!(err.code, ErrorCode::BadRequest);
        assert!(err.message.contains("same agent tool name"), "{}", err.message);
        assert!(err.message.contains("'a.b_c'"), "{}", err.message);
        // Long ids that only differ past the 64-symbol cut collide too.
        let long = "x".repeat(64);
        reg.register_action(decl(&format!("{long}.one"))).unwrap();
        assert!(reg.register_action(decl(&format!("{long}.two"))).is_err());
        reg.register_action(decl("a.b")).unwrap();
    }

    #[test]
    fn actions_never_take_the_kernels_own_tool_names() {
        let mut reg = Registry::new();
        for id in ["call_action", "call.action", "wait_job", "cancel.job", "list_jobs"] {
            let err = reg
                .register_action(ActionDecl {
                    id: id.into(),
                    owner: "plugin:alpha".into(),
                    effect: Some(Effect::Read),
                    ..Default::default()
                })
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::BadRequest, "{id}");
            assert!(err.message.contains("keeps for itself"), "{id}: {}", err.message);
        }
        assert!(reg.actions.is_empty());
    }

    #[test]
    fn action_requires_mandatory_effect_and_project_requires_undo_policy() {
        let mut reg = Registry::new();

        // Missing effect rejected.
        let err = reg
            .register_action(ActionDecl {
                id: "item.read".into(),
                owner: "core".into(),
                effect: None,
                undo: None,
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BadRequest);
        assert_eq!(err.extra["field"], "effect");

        // Effect::Project without UndoPolicy rejected.
        let err = reg
            .register_action(ActionDecl {
                id: "item.write".into(),
                owner: "core".into(),
                effect: Some(Effect::Project),
                undo: None,
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BadRequest);
        assert_eq!(err.extra["field"], "undo");

        // Effect::Read with artifact writes rejected.
        let err = reg
            .register_action(ActionDecl {
                id: "item.bad_read".into(),
                owner: "core".into(),
                effect: Some(Effect::Read),
                writes: vec!["mesh".into()],
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::BadRequest);

        // Effect::Read and Effect::Global succeed without undo policy.
        reg.register_action(ActionDecl {
            id: "item.get".into(),
            owner: "core".into(),
            http: vec!["GET /item".into()],
            effect: Some(Effect::Read),
            ..Default::default()
        })
        .unwrap();
        reg.register_action(ActionDecl {
            id: "settings.set".into(),
            owner: "core".into(),
            http: vec!["POST /settings".into()],
            effect: Some(Effect::Global),
            plugin_perm: Some("settings".into()),
            ..Default::default()
        })
        .unwrap();
        reg.register_action(ActionDecl {
            id: "item.update".into(),
            owner: "plugin:builder".into(),
            http: vec!["POST /update".into()],
            effect: Some(Effect::Project),
            undo: Some(UndoPolicy::Snapshot),
            plugin_perm: Some("projects".into()),
            args_schema: Some(json!({
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 1, "default": 4}
                }
            })),
            ..Default::default()
        })
        .unwrap();

        let act = &reg.actions["item.update"];
        assert_eq!(act.http, vec![("POST".into(), "/api/plugins/builder/update".into())]);
        assert_eq!(act.tool_name(), "item_update");
        let validated = act.validate_args(&json!({}), &HashSet::new()).unwrap();
        assert_eq!(validated, json!({"count": 4}));
        let unknown_err = act
            .validate_args(&json!({"typo": 1}), &HashSet::new())
            .unwrap_err();
        assert_eq!(unknown_err.extra["unknown"], json!(["typo"]));
    }

    #[test]
    fn deferred_stage_validation_allows_any_plugin_load_order() {
        let mut reg = Registry::new();
        // Plugin A registers a hook BEFORE Plugin B declares the stage.
        reg.register_hook(Hook {
            stage: "bake.atlas".into(),
            handler_fn: Some("on_atlas".into()),
            after: vec!["plugin:z".into()],
            before: vec![],
            owner: "plugin:a".into(),
        })
        .unwrap();
        // Before stage exists, validate() catches the dangling hook.
        assert!(reg.validate().is_err());

        // Plugin Z registers hook and stage afterwards.
        reg.register_hook(Hook {
            stage: "bake.atlas".into(),
            handler_fn: Some("on_atlas_z".into()),
            after: vec![],
            before: vec![],
            owner: "plugin:z".into(),
        })
        .unwrap();
        reg.register_stage(Stage {
            id: "bake.atlas".into(),
            schema: None,
            doc: "Post-process atlas.".into(),
            continue_on_error: false,
            owner: "plugin:z".into(),
        })
        .unwrap();
        reg.validate().unwrap();

        let ordered: Vec<&str> = reg
            .hooks_for("bake.atlas")
            .into_iter()
            .map(|h| h.owner.as_str())
            .collect();
        assert_eq!(ordered, vec!["plugin:z", "plugin:a"]);
    }

    #[test]
    fn screens_have_no_reserved_ids_or_order_bans() {
        let mut reg = Registry::new();
        reg.register_screen(Screen {
            id: "3d".into(),
            label: "3D".into(),
            layout: ScreenLayout::Split,
            view: ScreenView::Script,
            kinds: None,
            order: 5,
            primary: false,
            owner: "plugin:viewer".into(),
            slots: vec!["3d.rail".into(), "3d.viewport".into()],
            cards: vec![],
            results: None,
            doing: String::new(),
            making: String::new(),
        })
        .unwrap();
        reg.register_slot(Slot {
            id: "3d.viewport".into(),
            screen: Some("3d".into()),
            region: "viewport".into(),
            owner: "plugin:viewer".into(),
            capabilities: vec!["viewer".into()],
            doc: String::new(),
            example: String::new(),
        })
        .unwrap();
        reg.register_kind(ProjectKind {
            id: "scene_kit".into(),
            label: "Scene".into(),
            plural: "Scenes".into(),
            new_label: "New Scene".into(),
            owner: "plugin:viewer".into(),
            doc: String::new(),
            primary_screens: vec!["3d".into()],
            default_screen: "3d".into(),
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
        reg.validate().unwrap();
    }

    #[test]
    fn jschema_covers_subset_limits_defaults_coercion_and_unions() {
        // Unsupported keywords and malformed schemas rejected.
        for bad in [
            json!({"$ref": "#/$defs/x"}),
            json!({"$defs": {}}),
            json!({"type": "object", "patternProperties": {}}),
            json!({"type": "thing"}),
            json!({"type": ["string", "string"]}),
            json!({"required": ["a", "a"]}),
            json!({"enum": []}),
            json!({"minimum": "1"}),
            json!({"minLength": -1}),
            json!({"minItems": true}),
            json!({"pattern": "("}),
            json!({"pattern": "a".repeat(201)}),
            json!({"anyOf": []}),
            json!({"type": "integer", "default": "x"}),
            json!({"uniqueItems": 1}),
            json!("string"),
        ] {
            assert!(
                jschema::check_schema(&bad, "its args").is_err(),
                "expected reject: {bad}"
            );
        }

        // Nesting limit enforced.
        let mut deep = json!({"type": "string"});
        for _ in 0..=jschema::MAX_DEPTH {
            deep = json!({"type": "array", "items": deep});
        }
        assert!(jschema::check_schema(&deep, "deep").is_err());

        // Type rules, integer float normalization, canonical equality, uniqueItems.
        let empty = HashSet::new();
        assert!(jschema::validate(&json!({"type": "integer"}), &json!(true), true, &empty, "the value").is_err());
        assert_eq!(
            jschema::validate(&json!({"type": "integer"}), &json!(3.0), true, &empty, "the value").unwrap(),
            json!(3)
        );
        assert!(jschema::validate(&json!({"enum": [1, 2]}), &json!(true), true, &empty, "the value").is_err());
        assert!(jschema::validate(&json!({"enum": [1, 2]}), &json!(1.0), true, &empty, "the value").is_ok());
        assert!(jschema::validate(
            &json!({"type": "array", "uniqueItems": true}),
            &json!([{"a": 1}, {"a": 1.0}]),
            true,
            &empty,
            "the value"
        )
        .is_err());

        // oneOf rejects matching more than one option.
        let one = json!({"oneOf": [{"type": "number"}, {"type": "integer"}]});
        assert!(jschema::validate(&one, &json!(2), true, &empty, "the value").is_err());
        assert_eq!(
            jschema::validate(&one, &json!(2.5), true, &empty, "the value").unwrap(),
            json!(2.5)
        );

        // URL string coercion only when requested.
        let url_schema = json!({
            "type": "object",
            "properties": {
                "size": {"type": "integer"},
                "scale": {"type": "number"},
                "on": {"type": "boolean"},
                "name": {"type": "string"},
                "maybe": {"type": ["integer", "null"]}
            }
        });
        let coerce: HashSet<String> = ["size", "scale", "on", "name", "maybe"]
            .into_iter()
            .map(String::from)
            .collect();
        let got = jschema::validate(
            &url_schema,
            &json!({"size": "12", "scale": "0.5", "on": "true", "name": "12", "maybe": ""}),
            true,
            &coerce,
            "the value",
        )
        .unwrap();
        assert_eq!(
            got,
            json!({"size": 12, "scale": 0.5, "on": true, "name": "12", "maybe": null})
        );
        assert!(jschema::validate(&url_schema, &json!({"size": "12"}), true, &empty, "the value").is_err());

        // Path rendering, limits, open additionalProperties schema, and args_schema closing.
        let nested = json!({
            "type": "object",
            "properties": {
                "size": {"type": "integer", "minimum": 16, "maximum": 512},
                "pose": {"type": "object", "properties": {"arms": {"type": "array", "items": {"type": "number"}}}},
                "name": {"type": "string", "minLength": 1, "pattern": "[a-z]+"}
            }
        });
        assert_eq!(
            jschema::validate(&nested, &json!({"pose": {"arms": [1, "x"]}}), true, &empty, "the value")
                .unwrap_err()
                .problems,
            vec!["pose.arms[1] must be a number"]
        );
        assert_eq!(
            jschema::validate(&nested, &json!({"name": ""}), true, &empty, "the value")
                .unwrap_err()
                .problems,
            vec!["name is empty"]
        );
        assert_eq!(
            jschema::validate(&nested, &json!({"name": "Ab"}), true, &empty, "the value")
                .unwrap_err()
                .problems,
            vec!["name doesn't have the expected form"]
        );
        let arr_s = json!({"type": "array", "items": {"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]}});
        assert_eq!(
            jschema::validate(&arr_s, &json!([{"n": "ok"}, {}]), true, &empty, "the answer")
                .unwrap_err()
                .problems,
            vec!["item 2 of the answer is missing 'n'"]
        );
        assert_eq!(
            jschema::validate(&arr_s, &json!([{"n": 1}]), true, &empty, "the answer")
                .unwrap_err()
                .problems,
            vec!["n in item 1 of the answer must be text"]
        );
        let open_s = json!({"type": "object", "additionalProperties": {"type": "number"}});
        assert!(jschema::validate(&open_s, &json!({"q": 1.5}), true, &empty, "the value").is_ok());
        assert!(jschema::validate(&open_s, &json!({"q": "bad"}), true, &empty, "the value").is_err());

        let closed = jschema::args_schema(&json!({}), "args").unwrap();
        assert_eq!(closed["type"], "object");
        assert_eq!(closed["additionalProperties"], false);
        assert!(jschema::args_schema(&json!({"type": "string"}), "args").is_err());
    }

    #[test]
    fn steps_ordering_methods_filtering_http_table_and_artifact_cycles() {
        let mut reg = Registry::new();
        for (id, deps) in [
            ("draft", vec![]),
            ("mesh", vec!["draft"]),
            ("tex", vec!["mesh"]),
            ("lod", vec!["mesh"]),
        ] {
            reg.register_artifact(Artifact {
                id: id.into(),
                label: id.into(),
                owner: "plugin:corekit".into(),
                doc: String::new(),
                kinds: None,
                scoped_to_variant: id != "draft",
                depends_on: deps.into_iter().map(String::from).collect(),
                files: vec![],
                data_keys: vec![],
                present_fn: None,
                validate_fn: None,
            })
            .unwrap();
        }
        assert_eq!(
            reg.downstream(&["draft"]),
            ["lod", "mesh", "tex"].into_iter().map(String::from).collect()
        );

        reg.register_step(Step {
            id: "draft".into(),
            card: "Draft".into(),
            doc: String::new(),
            produces: vec!["draft".into()],
            needs: vec![],
            after: None,
            before: None,
            main_action: None,
            kinds: None,
            optional: false,
            owner: "plugin:corekit".into(),
            done_fn: None,
            lock_fn: None,
        })
        .unwrap();
        reg.register_step(Step {
            id: "export".into(),
            card: "Export".into(),
            doc: String::new(),
            produces: vec![],
            needs: vec!["mesh".into()],
            after: Some("tex".into()),
            before: None,
            main_action: None,
            kinds: None,
            optional: false,
            owner: "plugin:corekit".into(),
            done_fn: None,
            lock_fn: None,
        })
        .unwrap();
        reg.register_step(Step {
            id: "mesh".into(),
            card: "Mesh".into(),
            doc: String::new(),
            produces: vec!["mesh".into()],
            needs: vec!["draft".into()],
            after: Some("draft".into()),
            before: Some("tex".into()),
            main_action: None,
            kinds: None,
            optional: false,
            owner: "plugin:corekit".into(),
            done_fn: None,
            lock_fn: None,
        })
        .unwrap();
        reg.register_step(Step {
            id: "tex".into(),
            card: "Tex".into(),
            doc: String::new(),
            produces: vec!["tex".into()],
            needs: vec!["mesh".into()],
            after: Some("mesh".into()),
            before: Some("export".into()),
            main_action: None,
            kinds: None,
            optional: false,
            owner: "plugin:corekit".into(),
            done_fn: None,
            lock_fn: None,
        })
        .unwrap();
        reg.register_step(Step {
            id: "lod".into(),
            card: "LOD".into(),
            doc: String::new(),
            produces: vec!["lod".into()],
            needs: vec!["mesh".into()],
            after: Some("tex".into()),
            before: Some("export".into()),
            main_action: None,
            kinds: None,
            optional: true,
            owner: "plugin:lod".into(),
            done_fn: None,
            lock_fn: None,
        })
        .unwrap();

        let order: Vec<&str> = reg
            .steps_in_order(None)
            .unwrap()
            .into_iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(order, vec!["draft", "mesh", "tex", "lod", "export"]);

        // Method capability filtering.
        reg.register_method(Method {
            step: "mesh".into(),
            id: "builtin".into(),
            label: "Built-in".into(),
            handler_fn: None,
            default: true,
            needs: Map::new(),
            owner: "plugin:corekit".into(),
        })
        .unwrap();
        let mut high_needs = Map::new();
        high_needs.insert("gpu".into(), json!("cuda"));
        high_needs.insert("vram_gb".into(), json!(12));
        reg.register_method(Method {
            step: "mesh".into(),
            id: "heavy".into(),
            label: "Heavy".into(),
            handler_fn: None,
            default: false,
            needs: high_needs,
            owner: "plugin:heavy".into(),
        })
        .unwrap();

        let cap_cuda_24 = json!({"gpu": "cuda", "vram_gb": 24}).as_object().unwrap().clone();
        let cap_vk_24 = json!({"gpu": "vulkan", "vram_gb": 24}).as_object().unwrap().clone();
        let cap_cuda_8 = json!({"gpu": "cuda", "vram_gb": 8}).as_object().unwrap().clone();
        assert_eq!(reg.methods_for("mesh", &cap_cuda_24).len(), 2);
        assert_eq!(reg.methods_for("mesh", &cap_vk_24).len(), 1);
        assert_eq!(reg.methods_for("mesh", &cap_cuda_8).len(), 1);

        // HTTP route sorting: literal before `{param}` before `{*rest}`, duplicate refused.
        reg.register_action(ActionDecl {
            id: "a.wild".into(),
            http: vec!["GET /items/{*rest}".into()],
            effect: Some(Effect::Read),
            owner: "core".into(),
            ..Default::default()
        })
        .unwrap();
        reg.register_action(ActionDecl {
            id: "a.param".into(),
            http: vec!["GET /items/{id}".into()],
            effect: Some(Effect::Read),
            owner: "core".into(),
            ..Default::default()
        })
        .unwrap();
        reg.register_action(ActionDecl {
            id: "a.exact".into(),
            http: vec!["GET /items/special".into()],
            effect: Some(Effect::Read),
            owner: "core".into(),
            ..Default::default()
        })
        .unwrap();
        let table = reg.http_table().unwrap();
        let pats: Vec<&str> = table.iter().map(|r| r.pattern.as_str()).collect();
        assert_eq!(
            pats,
            vec![
                "/api/lite/items/special",
                "/api/lite/items/{id}",
                "/api/lite/items/{*rest}"
            ]
        );
        reg.validate().unwrap();

        // Artifact dependency cycle is rejected by validate().
        let mut cyc = Registry::new();
        cyc.register_artifact(Artifact {
            id: "a".into(),
            label: "A".into(),
            owner: "core".into(),
            doc: String::new(),
            kinds: None,
            scoped_to_variant: false,
            depends_on: vec!["b".into()],
            files: vec![],
            data_keys: vec![],
            present_fn: None,
            validate_fn: None,
        })
        .unwrap();
        cyc.register_artifact(Artifact {
            id: "b".into(),
            label: "B".into(),
            owner: "core".into(),
            doc: String::new(),
            kinds: None,
            scoped_to_variant: false,
            depends_on: vec!["a".into()],
            files: vec![],
            data_keys: vec![],
            present_fn: None,
            validate_fn: None,
        })
        .unwrap();
        assert!(cyc.validate().is_err());
    }

    #[test]
    fn screen_primary_and_shared_project_kinds_merge_cleanly() {
        let mut reg = Registry::new();
        reg.register_screen(Screen {
            id: "second".into(),
            label: "Second".into(),
            layout: ScreenLayout::Workbench,
            view: ScreenView::Script,
            kinds: Some(vec!["unit".into()]),
            order: 20,
            primary: true,
            owner: "plugin:beta".into(),
            slots: vec![],
            cards: vec![],
            results: None,
            doing: String::new(),
            making: String::new(),
        })
        .unwrap();
        reg.register_screen(Screen {
            id: "first".into(),
            label: "First".into(),
            layout: ScreenLayout::Workbench,
            view: ScreenView::Script,
            kinds: Some(vec!["unit".into()]),
            order: 10,
            primary: true,
            owner: "plugin:alpha".into(),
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
            owner: "plugin:alpha".into(),
            doc: String::new(),
            primary_screens: vec![],
            default_screen: String::new(),
            uses_variants: true,
            variant_label: "Variant".into(),
            protected_variants: Default::default(),
            init_data_fn: None,
            hydrate_data_fn: None,
            init_variant_fn: None,
            summarize_fn: None,
            export_fn: None,
        })
        .unwrap();
        // Same owner declaring the same kind twice is still refused.
        assert!(reg
            .register_kind(ProjectKind {
                id: "unit".into(),
                label: "Unit".into(),
                plural: "Units".into(),
                new_label: "New Unit".into(),
                owner: "plugin:alpha".into(),
                doc: String::new(),
                primary_screens: vec![],
                default_screen: String::new(),
                uses_variants: true,
                variant_label: "Variant".into(),
                protected_variants: Default::default(),
                init_data_fn: None,
                hydrate_data_fn: None,
                init_variant_fn: None,
                summarize_fn: None,
                export_fn: None,
            })
            .is_err());
        // Different owner with mismatching uses_variants is refused.
        assert!(reg
            .register_kind(ProjectKind {
                id: "unit".into(),
                label: "Unit".into(),
                plural: "Units".into(),
                new_label: "New Unit".into(),
                owner: "plugin:beta".into(),
                doc: String::new(),
                primary_screens: vec![],
                default_screen: String::new(),
                uses_variants: false,
                variant_label: String::new(),
                protected_variants: Default::default(),
                init_data_fn: None,
                hydrate_data_fn: None,
                init_variant_fn: None,
                summarize_fn: None,
                export_fn: None,
            })
            .is_err());
        // Different owner with matching uses_variants merges idempotently.
        reg.register_kind(ProjectKind {
            id: "unit".into(),
            label: "Unit".into(),
            plural: "Units".into(),
            new_label: "New Unit".into(),
            owner: "plugin:beta".into(),
            doc: "Shared unit kind.".into(),
            primary_screens: vec![],
            default_screen: String::new(),
            uses_variants: true,
            variant_label: "Variant".into(),
            protected_variants: Default::default(),
            init_data_fn: None,
            hydrate_data_fn: None,
            init_variant_fn: None,
            summarize_fn: None,
            export_fn: None,
        })
        .unwrap();
        reg.validate().unwrap();
        let kind = &reg.kinds["unit"];
        assert_eq!(kind.doc, "Shared unit kind.");
        let (primaries, def) = reg.effective_primary_screens(kind);
        assert_eq!(primaries, vec!["first".to_string(), "second".to_string()]);
        assert_eq!(def, "first");
    }
}
