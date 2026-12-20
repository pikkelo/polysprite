//! Static checks on a developer plugin's files, run by `plugin.check` (and so by every write tool).
//!
//! Every rule is the same for every plugin. The text is scanned with strings, comments and regexes
//! blanked, so a name inside a string never matches. An error is something that fails when the code
//! runs (the write is refused); a warning runs but misbehaves or breaks a rule. A check that would
//! need to guess intent is not here: it only reports what the code and `plugins/studio/docs/api.json`
//! (generated from the code, the one list of valid `ps` and `ctx` members) settle.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Value};

use super::manifest::ManifestDrawer;
use crate::frames::is_extension_slot;

const API_JSON: &str = include_str!("../../../../../plugins/studio/docs/api.json");

/// The page and action facts the structural checks need; none when the plugin didn't load.
pub(super) struct Structure {
    pub pages: Vec<PageFacts>,
    /// `(action id, has an http route)`.
    pub actions: Vec<(String, bool)>,
    pub library: bool,
}

pub(super) struct PageFacts {
    pub id: String,
    pub slot: Option<String>,
    pub scripts: Vec<String>,
    pub styles: Vec<String>,
}

struct Members {
    params: HashMap<String, Option<String>>,
    /// Member path -> parameter name -> `text`, `number`, `list`, `object` or `element`.
    kinds: HashMap<String, HashMap<String, String>>,
    children: HashMap<String, Vec<String>>,
}

struct Api {
    ps: Members,
    ctx: Members,
    icons: HashSet<String>,
}

static API: LazyLock<Api> = LazyLock::new(|| {
    let doc: Value = serde_json::from_str(API_JSON).expect("api.json is valid");
    let members = |key: &str| {
        let mut params = HashMap::new();
        let mut kinds = HashMap::new();
        let mut children: HashMap<String, Vec<String>> = HashMap::new();
        for member in doc[key].as_array().into_iter().flatten() {
            let path = member["path"].as_str().unwrap_or_default().to_owned();
            if let Some((parent, last)) = path.rsplit_once('.') {
                children.entry(parent.to_owned()).or_default().push(last.to_owned());
            }
            if let Some(map) = member["kinds"].as_object() {
                kinds.insert(path.clone(), map.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect());
            }
            params.insert(path, member["params"].as_str().map(str::to_owned));
        }
        Members { params, kinds, children }
    };
    Api {
        ps: members("ps"),
        ctx: members("ctx"),
        icons: doc["drawerIcons"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_owned)).collect(),
    }
});

struct Source {
    rel: String,
    text: String,
    masked: String,
}

impl Source {
    fn line(&self, offset: usize) -> u64 {
        self.text.as_bytes()[..offset].iter().filter(|b| **b == b'\n').count() as u64 + 1
    }
}

struct Out<'a> {
    errors: &'a mut Vec<Value>,
    warnings: &'a mut Vec<Value>,
}

impl Out<'_> {
    fn error(&mut self, src: &Source, offset: usize, message: String) {
        push_unique(self.errors, diag(src, offset, message));
    }

    fn warning(&mut self, src: &Source, offset: usize, message: String) {
        push_unique(self.warnings, diag(src, offset, message));
    }
}

fn diag(src: &Source, offset: usize, message: String) -> Value {
    json!({"file": src.rel, "line": src.line(offset), "message": message})
}

fn push_unique(list: &mut Vec<Value>, value: Value) {
    if !list.contains(&value) {
        list.push(value);
    }
}

pub(super) fn check(
    folder: &Path, files: &[String], structure: Option<&Structure>, drawers: &[ManifestDrawer],
    errors: &mut Vec<Value>, warnings: &mut Vec<Value>,
) {
    let mut sources = Vec::new();
    let mut texts = Vec::new();
    for rel in files {
        let ext = Path::new(rel).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "js" | "css" | "toml" | "json" | "html") {
            continue;
        }
        let Ok(text) = fs::read_to_string(folder.join(rel)) else { continue };
        if ext == "js" {
            let masked = mask(&text);
            sources.push(Source { rel: rel.clone(), text: text.clone(), masked });
        }
        texts.push((rel.as_str(), text));
    }
    let mut out = Out { errors, warnings };
    for src in &sources {
        if src.rel.starts_with("ui/") {
            check_members(src, "ps", &API.ps, &mut out);
            check_ui_arguments(src, &mut out);
        } else {
            check_timers(src, &mut out);
            if !src.rel.starts_with("tests/") {
                check_members(src, "ctx", &API.ctx, &mut out);
                check_ctx_assignment(src, &mut out);
            }
        }
    }
    if let Some(structure) = structure {
        let actions: HashMap<&str, bool> = structure.actions.iter().map(|(id, http)| (id.as_str(), *http)).collect();
        for src in sources.iter().filter(|s| s.rel.starts_with("ui/")) {
            check_action_calls(src, &actions, &mut out);
        }
        for page in &structure.pages {
            check_mount_form(page, &sources, &mut out);
        }
        if !structure.library {
            check_unused_files(structure, files, &texts, &mut out);
        }
    }
    for drawer in drawers {
        if !API.icons.contains(&drawer.icon) {
            let mut names: Vec<&str> = API.icons.iter().map(String::as_str).collect();
            names.sort_unstable();
            warnings.push(json!({"file": "plugin.toml", "line": null, "message": format!(
                "Drawer '{}' uses icon '{}', which the studio doesn't have, so its button shows no picture. Use one of: {}.",
                drawer.id, drawer.icon, names.join(", "))}));
        }
    }
}

// ---------------------------------------------------------------- scanning

/// The source with the insides of strings, templates, regexes and comments blanked (same length, so
/// offsets agree with the original).
fn mask(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for byte in &mut out[from.min(b.len())..to.min(b.len())] {
            if *byte != b'\n' && *byte != b'\r' {
                *byte = b' ';
            }
        }
    };
    fn template(b: &[u8], start: usize, out: &mut Vec<u8>, blank: &dyn Fn(&mut Vec<u8>, usize, usize)) -> usize {
        let mut j = start + 1;
        while j < b.len() && b[j] != b'`' {
            if b[j] == b'\\' {
                j += 2;
            } else if b[j] == b'$' && b.get(j + 1) == Some(&b'{') {
                let mut depth = 1;
                j += 2;
                while j < b.len() && depth > 0 {
                    if b[j] == b'`' {
                        j = template(b, j, out, blank);
                    } else {
                        match b[j] {
                            b'{' => depth += 1,
                            b'}' => depth -= 1,
                            _ => {}
                        }
                        j += 1;
                    }
                }
            } else {
                j += 1;
            }
        }
        blank(out, start + 1, j);
        j + 1
    }
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            let j = b[i..].iter().position(|x| *x == b'\n').map_or(b.len(), |p| i + p);
            blank(&mut out, i, j);
            i = j;
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let j = src[i + 2..].find("*/").map_or(b.len(), |p| i + 2 + p + 2);
            blank(&mut out, i, j);
            i = j;
        } else if c == b'"' || c == b'\'' {
            let mut j = i + 1;
            while j < b.len() && b[j] != c && b[j] != b'\n' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            blank(&mut out, i + 1, j);
            i = j + 1;
        } else if c == b'`' {
            i = template(b, i, &mut out, &blank);
        } else if c == b'/' {
            let mut k = i;
            while k > 0 && (out[k - 1] as char).is_whitespace() {
                k -= 1;
            }
            let before = &out[k.saturating_sub(7)..k];
            let regex_start = k == 0
                || b"(,=:[!&|?{};+-*%<>~^".contains(&out[k - 1])
                || before.ends_with(b"return") || before.ends_with(b"typeof");
            if regex_start {
                let mut j = i + 1;
                let mut in_class = false;
                while j < b.len() && (b[j] != b'/' || in_class) && b[j] != b'\n' {
                    match b[j] {
                        b'\\' => j += 1,
                        b'[' => in_class = true,
                        b']' => in_class = false,
                        _ => {}
                    }
                    j += 1;
                }
                blank(&mut out, i + 1, j);
                i = j + 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| src.to_owned())
}

/// The index of the bracket that closes the one at `open`.
fn matching(masked: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, byte) in masked.bytes().enumerate().skip(open) {
        match byte {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// The `[start, end)` ranges of a call's top-level arguments, with the index of its `)`.
fn call_args(masked: &str, open: usize) -> Option<(Vec<(usize, usize)>, usize)> {
    let close = matching(masked, open)?;
    let mut args = Vec::new();
    let mut depth = 0;
    let mut start = open + 1;
    for (i, byte) in masked.bytes().enumerate().take(close).skip(open + 1) {
        match byte {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth -= 1,
            b',' if depth == 0 => {
                args.push((start, i));
                start = i + 1;
            }
            _ => {}
        }
    }
    if !masked[start..close].trim().is_empty() {
        args.push((start, close));
    }
    Some((args, close))
}

/// The range with surrounding whitespace removed.
fn trimmed(masked: &str, (start, end): (usize, usize)) -> (usize, usize) {
    let text = &masked[start..end];
    let lead = text.len() - text.trim_start().len();
    (start + lead, end - (text.len() - text.trim_end().len()))
}

fn chain_regex(root: &str) -> Regex {
    Regex::new(&format!(r"(?:^|[^\w$.])({root})((?:\s*\??\.\s*[A-Za-z_$][\w$]*)+)")).unwrap()
}

static PS_CHAIN: LazyLock<Regex> = LazyLock::new(|| chain_regex("ps"));
static CTX_CHAIN: LazyLock<Regex> = LazyLock::new(|| chain_regex("ctx"));

fn segments(chain: &str) -> Vec<&str> {
    chain.split('.').map(|s| s.trim().trim_end_matches('?').trim()).filter(|s| !s.is_empty()).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (prev + usize::from(ca != cb)).min(row[j] + 1).min(row[j + 1] + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

// ---------------------------------------------------------------- checks

static PS_PARAM: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?:\bfunction\s*\*?\s*(\w*)\s*|\b(\w+)\s*)?\(([^()]*)\)\s*(?:=>|\{)|\b(ps)\s*=>"
).unwrap());
static LOCAL_PS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(?:const|let|var)\s+ps\b").unwrap());

/// A file that binds its own `ps` (a parameter other than the extension's `mount(root, ps)`, or a
/// declaration) uses the name for something else, so its `ps.` members can't be judged.
fn rebinds_ps(masked: &str) -> bool {
    if LOCAL_PS.is_match(masked) {
        return true;
    }
    PS_PARAM.captures_iter(masked).any(|c| {
        if c.get(4).is_some() {
            return true;
        }
        let name = c.get(1).or(c.get(2)).map_or("", |m| m.as_str());
        let has_ps = c[3].split(',').any(|p| p.trim().split('=').next().unwrap_or("").trim() == "ps");
        has_ps && name != "mount" && !matches!(name, "if" | "while" | "for" | "switch" | "catch" | "return")
    })
}

/// A member of `ps` or `ctx` the generated reference doesn't list, where its parent lists its
/// members (a member without a listed shape, like `ctx.kernels`, takes any name).
fn check_members(src: &Source, root: &str, members: &Members, out: &mut Out) {
    if root == "ps" && rebinds_ps(&src.masked) {
        return;
    }
    let chains = if root == "ps" { &*PS_CHAIN } else { &*CTX_CHAIN };
    for caps in chains.captures_iter(&src.masked) {
        let start = caps.get(1).unwrap().start();
        let chain = caps.get(2).unwrap();
        let names = segments(chain.as_str());
        let mut path = root.to_owned();
        for (i, name) in names.iter().enumerate() {
            let parent = path.clone();
            path = format!("{path}.{name}");
            if members.params.contains_key(&path) {
                continue;
            }
            let Some(siblings) = members.children.get(&parent) else { break };
            let lower = name.to_ascii_lowercase();
            let near = siblings.iter().filter_map(|s| {
                let distance = if s.to_ascii_lowercase() == lower { 0 } else { edit_distance(s, name) };
                (distance <= 2.max(name.len() / 4)).then_some((distance, s))
            }).min();
            let hint = near.map(|(_, s)| format!(" Did you mean `{parent}.{s}`?")).unwrap_or_default();
            let mut listed: Vec<&str> = siblings.iter().map(String::as_str).collect();
            listed.sort_unstable();
            let after = &src.masked[chain.end()..];
            let called = after.trim_start().starts_with('(') || i + 1 < names.len();
            let message = format!(
                "`{path}` isn't a member of `{parent}`.{hint} `{parent}` has: {}. Signatures: plugin.docs({{topic: \"api:{parent}\"}}).",
                listed.join(", "));
            if called {
                out.error(src, start, message);
            } else {
                out.warning(src, start, message);
            }
            break;
        }
    }
}

static CTX_ASSIGN: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?:^|[^\w$.])(ctx(?:\s*\??\.\s*[A-Za-z_$][\w$]*)+)\s*(?:=[^=>]|[-+*/%|&^]=|\*\*=|\?\?=|\|\|=|&&=|<<=|>>>?=|\+\+|--)"
).unwrap());
static LOCAL_CTX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(?:const|let|var)\s+ctx\b").unwrap());

/// `ctx` and everything on it (`ctx.me.data` included) is frozen: assigning throws.
fn check_ctx_assignment(src: &Source, out: &mut Out) {
    if LOCAL_CTX.is_match(&src.masked) {
        return;
    }
    for caps in CTX_ASSIGN.captures_iter(&src.masked) {
        let target = caps.get(1).unwrap();
        let path: String = target.as_str().split_whitespace().collect();
        out.error(src, target.start(), format!(
            "`{path}` is part of the frozen `ctx`, so assigning to it throws. Keep your own state in a local variable; the plugin's stored files change with ctx.me.data.writeJson(name, value) and the open project's data with ctx.project.setData({{...}}) (guide:ctx)."));
    }
}

static TIMER: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?:^|[^\w$.])(?:globalThis\s*\.\s*)?(setTimeout|setInterval|clearTimeout|clearInterval)\s*\("
).unwrap());

fn check_timers(src: &Source, out: &mut Out) {
    for caps in TIMER.captures_iter(&src.masked) {
        let name = caps.get(1).unwrap();
        out.error(src, name.start(), format!(
            "Plugin code has no {}: calling it throws. Wait with `await ctx.sleep(ms)` (one call ends after 20 s, 300 s with `long: true`); work that repeats belongs in a page, or in jobs the page starts with ps.runJob (guide:ctx).",
            name.as_str()));
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Text,
    Number,
    Bool,
    Array,
    Object,
    Function,
    Unknown,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Text => "a string",
            Kind::Number => "a number",
            Kind::Bool => "a boolean",
            Kind::Array => "an array",
            Kind::Object => "an object",
            Kind::Function => "a function",
            Kind::Unknown => "something else",
        }
    }
}

/// What an argument is when it is a whole literal; anything computed is `Unknown`.
fn classify(masked: &str, range: (usize, usize)) -> Kind {
    let (start, end) = trimmed(masked, range);
    let text = &masked[start..end];
    let Some(first) = text.bytes().next() else { return Kind::Unknown };
    match first {
        b'"' | b'\'' | b'`' if text.len() >= 2 && text.as_bytes()[text.len() - 1] == first
            && !text[1..text.len() - 1].contains(first as char) => Kind::Text,
        b'[' if matching(masked, start) == Some(end - 1) => Kind::Array,
        b'{' if matching(masked, start) == Some(end - 1) => Kind::Object,
        b'0'..=b'9' if text.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_')) => Kind::Number,
        _ if text == "true" || text == "false" => Kind::Bool,
        _ if text.starts_with("function") || has_arrow(text) => Kind::Function,
        _ => Kind::Unknown,
    }
}

fn has_arrow(text: &str) -> bool {
    let mut depth = 0;
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth -= 1,
            b'=' if depth == 0 && bytes.get(i + 1) == Some(&b'>') => return true,
            _ => {}
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq)]
enum Expect {
    Text,
    Number,
    Array,
    Object,
    Node,
}

/// The kinds a member states for its parameters (api.json `kinds`, written beside the code in ps_ui.js).
fn expectation(kind: &str) -> Option<Expect> {
    match kind {
        "text" => Some(Expect::Text),
        "number" => Some(Expect::Number),
        "list" => Some(Expect::Array),
        "object" => Some(Expect::Object),
        "element" => Some(Expect::Node),
        _ => None,
    }
}

fn split_params(params: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0;
    let mut start = 0;
    for (i, c) in params.char_indices() {
        match c {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&params[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if !params[start..].trim().is_empty() {
        parts.push(&params[start..]);
    }
    parts
}

static UI_CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?:^|[^\w$.])ps\s*\.\s*ui\s*\.\s*([A-Za-z_$][\w$]*)\s*\("
).unwrap());

/// `ps.ui.*` arguments of the wrong kind. An array where a list is expected throws; the rest still
/// runs but renders wrongly.
fn check_ui_arguments(src: &Source, out: &mut Out) {
    for caps in UI_CALL.captures_iter(&src.masked) {
        let name = caps.get(1).unwrap().as_str();
        let Some(Some(params)) = API.ps.params.get(&format!("ps.ui.{name}")) else { continue };
        let open = caps.get(0).unwrap().end() - 1;
        let Some((args, _)) = call_args(&src.masked, open) else { continue };
        let params = split_params(params);
        let kinds = API.ps.kinds.get(&format!("ps.ui.{name}"));
        for (arg, param) in args.iter().zip(&params) {
            let param_name = param.trim().split('=').next().unwrap_or("").trim();
            let Some(want) = kinds.and_then(|k| k.get(param_name)).and_then(|k| expectation(k)) else { continue };
            let got = classify(&src.masked, *arg);
            let wrong = match want {
                Expect::Text => matches!(got, Kind::Object | Kind::Array | Kind::Function | Kind::Bool),
                Expect::Number => matches!(got, Kind::Text | Kind::Object | Kind::Array | Kind::Function | Kind::Bool),
                Expect::Array => matches!(got, Kind::Text | Kind::Number | Kind::Bool | Kind::Object | Kind::Function),
                Expect::Object => matches!(got, Kind::Text | Kind::Number | Kind::Bool | Kind::Array | Kind::Function),
                Expect::Node => matches!(got, Kind::Text | Kind::Number | Kind::Bool | Kind::Array | Kind::Object | Kind::Function),
            };
            if !wrong {
                continue;
            }
            let (want_name, fix) = match want {
                Expect::Text => ("a string", "pass the text itself"),
                Expect::Number => ("a number", "pass the number"),
                Expect::Array => ("an array like [{ id, label }]", "pass the list"),
                Expect::Object => ("an options object like { onClick, ... }", "pass the options as one object; the text goes in the first argument"),
                Expect::Node => ("an element", "build the control first (ps.ui.select, ps.ui.checkbox, ps.ui.slider, ps.ui.textarea ...) and pass what it returns"),
            };
            let message = format!(
                "ps.ui.{name}({}): `{param_name}` is {want_name}, but this passes {}; {fix}. Signature: plugin.docs({{topic: \"api:ps.ui.{name}\"}}).",
                params.iter().map(|p| p.trim().split('=').next().unwrap_or("").trim()).collect::<Vec<_>>().join(", "),
                got.name());
            let at = trimmed(&src.masked, *arg).0;
            if want == Expect::Array {
                out.error(src, at, message);
            } else {
                out.warning(src, at, message);
            }
        }
    }
}

static PAGE_CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?:^|[^\w$.])ps\s*\.\s*(call|runJob|jobs\s*\.\s*enqueue|pending\s*\.\s*add)\s*\("
).unwrap());
static ACTION_KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"\baction\s*:\s*["']([^"']+)["']"#).unwrap());

fn literal(src: &Source, range: (usize, usize)) -> Option<&str> {
    let (start, end) = trimmed(&src.masked, range);
    (classify(&src.masked, range) == Kind::Text && src.text.as_bytes()[start] != b'`').then(|| &src.text[start + 1..end - 1])
}

/// A page reaches only its own plugin's actions that declare an `http` route.
fn check_action_calls(src: &Source, actions: &HashMap<&str, bool>, out: &mut Out) {
    for caps in PAGE_CALL.captures_iter(&src.masked) {
        let call = caps.get(1).unwrap().as_str();
        let open = caps.get(0).unwrap().end() - 1;
        let Some((args, _)) = call_args(&src.masked, open) else { continue };
        let mut ids = Vec::new();
        if call.starts_with("pending") {
            if let Some(range) = args.first() {
                let region = &src.text[range.0..range.1];
                ids.extend(ACTION_KEY.captures_iter(region).map(|c| (range.0 + c.get(1).unwrap().start(), c[1].to_owned())));
            }
        } else {
            let index = usize::from(call == "runJob");
            if let Some(range) = args.get(index) {
                if let Some(id) = literal(src, *range) {
                    ids.push((trimmed(&src.masked, *range).0 + 1, id.to_owned()));
                }
            }
        }
        for (at, id) in ids {
            match actions.get(id.as_str()) {
                None => out.error(src, at, format!(
                    "'{id}' isn't one of this plugin's actions, and a page reaches only its own plugin's actions. To use another plugin's action, declare one of your own in plugin.js that does `await ctx.call(\"{id}\", args)`, give it `http: \"POST /name\"`, and call that from the page.")),
                Some(false) => out.error(src, at, format!(
                    "'{id}' has no `http` route, and a page reaches only actions that declare one. Add `http: \"POST /name\"` to the action in plugin.js.")),
                Some(true) => {}
            }
        }
    }
}

static MODULE_SYNTAX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?m)^[ \t]*(?:export\s*[{*]|export\s+(?:default|function|async|const|let|var|class)\b|import(?:\s+[\w$]|\s*[{*"']))"#).unwrap());
static EXPORTED_MOUNT: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?m)^[ \t]*export\s+(?:(?:async\s+)?function\s*\*?\s*|(?:const|let|var)\s+)mount\b|^[ \t]*export\s*\{[^}]*\bmount\b"
).unwrap());
static MOUNT_CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|[^\w$.])ps\s*\.\s*mount\s*\(").unwrap());
static MOUNT_KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bmount\b\s*[(:,}]").unwrap());

/// A page starts the way its slot says: `ps.mount` in a classic script for a screen or the drawer,
/// `export function mount(root, ps)` in an ES module for an extension slot.
fn check_mount_form(page: &PageFacts, sources: &[Source], out: &mut Out) {
    let Some(slot) = page.slot.as_deref() else { return };
    let scripts: Vec<&Source> = page.scripts.iter()
        .filter_map(|script| sources.iter().find(|s| s.rel == format!("ui/{script}"))).collect();
    let Some(first) = scripts.first() else { return };
    if !is_extension_slot(Some(slot)) {
        for src in &scripts {
            if let Some(found) = MODULE_SYNTAX.find(&src.masked) {
                out.error(src, found.start(), format!(
                    "Page '{}' (slot {slot}) loads as a classic script, so `import` and `export` are syntax errors. Start it with `ps.mount(\"{slot}\", el)` and share code by listing the files in the page's `scripts` (guide:ui2d).",
                    page.id));
            }
        }
        let mut mounted = false;
        for src in &scripts {
            for caps in MOUNT_CALL.find_iter(&src.masked) {
                mounted = true;
                let open = caps.end() - 1;
                let Some((args, _)) = call_args(&src.masked, open) else { continue };
                if let Some(used) = args.first().and_then(|r| literal(src, *r)) {
                    if used != slot {
                        out.error(src, open, format!(
                            "ps.mount(\"{used}\") in page '{}', whose slot is \"{slot}\": a page mounts only its own slot. Use ps.mount(\"{slot}\", ...).",
                            page.id));
                    }
                }
                if slot == "screen.workbench" {
                    let has_mount = args.get(2).map(|r| {
                        let (start, end) = trimmed(&src.masked, *r);
                        if classify(&src.masked, (start, end)) != Kind::Object {
                            return true;
                        }
                        MOUNT_KEY.find_iter(&src.masked[start..end]).any(|m| {
                            let depth = src.masked[start..start + m.start()].bytes()
                                .fold(0i32, |d, c| d + i32::from(matches!(c, b'{' | b'(' | b'[')) - i32::from(matches!(c, b'}' | b')' | b']')));
                            depth == 1 && src.masked.as_bytes()[start + m.start().saturating_sub(1)] != b'.'
                        })
                    }).unwrap_or(false);
                    if !has_mount {
                        out.error(src, open, format!(
                            "ps.mount(\"screen.workbench\") needs `opts.mount(wb)`: the workbench is built there, into wb.root, and the element argument is null. Write `ps.mount(\"screen.workbench\", null, {{ screen: \"<screen id>\", mount(wb) {{ wb.root.append(...); }} }})` (slot:screen.workbench)."));
                    }
                }
            }
        }
        if !mounted {
            out.error(first, 0, format!(
                "Page '{}' (slot {slot}) never calls ps.mount, so nothing shows. Call `ps.mount(\"{slot}\", el)` in its scripts (slot:{slot}).",
                page.id));
        }
    } else if !EXPORTED_MOUNT.is_match(&first.masked) {
        out.error(first, 0, format!(
            "Page '{}' (slot {slot}) is an ES module the shell mounts, and its first script doesn't export `mount`. Write `export function mount(root, ps) {{ root.append(...); return () => {{ /* cleanup */ }}; }}` (slot:{slot}).",
            page.id));
    }
}

/// `ui/` scripts and styles that no page lists and no other file of the plugin names.
fn check_unused_files(structure: &Structure, files: &[String], texts: &[(&str, String)], out: &mut Out) {
    let used: HashSet<String> = structure.pages.iter()
        .flat_map(|p| p.scripts.iter().chain(&p.styles)).map(|f| format!("ui/{f}")).collect();
    for rel in files {
        let Some(inside) = rel.strip_prefix("ui/") else { continue };
        if !(rel.ends_with(".js") || rel.ends_with(".css")) || used.contains(rel) {
            continue;
        }
        let base = inside.rsplit('/').next().unwrap_or(inside);
        if texts.iter().any(|(other, text)| other != rel && text.contains(base)) {
            continue;
        }
        warn_file(out, rel, format!(
            "{rel} isn't listed in any page's scripts or styles and no other file names it, so it never loads (a leftover from a template?). List it in the page, or remove it with plugin.delete_file."));
    }
}

fn warn_file(out: &mut Out, rel: &str, message: String) {
    push_unique(out.warnings, json!({"file": rel, "line": null, "message": message}));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(files: &[(&str, &str)], structure: Option<Structure>) -> (Vec<Value>, Vec<Value>) {
        let dir = std::env::temp_dir().join(format!("ps_lint_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        for (rel, text) in files {
            let path = dir.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        let names: Vec<String> = files.iter().map(|(rel, _)| (*rel).to_owned()).collect();
        let (mut errors, mut warnings) = (Vec::new(), Vec::new());
        check(&dir, &names, structure.as_ref(), &[], &mut errors, &mut warnings);
        fs::remove_dir_all(&dir).unwrap();
        (errors, warnings)
    }

    fn page(slot: &str, scripts: &[&str]) -> Structure {
        Structure {
            pages: vec![PageFacts { id: "p".into(), slot: Some(slot.into()), scripts: scripts.iter().map(|s| (*s).into()).collect(), styles: vec![] }],
            actions: vec![("t.own".into(), true), ("t.quiet".into(), false)],
            library: false,
        }
    }

    fn says(list: &[Value], needle: &str) -> bool {
        list.iter().any(|d| d["message"].as_str().unwrap().contains(needle))
    }

    #[test]
    fn an_unknown_member_names_the_right_one() {
        let (errors, warnings) = run(&[("ui/a.js", "ps.ui.fild('x', y);\nlet n = ps.state.nothing;\n// ps.ui.comment()\nconst s = 'ps.ui.inString()';\n"),
            ("plugin.js", "ctx.me.data.get('a');\n")], None);
        assert!(says(&errors, "`ps.ui.fild` isn't a member of `ps.ui`. Did you mean `ps.ui.field`?"), "{errors:?}");
        assert!(says(&errors, "`ctx.me.data.get`"), "{errors:?}");
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert_eq!(errors[0]["line"], 1);
        assert!(says(&warnings, "ps.state.nothing") || warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn assigning_to_a_frozen_host_object_is_an_error() {
        let (errors, _) = run(&[("plugin.js", "run(ctx) { ctx.me.data = {}; ctx.me.data.n += 1; if (ctx.x == 1) {} }\n")], None);
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(says(&errors, "frozen") && says(&errors, "ctx.me.data.writeJson"), "{errors:?}");
        let (errors, _) = run(&[("plugin.js", "const ctx = {}; ctx.a = 1;\n")], None);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn timers_in_plugin_code_point_to_sleep() {
        let (errors, _) = run(&[("lib/a.js", "setTimeout(() => {}, 5);\nconst t = typeof setTimeout;\n// setInterval(f)\n")], None);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(says(&errors, "await ctx.sleep(ms)"), "{errors:?}");
        assert_eq!(errors[0]["line"], 1);
    }

    #[test]
    fn a_page_mounts_the_way_its_slot_says() {
        let (errors, _) = run(&[("ui/a.js", "export function mount(root, ps) {}\n")], Some(page("app.drawer", &["a.js"])));
        assert!(says(&errors, "classic script") && says(&errors, "never calls ps.mount"), "{errors:?}");
        let (errors, _) = run(&[("ui/a.js", "ps.mount(\"app.drawer\", el);\n")], Some(page("3d.sidebar", &["a.js"])));
        assert!(says(&errors, "export function mount(root, ps)"), "{errors:?}");
        let (errors, _) = run(&[("ui/a.js", "ps.mount(\"screen.view\", el);\n")], Some(page("app.drawer", &["a.js"])));
        assert!(says(&errors, "whose slot is \"app.drawer\""), "{errors:?}");
        let (errors, _) = run(&[("ui/a.js", "export const mount = () => {};\n")], Some(page("3d.rail", &["a.js"])));
        assert!(errors.is_empty(), "{errors:?}");
        let (errors, _) = run(&[("ui/a.js", "const a = 1;\n"), ("ui/b.js", "export const mount = () => {};\n")], Some(page("3d.rail", &["a.js", "b.js"])));
        assert!(says(&errors, "its first script"), "{errors:?}");
    }

    #[test]
    fn a_workbench_mount_needs_its_own_mount_function() {
        let bad = "ps.mount(\"screen.workbench\", el);\nps.mount(\"screen.workbench\", null, { screen: \"s\" });\n";
        let (errors, _) = run(&[("ui/a.js", bad)], Some(page("screen.workbench", &["a.js"])));
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(says(&errors, "opts.mount(wb)"), "{errors:?}");
        let good = "ps.mount(\"screen.workbench\", null, { screen: \"s\", async mount(wb) {} });\nps.mount(\"screen.workbench\", null, opts);\n";
        let (errors, _) = run(&[("ui/a.js", good)], Some(page("screen.workbench", &["a.js"])));
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn ui_arguments_of_the_wrong_kind_are_reported() {
        let code = "ps.ui.field('Size', 'text');\nps.ui.segmented('abc');\nps.ui.button({ a: 1 });\nps.ui.frame('Title', kid);\nps.ui.field('Size', ps.ui.select([]));\n";
        let (errors, warnings) = run(&[("ui/a.js", code)], None);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(says(&errors, "`options` is an array"), "{errors:?}");
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        assert!(says(&warnings, "`control` is an element, but this passes a string; build the control first"), "{warnings:?}");
    }

    #[test]
    fn a_page_calls_only_its_own_actions_with_a_route() {
        let code = "ps.call('t.own', {});\nps.call('other.act', {});\nps.runJob('Go', 't.quiet', {});\nps.pending.add({ key: 'k', action: 'x.y' });\nps.call(name);\n";
        let (errors, _) = run(&[("ui/a.js", code)], Some(page("app.drawer", &["a.js"])));
        assert_eq!(errors.iter().filter(|d| d["message"].as_str().unwrap().contains("isn't one of this plugin's actions")).count(), 2, "{errors:?}");
        assert!(says(&errors, "'t.quiet' has no `http` route"), "{errors:?}");
    }

    #[test]
    fn files_nothing_uses_are_warned_about() {
        let structure = Structure { pages: vec![PageFacts { id: "p".into(), slot: Some("app.drawer".into()), scripts: vec!["a.js".into()], styles: vec![] }],
            actions: vec![], library: false };
        let (_, warnings) = run(&[("ui/a.js", "ps.mount('app.drawer', el);\nimport('./c.js');\n"), ("ui/b.js", ""), ("ui/c.js", "")], Some(structure));
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0]["file"], "ui/b.js");
    }
}
