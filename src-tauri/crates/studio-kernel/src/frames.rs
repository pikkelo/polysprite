//! Sandboxed workbench UI frames, Host-pinned prefix-scoped CSP, and split kit scripts.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::errors::{KernelError, KernelResult};
use crate::project::is_link;

/// Kit scripts loaded into lightweight 2D/UI plugin frames (`kit = "core"`).
pub const KIT_SCRIPTS_CORE: &[&str] = &["js/ps_ui.js", "js/frame/ps_frame.js"];

/// Kit scripts loaded into 3D viewport plugin frames (`kit = "3d"`).
pub const KIT_SCRIPTS_3D: &[&str] = &[
    "vendor/three.min.js",
    "vendor/OrbitControls.js",
    "vendor/GLTFLoader.js",
    "js/viewer/kit.js",
    "js/stage3d.js",
    "js/ps_ui.js",
    "js/frame/ps_frame.js",
];

/// Strict sandbox CSP applied to raw served files and asset downloads.
pub const FILE_CSP: &str = "default-src 'none'; frame-ancestors 'none'; sandbox";

/// Frame kit variant requested by a declarative plugin page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameKit {
    Core,
    #[serde(rename = "3d")]
    ThreeD,
}

impl Default for FrameKit {
    fn default() -> Self {
        Self::Core
    }
}

impl FrameKit {
    pub fn parse(raw: &str) -> KernelResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "core" => Ok(Self::Core),
            "3d" => Ok(Self::ThreeD),
            other => Err(KernelError::bad_request(format!(
                "Unknown frame kit '{other}': expected 'core' or '3d'."
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::ThreeD => "3d",
        }
    }

    pub const fn scripts(self) -> &'static [&'static str] {
        match self {
            Self::Core => KIT_SCRIPTS_CORE,
            Self::ThreeD => KIT_SCRIPTS_3D,
        }
    }
}

/// Whether a page in `slot` extends a screen's page. Such a page is an ES module exporting
/// `mount(root, ps)`, which its host mounts. The other slots hold the body of a screen or drawer:
/// classic scripts that call `ps.mount`.
pub fn is_extension_slot(slot: Option<&str>) -> bool {
    !matches!(slot, Some("screen.workbench" | "screen.view" | "app.drawer"))
}

/// Declarative plugin UI page mounted under `/api/lite/ui/f/<token>/`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageDecl {
    pub id: String,
    pub owner: String,
    pub plugin: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drawer: Option<crate::plugins::manifest::ManifestDrawer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    #[serde(default)]
    pub kit: FrameKit,
    #[serde(default)]
    pub scripts: Vec<String>,
    #[serde(default)]
    pub styles: Vec<String>,
    /// Absolute directory on disk holding this plugin's `ui/` files.
    #[serde(skip)]
    pub ui_folder: PathBuf,
    /// The `ui/` folders of the libraries this plugin requires, by library name.
    #[serde(skip)]
    pub libraries: Vec<(String, PathBuf)>,
    #[serde(default)]
    pub enabled: bool,
}

impl PageDecl {
    /// The folder a page file is read from and its path there: `<library>/<file>` comes from the `ui/`
    /// folder of a library the plugin requires, so pages share code the way plugin modules do.
    pub fn locate<'a>(&'a self, rel: &'a str) -> (&'a Path, &'a str) {
        rel.split_once('/')
            .filter(|(_, rest)| !rest.is_empty())
            .and_then(|(first, rest)| {
                self.libraries.iter().find(|(name, _)| name == first).map(|(_, dir)| (dir.as_path(), rest))
            })
            .unwrap_or((self.ui_folder.as_path(), rel))
    }
}

/// Served asset payload with security headers ready for Axum response construction.
#[derive(Clone, Debug)]
pub struct FrameResponse {
    pub bytes: Vec<u8>,
    pub content_type: String,
    pub csp: String,
}

/// Build the prefix-scoped **`Host`-pinned CSP** for an embedded plugin frame.
///
/// Reads the actual request `Host` header (sanitized) so scripts load ONLY from this frame's
/// own opaque token prefix (`http://<host>/api/lite/ui/f/<tok>/`), preventing sibling frames
/// from importing each other's scripts and locking down network egress (`connect-src 'none'`).
pub fn build_frame_csp(raw_host: Option<&str>, token: &str) -> String {
    let host = sanitize_host(raw_host);
    let prefix = format!("http://{host}/api/lite/ui/f/{token}/");
    format!(
        "default-src 'none'; sandbox allow-scripts allow-pointer-lock; script-src {prefix} 'wasm-unsafe-eval'; style-src {prefix} 'unsafe-inline'; img-src {prefix} data: blob:; font-src {prefix} data:; connect-src 'none'; worker-src blob:; frame-src 'none'; child-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )
}

fn sanitize_host(raw: Option<&str>) -> String {
    let candidate = raw.unwrap_or("127.0.0.1").trim();
    let ok = !candidate.is_empty()
        && candidate.len() <= 128
        && candidate
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b':' | b'-' | b'[' | b']'));
    if ok {
        candidate.to_string()
    } else {
        "127.0.0.1".to_string()
    }
}

/// Constant-time byte comparison for opaque frame tokens.
pub fn ct_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn generate_opaque_token() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let mut seed = [0u8; 32];
    #[cfg(windows)]
    {
        use windows_sys::Win32::Security::Cryptography::{
            BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        };
        unsafe {
            let _ = BCryptGenRandom(
                std::ptr::null_mut(),
                seed.as_mut_ptr(),
                seed.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            );
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            use std::io::Read;
            let _ = f.read_exact(&mut seed);
        }
    }
    let mut h = Sha256::new();
    h.update(seed);
    h.update(SEQ.fetch_add(1, Ordering::SeqCst).to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    h.update(now.as_nanos().to_le_bytes());
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

struct FrameEntry {
    token: String,
    page: PageDecl,
}

/// Pages are keyed by `(owner, page id)`: two plugins may use the same page id without one taking
/// over the other's slot or token.
type PageKey = (String, String);

struct FrameInner {
    by_id: HashMap<PageKey, FrameEntry>,
    extra_mime: HashMap<String, String>,
}

fn page_key(page: &PageDecl) -> PageKey {
    (page.owner.clone(), page.id.clone())
}

/// Manages mounted plugin UI frames, workbench scripts, and kit assets.
pub struct FrameManager {
    ui_root: PathBuf,
    inner: RwLock<FrameInner>,
}

impl FrameManager {
    pub fn new(ui_root: PathBuf) -> Self {
        Self {
            ui_root,
            inner: RwLock::new(FrameInner {
                by_id: HashMap::new(),
                extra_mime: HashMap::new(),
            }),
        }
    }

    pub fn ui_root(&self) -> &Path {
        &self.ui_root
    }

    /// Register extra safe MIME mappings (e.g. from host config or plugins) without hardcoding domain names.
    pub fn register_mime(&self, ext_with_dot: &str, mime: &str) {
        let ext = ext_with_dot.trim().to_ascii_lowercase();
        if ext.starts_with('.') && !mime.trim().is_empty() {
            self.inner
                .write()
                .unwrap()
                .extra_mime
                .insert(ext, mime.trim().to_string());
        }
    }

    /// Mount a plugin UI page under a fresh random opaque session token (kept when the same owner
    /// registers the same page id again).
    pub fn register_page(&self, page: PageDecl) -> KernelResult<String> {
        check_page(&page)?;
        let key = page_key(&page);
        let mut guard = self.inner.write().unwrap();
        let token = guard
            .by_id
            .get(&key)
            .map(|e| e.token.clone())
            .unwrap_or_else(generate_opaque_token);
        guard.by_id.insert(
            key,
            FrameEntry {
                token: token.clone(),
                page,
            },
        );
        Ok(token)
    }

    pub fn set_owner_enabled(&self, owner: &str, enabled: bool) {
        let mut guard = self.inner.write().unwrap();
        for entry in guard.by_id.values_mut() {
            if entry.page.owner == owner {
                entry.page.enabled = enabled;
            }
        }
    }

    pub fn remove_owner(&self, owner: &str) {
        let mut guard = self.inner.write().unwrap();
        guard.by_id.retain(|_, e| e.page.owner != owner);
    }

    pub fn clear(&self) {
        let mut guard = self.inner.write().unwrap();
        guard.by_id.clear();
    }

    /// Atomically replace all registered pages (plugin reload): every page is checked first, and
    /// nothing changes unless all are valid. A page that stays (same owner and id) keeps its opaque
    /// token so open frames don't 404 while plugins reload.
    pub fn replace_all(&self, pages: Vec<PageDecl>) -> KernelResult<()> {
        let mut seen = std::collections::HashSet::new();
        for page in &pages {
            check_page(page)?;
            if !seen.insert(page_key(page)) {
                return Err(KernelError::bad_request(format!(
                    "Page '{}' of '{}' is declared twice.",
                    page.id, page.owner
                )));
            }
        }
        let mut guard = self.inner.write().unwrap();
        let mut next_by_id = HashMap::with_capacity(pages.len());
        for page in pages {
            let key = page_key(&page);
            let token = guard
                .by_id
                .get(&key)
                .map(|e| e.token.clone())
                .unwrap_or_else(generate_opaque_token);
            next_by_id.insert(key, FrameEntry { token, page });
        }
        guard.by_id = next_by_id;
        Ok(())
    }

    pub fn url_for(&self, owner: &str, page_id: &str) -> Option<String> {
        self.token_for(owner, page_id)
            .map(|tok| format!("/api/lite/ui/f/{tok}/index.html"))
    }

    pub fn token_for(&self, owner: &str, page_id: &str) -> Option<String> {
        self.inner
            .read()
            .unwrap()
            .by_id
            .get(&(owner.to_string(), page_id.to_string()))
            .map(|e| e.token.clone())
    }

    pub fn owns_frame_asset(&self, plugin: &str, token: &str, asset: &str) -> bool {
        if asset == "index.html"
            || asset.starts_with("kit/")
            || asset.starts_with("page/")
            || asset.starts_with("ext/")
        {
            return false;
        }
        self.inner.read().unwrap().by_id.values().any(|entry| {
            entry.page.enabled && entry.page.plugin == plugin && ct_eq(&entry.token, token)
        })
    }

    /// Render the `pages` array included in `GET /api/lite/ui/manifest`.
    pub(crate) fn steps_in_slots(&self, slots: &[Value], kind: &str) -> std::collections::HashSet<String> {
        self.inner.read().unwrap().by_id.values().filter_map(|entry| {
            let page = &entry.page;
            let slot = page.slot.as_deref()?;
            let applies = page.kinds.as_ref().is_none_or(|kinds| kinds.iter().any(|id| id == kind));
            (page.enabled && applies && slots.iter().any(|value| value.as_str() == Some(slot)))
                .then(|| page.step.clone()).flatten()
        }).collect()
    }

    pub fn manifest_pages(&self) -> Vec<Value> {
        let guard = self.inner.read().unwrap();
        let mut folders = HashMap::new();
        let mut entries: Vec<(&PageKey, &FrameEntry)> = guard.by_id.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        entries
            .into_iter()
            .map(|(_, e)| e)
            .filter(|e| e.page.enabled)
            .map(|e| {
                json!({
                    "id": e.page.id,
                    "owner": e.page.owner,
                    "plugin": e.page.plugin,
                    "title": e.page.title,
                    "slot": e.page.slot,
                    "screen": e.page.screen,
                    "step": e.page.step,
                    "tool": e.page.tool,
                    "drawer": e.page.drawer,
                    "kinds": e.page.kinds,
                    "kit": e.page.kit.as_str(),
                    "scripts": e.page.scripts,
                    "styles": e.page.styles,
                    "url": format!("/api/lite/ui/f/{}/index.html", e.token),
                    "rev": compute_page_rev(&e.page, &mut folders),
                })
            })
            .collect()
    }

    /// Serve a file from `/api/lite/ui/f/<tok>/<rel_path>` with Host-pinned CSP and strict checks.
    pub fn serve_frame_path(
        &self,
        token: &str,
        rel_path: &str,
        host_header: Option<&str>,
    ) -> KernelResult<FrameResponse> {
        let (matched_token, page, extra_mime) = {
            let guard = self.inner.read().unwrap();
            let mut found = None;
            for entry in guard.by_id.values() {
                if ct_eq(&entry.token, token) {
                    found = Some((entry.token.clone(), entry.page.clone()));
                }
            }
            let Some((tok, pg)) = found else {
                return Err(KernelError::not_found("Unknown frame."));
            };
            (tok, pg, guard.extra_mime.clone())
        };

        if !page.enabled {
            return Err(KernelError::unavailable("This plugin is currently disabled."));
        }

        let missing = || KernelError::not_found("Frame asset not found.");
        let clean_rel = validate_rel_asset_path(rel_path).map_err(|_| missing())?;

        // 1. Virtual `/kit/*` resources inside the frame origin.
        if let Some(kit_rel) = clean_rel.strip_prefix("kit/") {
            let bytes = self.read_kit_asset(page.kit, kit_rel)?;
            let ctype = mime_for_path(kit_rel, &extra_mime);
            return Ok(FrameResponse {
                bytes,
                content_type: ctype,
                csp: FILE_CSP.to_owned(),
            });
        }

        // 1b. Direct extension assets `/ext/<plugin>/<rel_path>` for enabled extensions targeting this host screen.
        if let Some(ext_rest) = clean_rel.strip_prefix("ext/") {
            let Some((ext_plugin, ext_rel)) = ext_rest.split_once('/') else {
                return Err(missing());
            };
            if ext_rel.is_empty()
                || ext_rel.starts_with("page/")
                || matches!(crate::storage::ext_of(ext_rel).as_str(), ".html" | ".htm")
            {
                return Err(missing());
            }
            let host_screen = page.screen.as_deref().ok_or_else(missing)?;
            if is_extension_slot(page.slot.as_deref()) {
                return Err(missing());
            }
            let prefix = format!("{host_screen}.");
            let ext_page = {
                let guard = self.inner.read().unwrap();
                guard
                    .by_id
                    .values()
                    .find(|e| {
                        e.page.enabled
                            && e.page.plugin == ext_plugin
                            && is_extension_slot(e.page.slot.as_deref())
                            && (e.page.screen.as_deref() == Some(host_screen)
                                || (e.page.screen.is_none()
                                    && (host_screen == "3d"
                                        || e.page
                                            .slot
                                            .as_deref()
                                            .is_some_and(|s| s.starts_with(&prefix)))))
                    })
                    .map(|e| e.page.clone())
            }
            .ok_or_else(missing)?;
            let (folder, ext_rel) = ext_page.locate(ext_rel);
            let abs = resolve_safe_child(folder, ext_rel)?;
            let bytes = fs::read(&abs).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    KernelError::not_found("Frame asset not found.")
                } else {
                    KernelError::from_io(&e, Some(&abs), None)
                }
            })?;
            let ctype = mime_for_path(ext_rel, &extra_mime);
            return Ok(FrameResponse {
                bytes,
                content_type: ctype,
                csp: FILE_CSP.to_owned(),
            });
        }

        // 2. Generated bootstrap for the page bound to this token.
        if clean_rel == "index.html" || clean_rel == format!("page/{}.html", page.id) {
            let icons = self.shell_icons()?;
            let html = render_frame_bootstrap_html(&page, &matched_token, &icons);
            return Ok(FrameResponse {
                bytes: html.into_bytes(),
                content_type: "text/html; charset=utf-8".to_string(),
                csp: build_frame_csp(host_header, &matched_token),
            });
        }

        // 3. Static assets may not open another page document.
        if clean_rel.starts_with("page/") || matches!(crate::storage::ext_of(&clean_rel).as_str(), ".html" | ".htm") {
            return Err(missing());
        }
        let (folder, rel) = page.locate(&clean_rel);
        let abs = resolve_safe_child(folder, rel)?;
        let bytes = fs::read(&abs).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                KernelError::not_found("Frame asset not found.")
            } else {
                KernelError::from_io(&e, Some(&abs), None)
            }
        })?;
        let ctype = mime_for_path(&clean_rel, &extra_mime);
        Ok(FrameResponse {
            bytes,
            content_type: ctype,
            csp: FILE_CSP.to_owned(),
        })
    }

    /// Whether a page's script or style file is there to serve: `kit/...` files come from the shell,
    /// the rest from the plugin's `ui/` folder.
    pub(crate) fn page_file_exists(&self, page: &PageDecl, file: &str) -> bool {
        match file.strip_prefix("kit/") {
            Some(kit_rel) => self.read_kit_asset(page.kit, kit_rel).is_ok(),
            None => {
                let (folder, rel) = page.locate(file);
                folder.join(rel).is_file()
            }
        }
    }

    fn read_kit_asset(&self, kit: FrameKit, kit_rel: &str) -> KernelResult<Vec<u8>> {
        if kit_rel == "icons.svg" {
            let icons = self.shell_icons()?;
            return Ok(if icons.is_empty() {
                b"<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_vec()
            } else {
                icons.into_bytes()
            });
        }

        let shared_css = matches!(
            kit_rel,
            "css/style.css" | "css/theme.css" | "css/mirror_center.css" | "css/view_controls.css"
        );
        let font = kit_rel.strip_prefix("vendor/fonts/").is_some_and(|name| {
            !name.contains('/') && (name == "fonts.css" || name.ends_with(".woff2"))
        });
        let sprite = kit_rel.strip_prefix("vendor/ui/sprite-workshop/").is_some_and(|name| {
            !name.contains('/') && name.ends_with(".png")
        });
        let brand = matches!(kit_rel, "vendor/brand/symbol.svg" | "vendor/brand/wordmark.svg");
        let allowed = kit.scripts().contains(&kit_rel) || kit_rel == "css/frame.css" || shared_css || font || sprite || brand;
        if !allowed {
            return Err(KernelError::not_found(format!(
                "Kit resource '{kit_rel}' is not available for kit '{}'.",
                kit.as_str()
            )));
        }
        let abs = resolve_safe_child(&self.ui_root, kit_rel)?;
        let bytes = fs::read(&abs).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                KernelError::not_found(format!("Kit resource '{kit_rel}' not found."))
            } else {
                KernelError::from_io(&e, Some(&abs), None)
            }
        })?;
        if shared_css {
            let css = String::from_utf8(bytes).map_err(|_| KernelError::internal("Invalid shared stylesheet encoding."))?;
            return Ok(css.replace("url(\"/static/", "url(\"../").into_bytes());
        }
        Ok(bytes)
    }

    fn shell_icons(&self) -> KernelResult<String> {
        let index = self.ui_root.join("index.html");
        let html = match fs::read_to_string(&index) {
            Ok(html) => html,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
            Err(e) => return Err(KernelError::from_io(&e, Some(&index), None)),
        };
        let Some((_, after_marker)) = html.split_once("<!-- Pixel tool icons:") else {
            return Ok(String::new());
        };
        let Some((_, after_comment)) = after_marker.split_once("-->") else {
            return Ok(String::new());
        };
        let Some(sprite) = after_comment.trim_start().strip_prefix("<svg ") else {
            return Ok(String::new());
        };
        let Some((svg, _)) = sprite.split_once("</svg>") else {
            return Ok(String::new());
        };
        Ok(format!("<svg {svg}</svg>"))
    }
}

/// A page's id and its script/style paths are checked before it is mounted.
fn check_page(page: &PageDecl) -> KernelResult<()> {
    if page.id.trim().is_empty() {
        return Err(KernelError::bad_request("Page id cannot be empty."));
    }
    for s in page.scripts.iter().chain(page.styles.iter()) {
        validate_rel_asset_path(s)?;
    }
    Ok(())
}

/// Validate a relative frame asset path: reject traversal, `//`, backslashes, dotfiles, control bytes.
pub fn validate_rel_asset_path(raw: &str) -> KernelResult<String> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.contains("//")
        || raw.contains('\\')
        || raw.contains('\0')
        || raw.chars().any(|c| (c as u32) < 0x20)
    {
        return Err(KernelError::bad_request("Invalid frame asset path."));
    }
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.') {
            return Err(KernelError::bad_request(
                "Frame asset path cannot contain '..', empty, or hidden segments.",
            ));
        }
    }
    Ok(raw.to_string())
}

fn resolve_safe_child(root: &Path, clean_rel: &str) -> KernelResult<PathBuf> {
    if !root.exists() {
        return Err(KernelError::not_found("Asset folder not found."));
    }
    if is_link(root) {
        return Err(KernelError::forbidden("Asset folder cannot be a link."));
    }
    let canon_root =
        fs::canonicalize(root).map_err(|e| KernelError::from_io(&e, Some(root), None))?;
    let mut cur = root.to_path_buf();
    for seg in clean_rel.split('/') {
        cur.push(seg);
        if is_link(&cur) {
            return Err(KernelError::forbidden(
                "Refused to serve linked file inside frame.",
            ));
        }
    }
    let canon = fs::canonicalize(&cur).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            KernelError::not_found("Asset file not found.")
        } else {
            KernelError::from_io(&e, Some(&cur), None)
        }
    })?;
    if !canon.starts_with(&canon_root) || !canon.is_file() {
        return Err(KernelError::forbidden("Asset escapes its root directory."));
    }
    Ok(canon)
}

fn render_frame_bootstrap_html(page: &PageDecl, token: &str, icons: &str) -> String {
    let base = format!("/api/lite/ui/f/{token}/");
    let mut head = String::new();
    let escaped_title = escape_html(&page.title);
    head.push_str(&format!("<title>{escaped_title}</title>"));
    head.push_str(&format!(
        "<link rel=\"stylesheet\" href=\"{base}kit/css/frame.css\">"
    ));
    for css in &page.styles {
        head.push_str(&format!(
            "<link rel=\"stylesheet\" href=\"{base}{}\">",
            escape_html(css)
        ));
    }

    let mut scripts = String::new();
    for ks in page.kit.scripts() {
        scripts.push_str(&format!(
            "<script crossorigin=\"anonymous\" src=\"{base}kit/{}\"></script>",
            escape_html(ks)
        ));
    }
    // `ps_frame.js` mounts a page whose scripts are modules.
    let module = if is_extension_slot(page.slot.as_deref()) { "type=\"module\" " } else { "" };
    for ps in &page.scripts {
        scripts.push_str(&format!(
            "<script {module}crossorigin=\"anonymous\" src=\"{base}{}\"></script>",
            escape_html(ps)
        ));
    }

    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n{head}\n</head>\n<body>\n{icons}\n<div id=\"app\"></div>\n{scripts}\n</body>\n</html>\n"
    )
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn hash_ui_files(dir: &Path, h: &mut Sha256) {
    if is_link(dir) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_cached_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        h.update(name.as_encoded_bytes());
        if meta.is_dir() {
            h.update(b"/");
            hash_ui_files(&entry.path(), h);
            h.update(b"..");
        } else if meta.is_file() {
            h.update(meta.len().to_le_bytes());
            if let Ok(mt) = meta.modified() {
                h.update(mt.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos().to_le_bytes());
            }
        }
    }
}

fn compute_page_rev(page: &PageDecl, folders: &mut HashMap<PathBuf, sha2::digest::Output<Sha256>>) -> String {
    let mut h = Sha256::new();
    h.update(page.id.as_bytes());
    h.update(page.kit.as_str().as_bytes());
    if let Some(drawer) = &page.drawer {
        h.update(serde_json::to_vec(drawer).expect("serializable drawer declaration"));
    }
    for rel in page.scripts.iter().chain(page.styles.iter()) {
        h.update(rel.as_bytes());
    }
    for folder in std::iter::once(&page.ui_folder).chain(page.libraries.iter().map(|(_, dir)| dir)) {
        let digest = folders.entry(folder.clone()).or_insert_with(|| {
            let mut files = Sha256::new();
            hash_ui_files(folder, &mut files);
            files.finalize()
        });
        h.update(*digest);
    }
    let digest = h.finalize();
    format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    )
}

fn mime_for_path(path: &str, extra: &HashMap<String, String>) -> String {
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_default();
    if let Some(m) = extra.get(&ext) {
        return m.clone();
    }
    match ext.as_str() {
        ".html" | ".htm" => "text/html; charset=utf-8",
        ".js" | ".mjs" => "text/javascript; charset=utf-8",
        ".css" => "text/css",
        ".json" => "application/json; charset=utf-8",
        ".svg" => "image/svg+xml",
        ".png" => "image/png",
        ".jpg" | ".jpeg" => "image/jpeg",
        ".webp" => "image/webp",
        ".gif" => "image/gif",
        ".woff2" => "font/woff2",
        ".woff" => "font/woff",
        ".ttf" => "font/ttf",
        ".otf" => "font/otf",
        ".wasm" => "application/wasm",
        ".txt" | ".md" | ".gpl" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_pinned_frame_csp_scopes_scripts_to_token() {
        let csp = build_frame_csp(Some("127.0.0.1:43210"), "abc123");
        assert!(csp.contains("script-src http://127.0.0.1:43210/api/lite/ui/f/abc123/ 'wasm-unsafe-eval'"));
        assert!(csp.contains("connect-src 'none'"));
        assert!(csp.contains("default-src 'none'"));
        // A stylesheet's `@import` loads only through style-src: this frame's own prefix, never another
        // origin or a sibling frame's token.
        let style_src: Vec<&str> = csp
            .split(';')
            .map(str::trim)
            .find_map(|d| d.strip_prefix("style-src "))
            .unwrap()
            .split_whitespace()
            .collect();
        assert_eq!(style_src, ["http://127.0.0.1:43210/api/lite/ui/f/abc123/", "'unsafe-inline'"]);
    }

    fn page(owner: &str, id: &str, slot: &str, ui: &Path) -> PageDecl {
        PageDecl {
            id: id.into(),
            owner: format!("plugin:{owner}"),
            plugin: owner.into(),
            title: id.into(),
            slot: Some(slot.into()),
            screen: None,
            step: None,
            tool: None,
            drawer: None,
            kinds: None,
            kit: FrameKit::Core,
            scripts: vec![],
            styles: vec![],
            ui_folder: ui.to_path_buf(),
            libraries: Vec::new(),
            enabled: true,
        }
    }

    #[test]
    fn page_ids_are_namespaced_by_owner() {
        let ui = std::env::temp_dir().join("ps_empty_ui");
        let fm = FrameManager::new(ui.clone());
        let tok_a = fm.register_page(page("alpha", "panel", "a.slot", &ui)).unwrap();
        let tok_b = fm.register_page(page("beta", "panel", "b.slot", &ui)).unwrap();
        assert_ne!(tok_a, tok_b, "a later plugin took over another's page token");
        assert_eq!(fm.token_for("plugin:alpha", "panel").as_deref(), Some(tok_a.as_str()));
        assert_eq!(fm.token_for("plugin:beta", "panel").as_deref(), Some(tok_b.as_str()));
        let pages = fm.manifest_pages();
        assert_eq!(pages.len(), 2);
        let slots: Vec<&str> = pages.iter().map(|p| p["slot"].as_str().unwrap()).collect();
        assert_eq!(slots, vec!["a.slot", "b.slot"]);
        // Re-registering the same owner's page keeps its token.
        assert_eq!(fm.register_page(page("alpha", "panel", "a.slot", &ui)).unwrap(), tok_a);
    }

    #[test]
    fn replace_all_is_atomic_and_keeps_tokens() {
        let ui = std::env::temp_dir().join("ps_empty_ui");
        let fm = FrameManager::new(ui.clone());
        let tok = fm.register_page(page("alpha", "panel", "a.slot", &ui)).unwrap();

        // An invalid page anywhere changes nothing.
        let mut bad = page("beta", "card", "b.slot", &ui);
        bad.scripts = vec!["../evil.js".into()];
        assert!(fm
            .replace_all(vec![page("alpha", "panel", "a.slot", &ui), bad])
            .is_err());
        // A duplicate (owner, id) is refused too.
        assert!(fm
            .replace_all(vec![
                page("alpha", "panel", "a.slot", &ui),
                page("alpha", "panel", "x.slot", &ui),
            ])
            .is_err());
        assert_eq!(fm.token_for("plugin:alpha", "panel").as_deref(), Some(tok.as_str()));
        assert_eq!(fm.manifest_pages().len(), 1);

        // A valid swap keeps the surviving page's token, adds and drops pages.
        fm.replace_all(vec![
            page("alpha", "panel", "a.slot", &ui),
            page("beta", "card", "b.slot", &ui),
        ])
        .unwrap();
        assert_eq!(fm.token_for("plugin:alpha", "panel").as_deref(), Some(tok.as_str()));
        assert!(fm.token_for("plugin:beta", "card").is_some());

        fm.replace_all(vec![]).unwrap();
        assert!(fm.manifest_pages().is_empty());
    }

    #[test]
    fn page_revision_tracks_imported_modules() {
        let ui = std::env::temp_dir().join(format!("ps_frame_rev_{}", std::process::id()));
        fs::create_dir_all(ui.join("lib")).unwrap();
        fs::write(ui.join("main.js"), "import './lib/view.js';").unwrap();
        let module = ui.join("lib/view.js");
        fs::write(&module, "").unwrap();
        let fm = FrameManager::new(ui.clone());
        let mut panel = page("alpha", "panel", "a.slot", &ui);
        panel.scripts.push("main.js".into());
        fm.register_page(panel).unwrap();
        let rev = || fm.manifest_pages()[0]["rev"].clone();
        let before = rev();
        assert_eq!(before, rev());
        fs::write(module, "export default true;").unwrap();
        assert_ne!(before, rev());
        fs::remove_dir_all(ui).unwrap();
    }

    #[test]
    fn pages_load_files_from_the_libraries_their_plugin_requires() {
        let root = std::env::temp_dir().join(format!("ps_frames_libs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (own, lib) = (root.join("own_ui"), root.join("lib_ui"));
        fs::create_dir_all(&own).unwrap();
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("panel.js"), "// shared panel").unwrap();
        let fm = FrameManager::new(root.join("ui"));
        let mut user = page("user", "user.panel", "panel", &own);
        user.libraries = vec![("shared".into(), lib)];
        let user_token = fm.register_page(user).unwrap();
        let other_token = fm.register_page(page("other", "other.panel", "panel", &own)).unwrap();

        let served = fm.serve_frame_path(&user_token, "shared/panel.js", None).unwrap();
        assert_eq!(served.bytes, b"// shared panel");
        assert!(fm.serve_frame_path(&other_token, "shared/panel.js", None).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_traversal_and_dotfiles() {
        assert!(validate_rel_asset_path("../secret.js").is_err());
        assert!(validate_rel_asset_path("a//b.js").is_err());
        assert!(validate_rel_asset_path(".env").is_err());
        assert!(validate_rel_asset_path("sub/.hidden").is_err());
    }

    #[test]
    fn serves_core_vs_3d_kit_and_direct_extensions() {
        let root = std::env::temp_dir().join(format!("ps_frames_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let ui_dir = root.join("ui");
        let plugin_ui = root.join("plug_ui");
        fs::create_dir_all(ui_dir.join("js").join("frame")).unwrap();
        fs::create_dir_all(ui_dir.join("vendor")).unwrap();
        fs::create_dir_all(ui_dir.join("vendor/fonts")).unwrap();
        fs::create_dir_all(ui_dir.join("vendor/ui/sprite-workshop")).unwrap();
        fs::create_dir_all(ui_dir.join("css")).unwrap();
        fs::create_dir_all(&plugin_ui).unwrap();
        fs::write(ui_dir.join("js").join("ps_ui.js"), "// ps_ui").unwrap();
        fs::write(ui_dir.join("js").join("frame").join("ps_frame.js"), "// ps_frame").unwrap();
        fs::write(ui_dir.join("vendor").join("three.min.js"), "// three").unwrap();
        fs::write(ui_dir.join("index.html"),
            r##"<!-- Pixel tool icons: shared --><svg xmlns="http://www.w3.org/2000/svg"><symbol id="demo"/></svg><main></main>"##,
        ).unwrap();
        fs::write(ui_dir.join("vendor/fonts/test.woff2"), "font").unwrap();
        fs::write(ui_dir.join("vendor/ui/sprite-workshop/panel.png"), "sprite").unwrap();
        fs::write(ui_dir.join("vendor/private.js"), "private").unwrap();
        fs::write(ui_dir.join("css/theme.css"),
            r#"a { background: url("/static/vendor/ui/sprite-workshop/panel.png"); }"#,
        ).unwrap();
        fs::write(plugin_ui.join("app.js"), "// app").unwrap();

        let fm = FrameManager::new(ui_dir);
        let tok = fm
            .register_page(PageDecl {
                id: "demo.panel".into(),
                owner: "plugin:demo".into(),
                plugin: "demo".into(),
                title: "Demo".into(),
                slot: Some("panel".into()),
                screen: None,
                step: None,
                tool: None,
                drawer: None,
                kinds: Some(vec!["demo_kind".into()]),
                kit: FrameKit::Core,
                scripts: vec!["app.js".into()],
                styles: vec!["kit/css/theme.css".into()],
                ui_folder: plugin_ui,
                libraries: Vec::new(),
                enabled: true,
            })
            .unwrap();

        let idx = fm
            .serve_frame_path(&tok, "index.html", Some("127.0.0.1:9123"))
            .unwrap();
        let html = String::from_utf8(idx.bytes).unwrap();
        assert!(html.contains("kit/js/frame/ps_frame.js"));
        assert!(html.contains("kit/css/theme.css"));
        assert!(html.contains(r#"<symbol id="demo"/>"#));
        assert!(!html.contains("<main>"));
        assert!(!html.contains("three.min.js"));
        assert!(idx.csp.contains("http://127.0.0.1:9123/api/lite/ui/f/"));
        assert!(idx.csp.contains("connect-src 'none'"));
        let css = fm.serve_frame_path(&tok, "kit/css/theme.css", None).unwrap();
        assert!(String::from_utf8(css.bytes).unwrap().contains(r#"url("../vendor/ui/sprite-workshop/panel.png")"#));
        assert_eq!(fm.serve_frame_path(&tok, "kit/vendor/fonts/test.woff2", None).unwrap().bytes, b"font");
        assert_eq!(fm.serve_frame_path(&tok, "kit/vendor/ui/sprite-workshop/panel.png", None).unwrap().bytes, b"sprite");
        assert!(fm.serve_frame_path(&tok, "kit/vendor/private.js", None).is_err());

        // Core kit refuses 3D vendor script.
        assert!(fm
            .serve_frame_path(&tok, "kit/vendor/three.min.js", None)
            .is_err());

        // Direct extension assets under `/ext/<plugin>/...` for a host screen.
        let ext_ui = root.join("ext_ui");
        fs::create_dir_all(&ext_ui).unwrap();
        fs::write(ext_ui.join("card.js"), "export function mount() {}").unwrap();
        fs::write(ext_ui.join("secret.html"), "<html></html>").unwrap();
        let host_tok = fm
            .register_page(PageDecl {
                id: "host.bench".into(),
                owner: "plugin:host".into(),
                plugin: "host".into(),
                title: "Host".into(),
                slot: Some("screen.workbench".into()),
                screen: Some("3d".into()),
                step: None,
                tool: None,
                drawer: None,
                kinds: None,
                kit: FrameKit::ThreeD,
                scripts: vec!["app.js".into()],
                styles: vec![],
                ui_folder: root.join("plugin_ui"),
                libraries: Vec::new(),
                enabled: true,
            })
            .unwrap();
        fm.register_page(PageDecl {
            id: "ext.card".into(),
            owner: "plugin:ext".into(),
            plugin: "ext".into(),
            title: "Ext".into(),
            slot: Some("step.body".into()),
            screen: None,
            step: Some("animate".into()),
            tool: None,
            drawer: None,
            kinds: None,
            kit: FrameKit::Core,
            scripts: vec!["card.js".into()],
            styles: vec![],
            ui_folder: ext_ui,
            libraries: Vec::new(),
            enabled: true,
        })
        .unwrap();
        let ext_js = fm.serve_frame_path(&host_tok, "ext/ext/card.js", None).unwrap();
        assert_eq!(ext_js.bytes, b"export function mount() {}");
        assert!(fm.serve_frame_path(&host_tok, "ext/ext/secret.html", None).is_err());
        assert!(fm.serve_frame_path(&host_tok, "ext/ext/../plugin_ui/app.js", None).is_err());
        assert!(fm.serve_frame_path(&tok, "ext/ext/card.js", None).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
