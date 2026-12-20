//! Loopback origin guard and Content-Security-Policy middleware, including the rule for sandboxed plugin frames.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use axum::http::{HeaderMap, HeaderValue, Method};
use base64::Engine as _;
use sha2::{Digest, Sha256};

const CSP_PAGES: [&str; 2] = ["index.html", "boot.html"];

/// Everything a sandboxed plugin frame loads (frame documents, the kit, plugin page files) is
/// served under this prefix.
pub const FRAME_PREFIX: &str = "/api/lite/ui/f/";

fn header_lc(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default()
}

/// A frame document: `<FRAME_PREFIX><token>/page/...` or `<FRAME_PREFIX><token>/index.html`.
/// Kit and arbitrary plugin files never load as frame documents.
fn is_frame_document(path: &str) -> bool {
    if path.contains("//") {
        return false;
    }
    let Some(rest) = path.strip_prefix(FRAME_PREFIX) else {
        return false;
    };
    match rest.split_once('/') {
        Some((token, tail)) => {
            !token.is_empty() && (tail == "index.html" || (tail.starts_with("page/") && tail.len() > 5))
        }
        None => false,
    }
}

/// A sandboxed frame (opaque origin) loading a script, style, image or font under the frame prefix.
fn is_frame_subresource(method: &Method, path: &str, headers: &HeaderMap) -> bool {
    if path.contains("//") || !path.starts_with(FRAME_PREFIX) || !matches!(*method, Method::GET | Method::HEAD) {
        return false;
    }
    let origin_ok = match headers.get("origin") {
        None => true,
        Some(v) => v.to_str().map(|s| s.trim().eq_ignore_ascii_case("null")).unwrap_or(false),
    };
    origin_ok
        && matches!(header_lc(headers, "sec-fetch-site").as_str(), "cross-site" | "same-origin")
        && matches!(header_lc(headers, "sec-fetch-mode").as_str(), "no-cors" | "cors")
        && matches!(
            header_lc(headers, "sec-fetch-dest").as_str(),
            "script" | "style" | "image" | "font"
        )
}

pub fn block_reason(
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    port: u16,
) -> Option<&'static str> {
    let host = header_lc(headers, "host");
    if host.is_empty() {
        return Some("missing Host header");
    }
    let ok_host = host == format!("127.0.0.1:{}", port)
        || host == format!("localhost:{}", port)
        || host == format!("[::1]:{}", port)
        || (port == 80 && matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]"));
    if !ok_host {
        return Some("unexpected Host header");
    }
    if path.contains("//") {
        return Some("invalid path");
    }

    if is_frame_subresource(method, path, headers) {
        return None;
    }

    if let Some(origin_val) = headers.get("origin") {
        let origin = origin_val
            .to_str()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let authority = if port == 80 { host.trim_end_matches(":80") } else { &host };
        let origin = if port == 80 { origin.trim_end_matches(":80") } else { &origin };
        if origin != format!("http://{authority}") {
            return Some("cross-origin request");
        }
    }

    // The studio frames no pages of its own: only frame documents may load in a frame. This stops a
    // sandboxed frame from navigating itself to `/api/...` and triggering a GET handler, or opening a kit or
    // plugin file as a document.
    let in_frame = matches!(header_lc(headers, "sec-fetch-dest").as_str(), "iframe" | "frame");
    if in_frame && !is_frame_document(path) {
        return Some("frame navigation");
    }

    // From another site, only a top-level visit to the studio page, or a sandboxed frame (opaque origin, so
    // "cross-site") opening a frame document.
    if matches!(header_lc(headers, "sec-fetch-site").as_str(), "cross-site" | "same-site") {
        let safe = matches!(*method, Method::GET | Method::HEAD);
        if !(safe && header_lc(headers, "sec-fetch-mode") == "navigate" && (in_frame || matches!(path, "/" | "/lite"))) {
            return Some("cross-site request");
        }
    }
    None
}

/// Extract `'sha256-...'` hashes of inline `<script>` blocks (ignoring `<script src=...>`).
fn inline_script_hashes(html: &str) -> Vec<String> {
    let norm = html.replace("\r\n", "\n").replace('\r', "\n");
    let low = norm.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = low[pos..].find("<script") {
        let start = pos + rel;
        let after = start + 7;
        // Require word boundary after `<script`
        if let Some(ch) = low.as_bytes().get(after) {
            if ch.is_ascii_alphanumeric() || *ch == b'_' || *ch == b'-' {
                pos = after;
                continue;
            }
        }
        let Some(gt_rel) = low[after..].find('>') else {
            break;
        };
        let attrs = &low[after..after + gt_rel];
        let body_start = after + gt_rel + 1;
        let Some(end_rel) = low[body_start..].find("</script") else {
            break;
        };
        let body = &norm[body_start..body_start + end_rel];
        pos = body_start + end_rel + 8;

        // Skip external scripts (`src=`)
        let has_src = attrs
            .split(|c: char| c.is_ascii_whitespace() || c == '/' || c == '>')
            .any(|tok| tok.starts_with("src=") || tok == "src");
        if has_src {
            continue;
        }
        let digest = Sha256::digest(body.as_bytes());
        let b64 = base64::engine::general_purpose::STANDARD.encode(digest);
        out.push(format!("'sha256-{}'", b64));
    }
    out
}

type PageStamp = Option<(SystemTime, u64)>;

fn page_stamp(path: &Path) -> PageStamp {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?;
    Some((mtime, meta.len()))
}

fn page_stamps(ui_dir: &Path) -> [PageStamp; 2] {
    [
        page_stamp(&ui_dir.join(CSP_PAGES[0])),
        page_stamp(&ui_dir.join(CSP_PAGES[1])),
    ]
}

fn compute_csp_for_ui(ui_dir: &Path) -> String {
    let mut hashes = BTreeSet::new();
    for page in CSP_PAGES {
        if let Ok(html) = fs::read_to_string(ui_dir.join(page)) {
            for h in inline_script_hashes(&html) {
                hashes.insert(h);
            }
        }
    }
    let hash_str: String = hashes.into_iter().collect::<Vec<_>>().join(" ");
    let script_src = if hash_str.is_empty() {
        "script-src 'self'".to_string()
    } else {
        format!("script-src 'self' {}", hash_str)
    };
    [
        "default-src 'self'",
        &script_src,
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self' data: blob: ipc: http://ipc.localhost",
        "media-src 'self' data: blob:",
        "worker-src 'self' blob:",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
    .join("; ")
}

#[derive(Default)]
pub struct CspCache {
    entries: Mutex<HashMap<PathBuf, ([PageStamp; 2], HeaderValue)>>,
}

impl CspCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the cached CSP header for `ui_dir`, recomputing only when `index.html` or
    /// `boot.html` mtime (or file length) changes.
    pub fn header_for(&self, ui_dir: &Path) -> Option<HeaderValue> {
        let stamps = page_stamps(ui_dir);
        {
            let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((cached, hv)) = guard.get(ui_dir) {
                if *cached == stamps {
                    return Some(hv.clone());
                }
            }
        }
        let csp = compute_csp_for_ui(ui_dir);
        let hv = HeaderValue::from_str(&csp).ok()?;
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(ui_dir.to_path_buf(), (stamps, hv.clone()));
        Some(hv)
    }
}

static UI_CSP_CACHE: OnceLock<CspCache> = OnceLock::new();

pub fn cached_csp_header_for_ui(ui_dir: &Path) -> Option<HeaderValue> {
    UI_CSP_CACHE.get_or_init(CspCache::new).header_for(ui_dir)
}

pub fn build_csp_for_ui(ui_dir: &Path) -> String {
    cached_csp_header_for_ui(ui_dir)
        .and_then(|hv| hv.to_str().ok().map(str::to_string))
        .unwrap_or_else(|| compute_csp_for_ui(ui_dir))
}

/// BUGBASH-S6: Reject UNC shares (`\\server\share`, `//server/share`) and Win32 device /
/// extended paths (`\\?\...`, `\\.\...`). Reading or writing one reaches another machine
/// (potentially leaking Windows credentials over SMB), so paths passed by agents must be local.
pub fn is_network_or_device_path(path: &str) -> bool {
    let p = path.trim().trim_matches('"');
    if p.len() >= 2 {
        let b = p.as_bytes();
        let is_sep = |c: u8| c == b'\\' || c == b'/';
        if is_sep(b[0]) && is_sep(b[1]) {
            return true;
        }
    }
    // Also reject embedded NUL or resolved paths starting with UNC prefix.
    if p.contains('\0') {
        return true;
    }
    if let Ok(cwd) = std::env::current_dir() {
        let joined = if Path::new(p).is_absolute() {
            Path::new(p).to_path_buf()
        } else {
            cwd.join(p)
        };
        let s = joined.to_string_lossy();
        if s.starts_with("\\\\") || s.starts_with("//") {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    const PORT: u16 = 7999;

    // Header sets copied from the frame spike's request logs (Edge 158, same engine as WebView2).
    fn hdrs(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert("host", format!("127.0.0.1:{}", PORT).parse().unwrap());
        for (k, v) in pairs {
            h.insert(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                v.parse().unwrap(),
            );
        }
        h
    }

    fn check(method: Method, path: &str, pairs: &[(&str, &str)]) -> Option<&'static str> {
        block_reason(&method, path, &hdrs(pairs), PORT)
    }

    const FRAME: &str = "/api/lite/ui/f/tok123/";

    #[test]
    fn frame_scripts_styles_images_and_fonts_load_under_the_prefix() {
        for dest in ["script", "style", "image"] {
            let h = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", dest)];
            assert_eq!(check(Method::GET, &format!("{FRAME}kit/a"), &h), None, "{dest}");
            assert_eq!(check(Method::HEAD, &format!("{FRAME}kit/a"), &h), None, "{dest}");
        }
        // Module scripts and fonts are fetched in CORS mode with `Origin: null`.
        for dest in ["script", "font"] {
            let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", dest)];
            assert_eq!(check(Method::GET, &format!("{FRAME}mod.js"), &h), None, "{dest}");
        }
        let h = [("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", "style")];
        assert_eq!(check(Method::GET, &format!("{FRAME}frame.css"), &h), None);
    }

    #[test]
    fn frame_documents_load_in_frames() {
        // The studio page creating the frame.
        let h = [("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "iframe")];
        assert_eq!(check(Method::GET, &format!("{FRAME}page/doc.html"), &h), None);
        // A frame navigating itself to another frame document (the host tears it down).
        let h = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "iframe")];
        assert_eq!(check(Method::GET, &format!("{FRAME}page/other.html"), &h), None);
    }

    #[test]
    fn kit_and_plugin_files_never_load_as_frame_documents() {
        for site in ["cross-site", "same-origin"] {
            for dest in ["iframe", "frame"] {
                let h = [("sec-fetch-site", site), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", dest)];
                for rest in ["kit/js/frame/ps_frame.js", "p/probe/ui/card.js", "doc.html", "page/", "pagex/a.html"] {
                    let path = format!("{FRAME}{rest}");
                    assert_eq!(check(Method::GET, &path, &h), Some("frame navigation"), "{site} {dest} {path}");
                }
                // no token: the page folder must sit under one (double-slash is rejected upfront)
                assert_eq!(check(Method::GET, "/api/lite/ui/f//page/a.html", &h), Some("invalid path"));
                assert!(!is_frame_document("/api/lite/ui/f//page/a.html"));
                assert_eq!(check(Method::GET, "/api/lite/ui/f/page/a.html", &h), Some("frame navigation"));
            }
        }
    }

    #[test]
    fn frames_cannot_reach_the_api() {
        // Cross-site POST under the prefix.
        let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")];
        assert_eq!(check(Method::POST, &format!("{FRAME}x"), &h), Some("cross-origin request"));
        let h = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", "script")];
        assert_eq!(check(Method::POST, &format!("{FRAME}x"), &h), Some("cross-site request"));
        // A fetch under the prefix (dest empty, mode cors).
        let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")];
        assert_eq!(check(Method::GET, &format!("{FRAME}doc.html"), &h), Some("cross-origin request"));
        // Navigate mode is no subresource load; same-site and websocket requests don't qualify.
        let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "script")];
        assert!(check(Method::GET, &format!("{FRAME}a.js"), &h).is_some());
        let h = [("origin", "null"), ("sec-fetch-site", "same-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "script")];
        assert!(check(Method::GET, &format!("{FRAME}a.js"), &h).is_some());
        let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "websocket"), ("sec-fetch-dest", "websocket")];
        assert!(check(Method::GET, &format!("{FRAME}a"), &h).is_some());
        // `Origin: null` on an API or static path.
        let h = [("origin", "null"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "script")];
        assert_eq!(check(Method::GET, "/api/lite/state", &h), Some("cross-origin request"));
        assert_eq!(check(Method::GET, "/static/vendor/fonts/a.woff2", &h), Some("cross-origin request"));
        // A cross-site script load outside the prefix.
        let h = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", "script")];
        assert_eq!(check(Method::GET, "/api/lite/state", &h), Some("cross-site request"));
        assert_eq!(check(Method::GET, "/static/js/app.js", &h), Some("cross-site request"));
        // A real foreign origin, even under the prefix.
        let h = [("origin", "http://evil.example"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "font")];
        assert_eq!(check(Method::GET, &format!("{FRAME}f.woff2"), &h), Some("cross-origin request"));
        // The Host check still applies under the prefix.
        let mut bad = hdrs(&[("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", "script")]);
        bad.insert("host", "evil.example".parse().unwrap());
        assert_eq!(block_reason(&Method::GET, &format!("{FRAME}a.js"), &bad, PORT), Some("unexpected Host header"));
    }

    #[test]
    fn frame_navigation_outside_the_prefix_is_refused() {
        for site in ["cross-site", "same-origin"] {
            for dest in ["iframe", "frame"] {
                let h = [("sec-fetch-site", site), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", dest)];
                for path in ["/api/health", "/api/lite/state", "/", "/static/js/app.js"] {
                    assert_eq!(check(Method::GET, path, &h), Some("frame navigation"), "{site} {dest} {path}");
                }
            }
        }
        // The prefix match is exact: a lookalike path is outside it.
        let h = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "iframe")];
        assert_eq!(check(Method::GET, "/api/lite/ui/fx/doc.html", &h), Some("frame navigation"));
        assert_eq!(check(Method::GET, "/api/lite/ui/f", &h), Some("frame navigation"));
    }

    #[test]
    fn other_sites_only_open_the_studio_page() {
        let nav = |site| [("sec-fetch-site", site), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "document")];
        let doc = format!("{FRAME}page/doc.html");
        for site in ["cross-site", "same-site"] {
            assert_eq!(check(Method::GET, "/", &nav(site)), None, "{site}");
            assert_eq!(check(Method::GET, "/lite", &nav(site)), None, "{site}");
            for path in ["/api/health", "/api/lite/state", "/static/js/app.js", doc.as_str()] {
                assert_eq!(check(Method::GET, path, &nav(site)), Some("cross-site request"), "{site} {path}");
            }
            assert_eq!(check(Method::POST, "/", &nav(site)), Some("cross-site request"), "{site}");
            let fetch = [("sec-fetch-site", site), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")];
            assert_eq!(check(Method::GET, "/api/lite/state", &fetch), Some("cross-site request"), "{site}");
        }
    }

    #[test]
    fn the_studios_own_requests_still_pass() {
        let origin = format!("http://127.0.0.1:{}", PORT);
        let doc = [("sec-fetch-site", "none"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "document"), ("sec-fetch-user", "?1")];
        assert_eq!(check(Method::GET, "/", &doc), None);
        for (dest, path) in [("script", "/static/js/app.js"), ("style", "/static/css/style.css"), ("image", "/favicon.ico")] {
            let h = [("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", dest)];
            assert_eq!(check(Method::GET, path, &h), None, "{path}");
        }
        let get = [("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")];
        assert_eq!(check(Method::GET, "/api/lite/state", &get), None);
        assert_eq!(check(Method::GET, &format!("{FRAME}doc.html"), &get), None);
        let post = [("origin", origin.as_str()), ("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")];
        assert_eq!(check(Method::POST, "/api/lite/apply", &post), None);
        let font = [("origin", origin.as_str()), ("sec-fetch-site", "same-origin"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "font")];
        assert_eq!(check(Method::GET, "/static/vendor/fonts/a.woff2", &font), None);
        // Agents and scripts send no fetch metadata.
        assert_eq!(check(Method::POST, "/api/lite/apply", &[]), None);
        assert_eq!(check(Method::GET, "/api/health", &[]), None);
        // A cross-site top-level navigation still opens the studio.
        let nav = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "navigate"), ("sec-fetch-dest", "document")];
        assert_eq!(check(Method::GET, "/", &nav), None);
        let mut no_host = HeaderMap::new();
        no_host.insert("sec-fetch-dest", "script".parse().unwrap());
        assert_eq!(block_reason(&Method::GET, "/", &no_host, PORT), Some("missing Host header"));
    }

    #[test]
    fn the_window_at_127_0_0_1_cannot_call_localhost() {
        // A localhost Host header is still the loopback studio (DNS rebinding can't reach it), but a
        // page loaded from 127.0.0.1 calling `http://localhost:<port>` is cross-origin: refused.
        let mut h = hdrs(&[("origin", "http://127.0.0.1:7999"), ("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "cors"), ("sec-fetch-dest", "empty")]);
        h.insert("host", format!("localhost:{PORT}").parse().unwrap());
        assert_eq!(block_reason(&Method::POST, "/api/lite/apply", &h, PORT), Some("cross-origin request"));
        let h = hdrs(&[("origin", "http://localhost:7999")]);
        assert_eq!(block_reason(&Method::POST, "/api/lite/apply", &h, PORT), Some("cross-origin request"));
    }

    #[test]
    fn rejects_unc_and_device_paths() {
        assert!(is_network_or_device_path(r"\\server\share\a.png"));
        assert!(is_network_or_device_path("//server/share/a.png"));
        assert!(is_network_or_device_path(r"\/server/share/a.png"));
        assert!(is_network_or_device_path(r"/\server\share\a.png"));
        assert!(is_network_or_device_path(r"\\?\C:\foo.png"));
        assert!(is_network_or_device_path(r"\\.\PhysicalDrive0"));
        assert!(is_network_or_device_path("  \"\\\\host\\c$\\x.glb\" "));
        assert!(!is_network_or_device_path(r"C:\Users\alice\model.glb"));
        assert!(!is_network_or_device_path("/home/alice/model.glb"));
        assert!(!is_network_or_device_path("relative/file.png"));
    }

    #[test]
    fn rejects_double_slash_paths() {
        for path in [
            "//",
            "//api/health",
            "/api//lite/state",
            "/api/lite/state//",
            "/api/lite/ui/f//page/doc.html",
            "/api/lite/ui/f/tok123//kit/a.js",
            "/api/lite/ui/f/tok123/page//doc.html",
        ] {
            assert_eq!(check(Method::GET, path, &[]), Some("invalid path"), "{path}");
        }
        // Frame subresource headers must not bypass `//` rejection.
        let sub = [
            ("sec-fetch-site", "cross-site"),
            ("sec-fetch-mode", "no-cors"),
            ("sec-fetch-dest", "script"),
        ];
        assert_eq!(
            check(Method::GET, "/api/lite/ui/f/tok123//kit/a.js", &sub),
            Some("invalid path")
        );
    }

    #[test]
    fn csp_cache_reuses_and_invalidates_on_mtime_change() {
        let dir = std::env::temp_dir().join(format!(
            "ps_csp_cache_{}_{}",
            std::process::id(),
            super::super::util::rand_hex(4)
        ));
        fs::create_dir_all(&dir).unwrap();
        let idx = dir.join("index.html");
        let boot = dir.join("boot.html");
        let t0 = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let t1 = t0 + std::time::Duration::from_secs(5);
        let t2 = t0 + std::time::Duration::from_secs(10);

        let write_with_mtime = |path: &Path, content: &str, mtime: SystemTime| {
            fs::write(path, content).unwrap();
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
        };

        write_with_mtime(&idx, "<html><script>const a = 1;</script></html>", t0);
        write_with_mtime(&boot, "<html><script>const x = 1;</script></html>", t0);

        let cache = CspCache::new();
        let csp0 = cache.header_for(&dir).unwrap().to_str().unwrap().to_string();
        let expected_a = inline_script_hashes("<script>const a = 1;</script>")[0].clone();
        let expected_b = inline_script_hashes("<script>const b = 1;</script>")[0].clone();
        let expected_x = inline_script_hashes("<script>const x = 1;</script>")[0].clone();
        let expected_y = inline_script_hashes("<script>const y = 1;</script>")[0].clone();
        assert!(csp0.contains(&expected_a), "{csp0}");
        assert!(csp0.contains(&expected_x), "{csp0}");

        // Overwrite with same length and restore exact original mtime: must serve cached CSP.
        write_with_mtime(&idx, "<html><script>const b = 1;</script></html>", t0);
        let csp_cached = cache.header_for(&dir).unwrap().to_str().unwrap().to_string();
        assert_eq!(csp_cached, csp0, "unchanged mtime should hit CSP cache");

        // Bump index.html mtime: must invalidate and hash the new script.
        write_with_mtime(&idx, "<html><script>const b = 1;</script></html>", t1);
        let csp1 = cache.header_for(&dir).unwrap().to_str().unwrap().to_string();
        assert!(csp1.contains(&expected_b) && !csp1.contains(&expected_a), "{csp1}");
        assert!(csp1.contains(&expected_x), "{csp1}");

        // Bump boot.html mtime: must invalidate and hash boot.html's new script.
        write_with_mtime(&boot, "<html><script>const y = 1;</script></html>", t2);
        let csp2 = cache.header_for(&dir).unwrap().to_str().unwrap().to_string();
        assert!(csp2.contains(&expected_b) && csp2.contains(&expected_y) && !csp2.contains(&expected_x), "{csp2}");

        // Removing boot.html invalidates its stamp (`Some -> None`).
        fs::remove_file(&boot).unwrap();
        let csp3 = cache.header_for(&dir).unwrap().to_str().unwrap().to_string();
        assert!(csp3.contains(&expected_b) && !csp3.contains(&expected_y), "{csp3}");

        // Global cached entry point returns the same CSP.
        assert_eq!(build_csp_for_ui(&dir), csp3);
        let _ = fs::remove_dir_all(&dir);
    }
}
