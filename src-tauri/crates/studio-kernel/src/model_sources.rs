//! Local configuration for pinned downloads. Manifests can name URLs, but only the app and
//! operator configuration determine which hosts the downloader may contact.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::errors::{KernelError, KernelResult};
use crate::models::{is_valid_repo, is_valid_revision, validate_download_url};

pub const FILE_NAME: &str = "model_sources.json";
pub const EMPTY_OVERRIDE: &str = r#"{
  "_help": {
    "endpoint": "Optional. Set an HTTPS endpoint for downloads that normally use Hugging Face.",
    "allowed_hosts": "Add trusted HTTPS hosts here, including any new hosts used in sources or mirrors.",
    "sources": "Use a name from a plugin's [sources] table and an array of HTTPS base URLs, primary first.",
    "mirrors": "Map an original hostname to a replacement HTTPS base URL.",
    "repos": "Map an original owner/repo to a new owner/repo. The revision, filenames and file checks stay pinned."
  },
  "allowed_hosts": [],
  "sources": {},
  "mirrors": {},
  "repos": {}
}
"#;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FileSource {
    pub name: String,
    pub path: String,
    pub bases: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDisplay {
    pub host: String,
    pub repo: String,
    pub backups: usize,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SourceConfig {
    endpoint: Option<String>,
    allowed_hosts: Vec<String>,
    sources: BTreeMap<String, Vec<String>>,
    mirrors: BTreeMap<String, String>,
    repos: BTreeMap<String, String>,
    #[serde(rename = "_help")]
    _help: serde_json::Value,
}

#[derive(Default, Clone, Debug)]
pub struct ModelSources {
    pub allowed_hosts: Vec<String>,
    original_endpoint: Option<Url>,
    endpoint: Option<Url>,
    sources: BTreeMap<String, Vec<Url>>,
    mirrors: BTreeMap<String, Url>,
    repos: BTreeMap<String, String>,
}

fn env_value(key: &str) -> Option<String> {
    std::env::var(key).ok().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

pub fn has_override(data_dir: &Path) -> bool {
    data_dir.join(FILE_NAME).exists()
        || env_value("POLYSPRITE_MODEL_SOURCES").is_some()
        || env_value("POLYSPRITE_HF_ENDPOINT").is_some()
}

fn read_config(path: &Path, required: bool) -> KernelResult<SourceConfig> {
    match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw).map_err(|e| {
            KernelError::bad_request(format!("Invalid model sources config ({}): {e}", path.display()))
        }),
        Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => Ok(Default::default()),
        Err(e) => Err(KernelError::bad_request(format!("Couldn't read model sources config ({}): {e}", path.display()))),
    }
}

pub fn parse_base(raw: &str) -> KernelResult<Url> {
    let bad = || KernelError::forbidden(format!("Model download base must be an HTTPS URL without credentials, query or fragment: '{raw}'."));
    let raw = raw.trim();
    if raw.strip_prefix("https://").is_none_or(|rest| rest.is_empty() || rest.starts_with('/'))
        || raw.contains(['\\', '\r', '\n', '\t'])
    {
        return Err(bad());
    }
    let url = Url::parse(raw.trim_end_matches('/')).map_err(|_| bad())?;
    if url.host_str().is_none() || !url.username().is_empty() || url.password().is_some()
        || url.query().is_some() || url.fragment().is_some()
    {
        return Err(bad());
    }
    Ok(url)
}

pub fn validate_bases(bases: &[String]) -> KernelResult<()> {
    if bases.is_empty() {
        return Err(KernelError::bad_request("A model source needs at least one HTTPS base URL."));
    }
    for base in bases {
        let url = parse_base(base)?;
        // Hugging Face bases identify a repo, revision, and optionally a fixed subdirectory.
        if let Some((_, revision, _)) = repo_parts(url.path()) {
            if !is_valid_revision(revision) {
                return Err(KernelError::bad_request("Model source revision must be a pinned commit hash."));
            }
        }
    }
    Ok(())
}

fn repo_parts(path: &str) -> Option<(&str, &str, &str)> {
    let (repo, suffix) = path.trim_start_matches('/').split_once("/resolve/")?;
    let (revision, subdir) = suffix.split_once('/').unwrap_or((suffix, ""));
    is_valid_repo(repo).then_some((repo, revision, subdir))
}

impl ModelSources {
    pub fn load(root: &Path, data_dir: &Path) -> KernelResult<Self> {
        Self::load_files(
            &root.join("app").join(FILE_NAME),
            &data_dir.join(FILE_NAME),
            env_value("POLYSPRITE_MODEL_SOURCES").map(PathBuf::from).as_deref(),
            env_value("POLYSPRITE_HF_ENDPOINT").as_deref(),
        )
    }

    fn load_files(bundled: &Path, local: &Path, env: Option<&Path>, endpoint: Option<&str>) -> KernelResult<Self> {
        let base = read_config(bundled, true)?;
        let original_endpoint = base.endpoint.as_deref().map(parse_base).transpose()?;
        let mut config = Self { original_endpoint, ..Self::default() };
        config.overlay(base)?;
        config.overlay(read_config(local, false)?)?;
        if let Some(env) = env {
            config.overlay(read_config(env, true)?)?;
        }
        if let Some(endpoint) = endpoint {
            config.endpoint = Some(parse_base(endpoint)?);
        }
        if let Some(host) = config.endpoint.as_ref().and_then(Url::host_str) {
            config.allowed_hosts.push(host.to_owned());
        }
        Ok(config)
    }

    fn overlay(&mut self, patch: SourceConfig) -> KernelResult<()> {
        if let Some(raw) = patch.endpoint {
            self.endpoint = Some(parse_base(&raw)?);
        }
        self.allowed_hosts.extend(patch.allowed_hosts);
        for (name, bases) in patch.sources {
            validate_bases(&bases)?;
            self.sources.insert(name, bases.iter().map(|base| parse_base(base)).collect::<KernelResult<_>>()?);
        }
        for (host, base) in patch.mirrors {
            self.mirrors.insert(host.trim().trim_end_matches('.').to_ascii_lowercase(), parse_base(&base)?);
        }
        for (from, to) in patch.repos {
            if !is_valid_repo(&from) || !is_valid_repo(&to) {
                return Err(KernelError::bad_request("Model repo moves must use 'owner/name'."));
            }
            self.repos.insert(from, to);
        }
        Ok(())
    }

    pub fn urls(&self, source: &FileSource) -> Vec<Url> {
        let mut urls = Vec::new();
        if let Some(bases) = self.sources.get(&source.name) {
            // A named replacement specifies complete bases and takes precedence over host mirrors.
            for base in bases {
                push_url(&mut urls, base.clone(), &source.path);
            }
            return urls;
        }
        for mut base in source.bases.iter().filter_map(|base| Url::parse(base.trim()).ok()) {
            let host = base.host_str().unwrap_or_default();
            let mirror = self.mirrors.get(host.trim_end_matches('.')).or_else(|| {
                self.original_endpoint.as_ref().filter(|url| url.origin() == base.origin())?;
                self.endpoint.as_ref()
            });
            let mut path = base.path().trim_matches('/').to_owned();
            if let Some((repo, revision, subdir)) = repo_parts(&path) {
                if let Some(to) = self.repos.get(repo) {
                    path = format!("{to}/resolve/{revision}/{subdir}");
                }
            }
            if let Some(mirror) = mirror {
                path = [mirror.path().trim_matches('/'), path.trim_matches('/')]
                    .into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("/");
                base = mirror.clone();
            }
            base.set_path(&path);
            push_url(&mut urls, base, &source.path);
        }
        urls
    }

    pub fn display(&self, source: &FileSource) -> Option<SourceDisplay> {
        let urls = self.urls(source);
        let mut allowed = urls.iter().filter(|url| validate_download_url(url.as_str(), &self.allowed_hosts, false).is_ok());
        let primary = allowed.next()?;
        let path = primary.path().trim_matches('/');
        let repo = path.split_once("/resolve/").map(|(repo, _)| {
            let mut parts = repo.rsplitn(3, '/');
            match (parts.next(), parts.next()) {
                (Some(name), Some(owner)) => &repo[repo.len() - name.len() - owner.len() - 1..],
                _ => repo,
            }
        }).unwrap_or_else(|| path.strip_suffix(&source.path).unwrap_or_default().trim_end_matches('/'));
        Some(SourceDisplay {
            host: primary.host_str()?.to_owned(),
            repo: repo.to_owned(),
            backups: allowed.count(),
        })
    }
}

fn push_url(urls: &mut Vec<Url>, mut base: Url, path: &str) {
    if let Ok(mut segments) = base.path_segments_mut() {
        segments.pop_if_empty().extend(path.split('/'));
    }
    if !urls.contains(&base) {
        urls.push(base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_local_environment_and_endpoint_overlays_preserve_order_and_pins() {
        let dir = std::env::temp_dir().join(format!("ps_model_source_config_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bundled = dir.join("bundled.json");
        let local = dir.join("local.json");
        let env = dir.join("env.json");
        fs::write(&bundled, include_str!("../../../../app/model_sources.json")).unwrap();
        fs::write(&local, r#"{
          "endpoint": "https://old-mirror.example",
          "allowed_hosts": ["mirror.example", "*.local.example"],
          "repos": {"org/old": "moved/models"},
          "mirrors": {"github.com": "https://mirror.example/github"},
          "sources": {"special": ["https://one.local.example/models"]}
        }"#).unwrap();
        fs::write(&env, r#"{
          "allowed_hosts": ["backup.example"],
          "sources": {"special": ["https://backup.example/models", "https://two.local.example/models"]}
        }"#).unwrap();
        let config = ModelSources::load_files(&bundled, &local, Some(&env), Some("https://endpoint.example/hf/")).unwrap();
        let defaults = vec!["https://huggingface.co/org/old/resolve/1234567".into(), "https://github.com/org/old/download".into()];
        let mut source = FileSource { name: "ordinary".into(), path: "nested/file.onnx".into(), bases: defaults };
        assert_eq!(config.urls(&source).iter().map(Url::as_str).collect::<Vec<_>>(), [
            "https://endpoint.example/hf/moved/models/resolve/1234567/nested/file.onnx",
            "https://mirror.example/github/org/old/download/nested/file.onnx",
        ]);
        assert_eq!(config.display(&source).unwrap(), SourceDisplay { host: "endpoint.example".into(), repo: "moved/models".into(), backups: 1 });
        source.name = "special".into();
        assert_eq!(config.urls(&source).iter().map(Url::as_str).collect::<Vec<_>>(), [
            "https://backup.example/models/nested/file.onnx", "https://two.local.example/models/nested/file.onnx",
        ]);
        assert_eq!(config.display(&source).unwrap().backups, 1);
        assert!(validate_download_url("https://huggingface.co/model.onnx", &config.allowed_hosts, false).is_ok());
        assert!(validate_download_url("https://unknown.example/model.onnx", &config.allowed_hosts, false).is_err());
        assert!(ModelSources::load_files(&bundled, &local, Some(&env), Some("http://insecure.example"))
            .unwrap_err().message.contains("HTTPS"));
        fs::remove_dir_all(dir).unwrap();
    }
}
