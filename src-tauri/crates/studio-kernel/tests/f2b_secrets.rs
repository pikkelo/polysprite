//! Preserve encrypted entries and format behavior on each supported platform.

use polysprite_studio_kernel::settings::{SettingSpec, SettingsManager, SECRETS_FILE};
use serde_json::{json, Value};
use std::{fs, path::PathBuf};

#[cfg(windows)]
use base64::{engine::general_purpose::STANDARD, Engine};

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("f2b-secrets-{}-{name}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn store(&self) -> SettingsManager {
        let store = SettingsManager::new(self.0.clone());
        for key in ["llm_api_key", "unicode_key"] {
            let spec: SettingSpec = serde_json::from_value(json!({
                "key": key, "owner": "kernel", "kind": "string", "default": "", "secret": true,
            }))
            .unwrap();
            store.register_spec(spec).unwrap();
        }
        store
    }

    fn raw(&self) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(SECRETS_FILE)).unwrap()).unwrap()
    }

    fn stage(&self, value: &Value) {
        fs::write(
            self.0.join(SECRETS_FILE),
            serde_json::to_vec(value).unwrap(),
        )
        .unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn save(store: &SettingsManager, entries: Value) {
    store.update(entries.as_object().unwrap().clone()).unwrap();
}

#[cfg(windows)]
#[test]
fn test_windows_dpapi_roundtrip_and_disk_ciphertext() {
    let fixture = Fixture::new("roundtrip");
    let sample = "synthetic-token-12345";
    let unicode = "fixture-\u{3c0}-\u{3bb}-\u{1f510}";
    save(
        &fixture.store(),
        json!({"llm_api_key": sample, "unicode_key": unicode}),
    );
    let raw = fixture.raw();
    let text = raw.to_string();
    assert!(!text.contains(sample) && !text.contains(unicode));
    for key in ["llm_api_key", "unicode_key"] {
        let cipher = raw[key].as_str().unwrap().strip_prefix("dpapi:").unwrap();
        assert!(!STANDARD.decode(cipher).unwrap().is_empty(), "{key}");
    }
    let reopened = fixture.store();
    assert_eq!(reopened.get_secret("llm_api_key").as_deref(), Some(sample));
    assert_eq!(reopened.get_secret("unicode_key").as_deref(), Some(unicode));
}

#[cfg(windows)]
#[test]
fn test_legacy_plaintext_reads_and_migrates_on_write() {
    let fixture = Fixture::new("legacy");
    let legacy = "fixture-legacy-999";
    let updated = "fixture-new-888";
    let metadata = json!({"keep": true, "count": 3});
    fixture.stage(&json!({"remote_worker_token": legacy, "custom_nested": metadata}));
    let store = fixture.store();
    assert_eq!(
        store.get_secret("remote_worker_token").as_deref(),
        Some(legacy)
    );
    assert_eq!(fixture.raw()["custom_nested"], metadata);
    save(&store, json!({"llm_api_key": updated}));
    let raw = fixture.raw();
    assert_eq!(raw["custom_nested"], metadata);
    assert!(!raw.to_string().contains(legacy) && !raw.to_string().contains(updated));
    for key in ["remote_worker_token", "llm_api_key"] {
        assert!(raw[key].as_str().unwrap().starts_with("dpapi:"));
    }
    let reopened = fixture.store();
    assert_eq!(
        reopened.get_secret("remote_worker_token").as_deref(),
        Some(legacy)
    );
    assert_eq!(reopened.get_secret("llm_api_key").as_deref(), Some(updated));
}

#[test]
fn test_corrupt_dpapi_blobs_are_omitted_and_preserved_untouched() {
    let fixture = Fixture::new("broken");
    let bad = json!({
        "empty_dpapi": "dpapi:", "bad_base64": "dpapi:!!!not-base64!!!",
        "foreign_machine": "dpapi:bm90LWEtcmVhbC1kcGFwaS1ibG9i",
        "plain_ok": "still-readable", "meta": {"keep": 42},
    });
    fixture.stage(&bad);
    let store = fixture.store();
    let invalid = ["empty_dpapi", "bad_base64", "foreign_machine"];
    for key in invalid {
        assert_eq!(store.get_secret(key), None, "{key}");
    }
    assert_eq!(
        store.get_secret("plain_ok").as_deref(),
        Some("still-readable")
    );
    assert_eq!(fixture.raw()["meta"], bad["meta"]);
    save(&store, json!({"llm_api_key": "fixture-fresh-1234"}));
    let raw = fixture.raw();
    let reopened = fixture.store();
    for key in invalid {
        assert_eq!(raw[key], bad[key], "{key}");
        assert_eq!(reopened.get_secret(key), None, "{key}");
    }
    assert_eq!(raw["meta"], bad["meta"]);
    assert_eq!(
        reopened.get_secret("llm_api_key").as_deref(),
        Some("fixture-fresh-1234")
    );
}

#[cfg(unix)]
#[test]
fn test_non_windows_uses_plaintext_and_chmod_0600() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new("posix");
    let sample = "fixture-posix-1234";
    let store = fixture.store();
    save(&store, json!({"llm_api_key": sample}));
    let file = fixture.0.join(SECRETS_FILE);
    assert_eq!(
        fs::metadata(file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(store.get_secret("llm_api_key").as_deref(), Some(sample));
    let mut raw = fixture.raw();
    assert_eq!(raw["llm_api_key"], sample);
    raw["win_only"] = json!("dpapi:Y2lwaGVydGV4dA==");
    fixture.stage(&raw);
    let reopened = fixture.store();
    assert_eq!(reopened.get_secret("win_only"), None);
    assert_eq!(reopened.get_secret("llm_api_key").as_deref(), Some(sample));
}
