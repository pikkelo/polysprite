//! What each plugin's code and pages print or throw: one bounded in-memory buffer per plugin,
//! read back by `plugin.logs`.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// Lines kept per plugin; the oldest go first.
pub(crate) const MAX_LINES: usize = 300;
/// Longest line kept, in letters and symbols.
const MAX_TEXT: usize = 2000;
const LEVELS: [&str; 5] = ["log", "info", "warn", "error", "debug"];

struct Line {
    at: u64,
    level: &'static str,
    source: String,
    message: String,
}

#[derive(Default)]
pub struct PluginLogs {
    lines: Mutex<HashMap<String, VecDeque<Line>>>,
}

fn clip(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_string(),
    }
}

impl PluginLogs {
    /// Adds a line for `plugin`. `source` says where it came from: the plugin's function (its
    /// JSON Pointer without the leading slash, such as `actions/dice.roll/run`), `load`, or `page <id>`.
    pub fn push(&self, plugin: &str, level: &str, source: &str, message: &str) {
        let level = LEVELS.iter().copied().find(|l| *l == level).unwrap_or("log");
        let at = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
        let mut all = self.lines.lock().unwrap();
        let lines = all.entry(plugin.to_string()).or_default();
        if lines.len() >= MAX_LINES {
            lines.pop_front();
        }
        lines.push_back(Line { at, level, source: clip(source, 200), message: clip(message, MAX_TEXT) });
    }

    /// Up to `limit` lines of `plugin`, newest first, only those after `since` (a line's `at`).
    pub fn read(&self, plugin: &str, limit: usize, since: Option<u64>) -> Vec<Value> {
        let all = self.lines.lock().unwrap();
        let Some(lines) = all.get(plugin) else { return Vec::new() };
        lines
            .iter()
            .rev()
            .filter(|l| since.is_none_or(|s| l.at > s))
            .take(limit)
            .map(|l| json!({
                "at": l.at,
                "time": crate::project::iso_from_unix_ms(l.at),
                "level": l.level,
                "source": l.source,
                "message": l.message,
            }))
            .collect()
    }
}
