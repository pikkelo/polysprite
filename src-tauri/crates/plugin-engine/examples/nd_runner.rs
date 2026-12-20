//! CPU-only development runner. It provides QuickJS and ctx.nd without a Studio host.
use std::collections::HashMap;
use std::io::{self, Read};
use std::sync::Arc;

use polysprite_plugin_engine::{Buffers, Engine, Host, HostError};
use serde_json::{json, Value};

struct NoHost;

impl Host for NoHost {
    fn call(
        &self,
        name: &str,
        _: u64,
        _: &str,
        _: Buffers,
    ) -> Result<(String, Buffers), HostError> {
        Err(HostError {
            message: format!("No Studio host in nd_runner ({name})."),
            json: None,
        })
    }

    fn start(&self, _: &str, _: u64, _: &str, _: Buffers, _: u64) {}
    fn is_async(&self, _: &str) -> bool {
        false
    }
}

fn run() -> Result<Value, Box<dyn std::error::Error>> {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw)?;
    let spec: Value = serde_json::from_str(&raw)?;
    let files: HashMap<String, String> = serde_json::from_value(spec["files"].clone())?;
    let main = spec["main"].as_str().unwrap_or("test.js");
    let args = spec.get("args").cloned().unwrap_or_else(|| json!([]));
    let engine = Engine::new(
        "nd-runner",
        files,
        main,
        256 * 1024 * 1024,
        20_000,
        Arc::new(NoHost),
    );
    engine.load()?;
    let (result, buffers) = engine.call("/run", &args.to_string(), vec![], 1, None)?;
    let result = serde_json::from_str::<Value>(&result)?;
    Ok(json!({ "result": result, "buffers": buffers }))
}

fn main() {
    match run() {
        Ok(output) => println!("{output}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
