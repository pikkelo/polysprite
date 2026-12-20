//! Shared agent tool discovery for MCP and plugin callers.

use std::collections::BTreeSet;
use serde_json::{json, Value};

use crate::errors::{KernelError, KernelResult};
use crate::registry::{ActionDecl, Effect, Registry};

pub const FIND: &str = "find_tools";
pub const DESCRIBE: &str = "describe_action";
pub const CALL: &str = "call_action";
pub const STEP_RUN: &str = "pipeline.step.run";

pub(crate) fn unwrap_doc(doc: &str) -> String {
    doc.trim().split("\n\n").map(|paragraph| {
        let mut joined = String::new();
        for line in paragraph.lines() {
            if !joined.is_empty() {
                let list_item = line.starts_with([' ', '\t'])
                    || line.starts_with("- ") || line.starts_with("* ")
                    || line.split_once(' ').is_some_and(|(prefix, _)| {
                        prefix.strip_suffix(['.', ')']).is_some_and(|number| {
                            !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit())
                        })
                    });
                joined.push(if list_item { '\n' } else { ' ' });
            }
            joined.push_str(line.trim_end());
        }
        joined
    }).collect::<Vec<_>>().join("\n\n")
}

pub(crate) fn first_sentence(doc: &str) -> String {
    let mut parentheses = 0usize;
    for (index, ch) in doc.char_indices() {
        if ch == '(' {
            parentheses += 1;
        } else if ch == ')' {
            parentheses = parentheses.saturating_sub(1);
        } else if parentheses == 0 && matches!(ch, '.' | '!' | '?')
            && doc[index + ch.len_utf8()..].starts_with(char::is_whitespace)
        {
            return doc[..index].chars().take(80).collect();
        }
    }
    doc.lines().next().unwrap_or_default().trim_end_matches(['.', '!', '?']).chars().take(80).collect()
}

pub fn is_dispatch_tool(name: &str) -> bool {
    matches!(name, FIND | DESCRIBE | CALL)
}

impl Registry {
    pub(crate) fn with_agent_tools() -> Self {
        let mut registry = Self::new();
        let string = json!({"type":"string", "description":"The name returned by tool discovery."});
        for (id, title, doc, effect, properties, required) in [
            (FIND, "Find tools for a task",
                "Find the best tools for a task in plain words. Listed tools are called by name. Others are called with call_action.",
                Effect::Read, json!({"task":{"type":"string","description":"The task to accomplish, in a few words."},
                    "kind": {"type":["string","null"],"description":"Restrict the search to a project kind."},
                    "limit":{"type":"integer","default":8,"description":"Maximum number of tools to return."}}), vec!["task"]),
            (DESCRIBE, "Describe a tool",
                "A tool's description, input and output schemas, and whether and how to call it.",
                Effect::Read, json!({"name": string}), vec!["name"]),
            (CALL, "Call any action",
                "Run an agent action by its name from find_tools. Pass if_version in args to detect a stale project.",
                Effect::Global, json!({"name": string, "args":{"type":"object","additionalProperties":true,"default":{},
                    "description":"Arguments described by the selected tool."}}), vec!["name"]),
            (STEP_RUN, "Run a pipeline step",
                "Run the selected method for a pipeline step. A locked step reports what it needs.",
                Effect::Global, json!({"step":{"type":"string","description":"Step ID returned by pipeline_get."},
                    "args":{"type":"object","additionalProperties":true,"default":{},
                        "description":"Arguments for the step's main action and selected method."}}), vec!["step"]),
        ] {
            registry.register_action(ActionDecl {
                id: id.into(), title: title.into(), doc: doc.into(), effect: Some(effect),
                owner: "kernel".into(), group: Some(if id == STEP_RUN { "pipeline" } else { "agent" }.into()),
                handler_fn: Some(id.into()), long: id == STEP_RUN,
                args_schema: Some(json!({"type":"object","properties":properties,"required":required,
                    "additionalProperties":false})),
                result_schema: (id == FIND).then(|| json!({
                    "type":"object", "properties": {
                        "task":string, "next":string, "tools":{"type":"array","items":{"type":"object","additionalProperties":true}},
                    }, "required":["task","next","tools"], "additionalProperties":false,
                })),
                ..Default::default()
            }).expect("valid built-in agent tool");
        }
        registry
    }
}

pub fn describe(catalogue: &Value, name: &str) -> KernelResult<Value> {
    let name = name.trim();
    if let Some(entry) = catalogue["tools"].as_array().unwrap().iter()
        .find(|entry| entry["name"] == name || entry["action"] == name)
    {
        let mut answer = entry.clone();
        answer["source"] = entry["owner"].clone();
        let tool = entry["name"].as_str().unwrap();
        answer["call"] = if entry["listed"] == true {
            json!(format!("call the tool {tool} directly"))
        } else {
            json!(format!("call_action(name='{tool}', args={{...}})"))
        };
        return Ok(answer);
    }
    let blocked = catalogue["blocked"].as_array().unwrap().iter()
        .find(|entry| entry["name"] == name || entry["action"] == name);
    if let Some(entry) = blocked {
        let why = entry["why"].as_str().unwrap_or("it isn't available to agents");
        return Err(KernelError::forbidden(format!("'{name}' is unavailable to agents: {why}.")).with_status(404)
            .with_tool_fix(FIND, json!({"task":name}), false));
    }
    Err(unknown_tool(catalogue, name))
}

pub(crate) fn unknown_tool(catalogue: &Value, name: &str) -> KernelError {
    let args = json!({"task":name});
    let matches = find(catalogue, &args)["tools"].take();
    KernelError::not_found(format!("Unknown tool '{name}'."))
        .with_extra("matches", matches)
        .with_tool_fix(FIND, args, false)
}

pub(crate) fn arguments(schema: &Value) -> String {
    let required = schema["required"].as_array();
    schema["properties"].as_object().into_iter().flatten().map(|(name, field)| {
        let optional = if required.is_some_and(|keys| keys.iter().any(|key| key == name.as_str())) { "" } else { "?" };
        let kind = match &field["type"] {
            Value::Array(types) => types.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("|"),
            Value::String(t) if t == "array" && field["items"]["type"].is_string() =>
                format!("array<{}>", field["items"]["type"].as_str().unwrap()),
            t => t.as_str().unwrap_or("any").into(),
        };
        format!("{name}{optional}: {kind}")
    }).collect::<Vec<_>>().join(", ")
}

pub fn find(catalogue: &Value, args: &Value) -> Value {
    let task = args["task"].as_str().unwrap_or("");
    let kind = args["kind"].as_str();
    let limit = args["limit"].as_i64().unwrap_or(8).clamp(1, 25) as usize;
    let query: BTreeSet<_> = words(task).into_iter().collect();
    let mut scored = Vec::new();
    for entry in catalogue["tools"].as_array().unwrap() {
        let get = |field: &str| entry[field].as_str().unwrap_or("");
        if query.is_empty() || is_dispatch_tool(get("name")) || entry["unlisted"] == true || kind.is_some_and(|kind| {
            entry["kinds"].as_array().is_some_and(|kinds| !kinds.iter().any(|candidate| candidate == kind))
        }) { continue; }
        let fields = [
            (3.0, words(&format!("{} {}", get("name"), get("action")))),
            (3.0, words(get("title"))),
            (2.0, words(&one_line(get("description")))),
            (1.5, words(get("group"))),
            (1.0, words(get("description"))),
            (3.0, words(&entry["input_schema"]["properties"].as_object().map_or_else(String::new, |p| p.keys().cloned().collect::<Vec<_>>().join(" ")))),
        ];
        let mut score = 0.0_f64;
        let mut exact = 0;
        for word in &query {
            let mut best = 0.0_f64;
            let mut matched = false;
            for (weight, candidates) in &fields {
                if candidates.contains(word) {
                    best = best.max(*weight);
                    matched = true;
                } else if word.len() >= 4 && candidates.iter().any(|item| {
                    item.starts_with(word) || (item.len() >= 4 && word.starts_with(item))
                }) { best = best.max(weight * 0.6); }
            }
            exact += usize::from(matched);
            score += best;
        }
        if score > 0.0 {
            score *= 0.5 + 0.5 * exact as f64 / query.len() as f64;
            if entry["listed"] == true { score += 0.5; }
            scored.push(((score * 100.0).round() as u32, get("name"), entry));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let tools: Vec<_> = scored.into_iter().take(limit).map(|(_, _, entry)| json!({
        "name":entry["name"], "title":entry["title"], "listed":entry["listed"],
        "arguments":arguments(&entry["input_schema"]),
    })).collect();
    let next = if tools.is_empty() {
        "Nothing matched: try other words (what you want to change)."
    } else {
        "Call a listed tool by name; any other with call_action(name, args)."
    };
    json!({"task":task,"tools":tools,"next":next})
}

fn one_line(text: &str) -> String {
    let line = text.trim().lines().next().unwrap_or("");
    let sentence = line.char_indices().find_map(|(index, ch)| {
        let end = index + ch.len_utf8();
        (matches!(ch, '.' | '!' | '?') && line[end..].starts_with(char::is_whitespace)).then_some(&line[..end])
    }).unwrap_or(line);
    if sentence.chars().count() <= 180 { return sentence.into(); }
    let mut short: String = sentence.chars().take(177).collect();
    if let Some(split) = short.rfind(char::is_whitespace) { short.truncate(split); }
    short + "..."
}

fn words(text: &str) -> Vec<String> {
    const STOP: &str = "a an the to of and or for in on with my this that it is be from by at as i want how do can into me make get set use using some all its which what";
    text.to_ascii_lowercase().split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty() && !STOP.split_ascii_whitespace().any(|stop| stop == *word))
        .map(|word| {
            let normalized = match word {
                "colour" => "color", "colours" => "colors", "recolour" => "recolor", "grey" => "gray",
                "remove" | "erase" => "delete", "picture" | "photo" | "png" => "image", "zip" => "export",
                "bones" => "bone", "skeleton" | "joints" => "joint", "rigging" => "rig",
                other => other,
            };
            ["ing", "ed", "es", "s"].into_iter().filter_map(|suffix| normalized.strip_suffix(suffix))
                .find(|stem| stem.len() > 2).unwrap_or(normalized).into()
        }).collect()
}
