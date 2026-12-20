use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::{Buffers, Engine, EngineError, Host, HostError};

/// A host with a few functions, answering async calls from its own threads like the app will.
#[derive(Default)]
struct FakeHost {
    engine: Mutex<Weak<Engine>>,
    /// (name, call id, args json, buffers) of every host call.
    log: Mutex<Vec<(String, u64, String, Buffers)>>,
    tokens: Mutex<Vec<u64>>,
}

impl FakeHost {
    fn engine(&self) -> Option<Arc<Engine>> {
        self.engine.lock().unwrap().upgrade()
    }
}

impl Host for FakeHost {
    fn call(&self, name: &str, call_id: u64, args_json: &str, buffers: Buffers) -> Result<(String, Buffers), HostError> {
        self.log.lock().unwrap().push((name.into(), call_id, args_json.into(), buffers.clone()));
        let args: Value = serde_json::from_str(args_json).unwrap();
        match name {
            "echo" => Ok((args_json.into(), buffers)),
            "fail" => Err(HostError { message: "Nope.".into(), json: Some(r#"{"code":"no_way","fix":{"open":"x"}}"#.into()) }),
            "plain_fail" => Err(HostError { message: "Broken.".into(), json: None }),
            "slow" => {
                thread::sleep(Duration::from_millis(args["ms"].as_u64().unwrap()));
                Ok(("\"slept\"".into(), vec![]))
            }
            "panic" => panic!("a bug in a host function"),
            "reenter" => {
                let engine = self.engine().unwrap();
                let r = engine.call("/f", "[]", vec![], 99, None);
                Ok((json!(format!("{r:?}")).to_string(), vec![]))
            }
            _ => Err(HostError { message: format!("no host function {name}"), json: None }),
        }
    }

    fn start(&self, name: &str, call_id: u64, args_json: &str, buffers: Buffers, token: u64) {
        self.log.lock().unwrap().push((name.into(), call_id, args_json.into(), buffers.clone()));
        self.tokens.lock().unwrap().push(token);
        let args: Value = serde_json::from_str(args_json).unwrap();
        let engine = self.engine.lock().unwrap().clone();
        let args_json = args_json.to_string();
        match name {
            "wait" | "wait_fail" => {
                let ok = name == "wait";
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(args["ms"].as_u64().unwrap_or(0)));
                    if let Some(engine) = engine.upgrade() {
                        if ok {
                            engine.resolve(token, true, &args_json, buffers);
                        } else {
                            engine.resolve(token, false, r#"{"message":"Late fail.","code":"late"}"#, vec![]);
                        }
                    }
                });
            }
            _ => {} // "hang": never answers
        }
    }

    fn is_async(&self, name: &str) -> bool {
        matches!(name, "wait" | "wait_fail" | "hang")
    }
}

const MB: usize = 1 << 20;

fn engine_with(files: &[(&str, &str)], main: &str, memory: usize, time_ms: u64) -> (Arc<Engine>, Arc<FakeHost>) {
    let host = Arc::new(FakeHost::default());
    let files: HashMap<String, String> = files.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let engine = Arc::new(Engine::new("test", files, main, memory, time_ms, host.clone()));
    *host.engine.lock().unwrap() = Arc::downgrade(&engine);
    (engine, host)
}

/// An engine whose main.js is `source`, loaded.
fn loaded(source: &str) -> (Arc<Engine>, Arc<FakeHost>) {
    let (engine, host) = engine_with(&[("main.js", source)], "main.js", 32 * MB, 2000);
    engine.load().unwrap();
    (engine, host)
}

fn call(engine: &Engine, f: &str, args: Value) -> Result<Value, EngineError> {
    engine.call(f, &args.to_string(), vec![], 1, None).map(|(j, _)| serde_json::from_str(&j).unwrap())
}

#[test]
fn plugin_engine_load_declares_functions_as_refs() {
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              id: "demo",
              actions: { paint: { label: "Paint", run(a, b) { return a + b; }, name() { return this.label; } } },
              steps: [{ id: "s", done: () => "ok" }],
              "odd/key~": { f() { return 1; } },
              settings: { size: 3 },
            });
            "#,
        )],
        "main.js",
        32 * MB,
        2000,
    );
    let decl: Value = serde_json::from_str(&engine.load().unwrap()).unwrap();
    assert_eq!(decl["id"], "demo");
    assert_eq!(decl["actions"]["paint"]["run"], json!({"$fn": "/actions/paint/run"}));
    assert_eq!(decl["steps"][0]["done"], json!({"$fn": "/steps/0/done"}));
    assert_eq!(decl["odd/key~"]["f"], json!({"$fn": "/odd~1key~0/f"}));
    assert_eq!(decl["settings"]["size"], 3);
    assert_eq!(call(&engine, "/actions/paint/run", json!([1, 2])).unwrap(), json!(3));
    assert_eq!(call(&engine, "/actions/paint/name", json!([])).unwrap(), json!("Paint"));
    assert_eq!(call(&engine, "/steps/0/done", json!([])).unwrap(), json!("ok"));
    assert_eq!(call(&engine, "/odd~1key~0/f", json!([])).unwrap(), json!(1));
    match call(&engine, "/nope", json!([])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("/nope"), "{message}"),
        other => panic!("{other:?}"),
    }
    match call(&engine, "/steps/0/done", json!({"not": "an array"})) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("JSON array"), "{message}"),
        other => panic!("{other:?}"),
    }
    assert!(matches!(engine.load(), Err(EngineError::Thrown { .. })), "loads once");
}

#[test]
fn plugin_engine_load_errors() {
    let (engine, _) = engine_with(&[("main.js", "definePlugin({ a: 1 ")], "main.js", 32 * MB, 2000);
    match engine.load() {
        Err(EngineError::Thrown { message, .. }) => {
            assert!(message.contains("SyntaxError") && message.contains("main.js"), "{message}")
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(call(&engine, "/a", json!([])), Err(EngineError::Thrown { .. })));

    let (engine, _) = engine_with(&[("main.js", "export const x = 1;")], "main.js", 32 * MB, 2000);
    match engine.load() {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("definePlugin"), "{message}"),
        other => panic!("{other:?}"),
    }

    let (engine, _) = engine_with(&[("main.js", "throw new Error('boom');")], "main.js", 32 * MB, 2000);
    match engine.load() {
        Err(EngineError::Thrown { message, stack, .. }) => {
            assert_eq!(message, "Error: boom");
            assert!(stack.unwrap().contains("main.js"));
        }
        other => panic!("{other:?}"),
    }

    let (engine, _) = engine_with(&[("main.js", "")], "other.js", 32 * MB, 2000);
    assert!(matches!(engine.load(), Err(EngineError::Thrown { .. })));
}

#[test]
fn plugin_engine_top_level_await_on_the_host_while_loading() {
    let (engine, host) = loaded(
        r#"
        const got = await __hostAsync("wait", { ms: 30, v: 5 });
        definePlugin({ v: got.v, f() { return got.v * 2; } });
        "#,
    );
    assert_eq!(call(&engine, "/f", json!([])).unwrap(), json!(10));
    assert_eq!(host.log.lock().unwrap()[0].1, crate::LOAD_CALL_ID);
}

#[test]
fn plugin_engine_sync_and_async_host_calls() {
    let (engine, host) = loaded(
        r#"
        definePlugin({
          async go(x) {
            const a = __host("echo", { x });
            const b = await __hostAsync("wait", { ms: 20, v: a.x + 1 });
            const c = await __hostAsync("echo", { v: b.v + 1 }); // not async: answered at once
            return c.v;
          },
          syncRefusesAsync() { return __host("wait", {}); },
          async hostErrors() {
            const out = [];
            try { __host("fail", {}); } catch (e) { out.push([e instanceof ActionError, e.code, e.message, e.fix]); }
            try { __host("plain_fail", {}); } catch (e) { out.push([e instanceof ActionError, e.message]); }
            try { await __hostAsync("wait_fail", { ms: 5 }); } catch (e) { out.push([e instanceof ActionError, e.code, e.message]); }
            return out;
          },
        });
        "#,
    );
    let (out, _) = engine.call("/go", "[1]", vec![], 42, None).unwrap();
    assert_eq!(out, "3");
    let log = host.log.lock().unwrap().clone();
    assert_eq!(log.iter().map(|l| (l.0.as_str(), l.1)).collect::<Vec<_>>(), [("echo", 42), ("wait", 42), ("echo", 42)]);
    match call(&engine, "/syncRefusesAsync", json!([])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("__hostAsync"), "{message}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        call(&engine, "/hostErrors", json!([])).unwrap(),
        json!([[true, "no_way", "Nope.", {"open": "x"}], [false, "Broken."], [true, "late", "Late fail."]])
    );
}

#[test]
fn plugin_engine_buffers_cross_both_ways() {
    let (engine, host) = loaded(
        r#"
        definePlugin({
          sum(buf, meta) {
            const u = new Uint8Array(buf);
            const out = new Uint16Array([u[0] + u[1] + u[2], meta.k]);
            return { sum: out, raw: buf, view: new Uint8Array(buf, 1, 2), n: meta.k };
          },
          viaHost() {
            const r = __host("echo", { d: new Uint8Array([9, 8]), first: { $buf: 0 } }, [new Uint8Array([5])]);
            return [r.d instanceof ArrayBuffer, Array.from(new Uint8Array(r.d)), Array.from(new Uint8Array(r.first))];
          },
          async viaHostAsync() {
            const r = await __hostAsync("wait", { ms: 1, d: new Float32Array([1.5]) });
            return new Float32Array(r.d)[0];
          },
        });
        "#,
    );
    let (out, bufs) = engine.call("/sum", r#"[{"$buf":0},{"k":7}]"#, vec![vec![1, 2, 3]], 1, None).unwrap();
    let out: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(out, json!({"sum": {"$buf": 0}, "raw": {"$buf": 1}, "view": {"$buf": 2}, "n": 7}));
    assert_eq!(bufs, vec![vec![6, 0, 7, 0], vec![1, 2, 3], vec![2, 3]]);

    assert_eq!(call(&engine, "/viaHost", json!([])).unwrap(), json!([true, [9, 8], [5]]));
    let log = host.log.lock().unwrap().clone();
    assert_eq!(log[0].2, r#"{"d":{"$buf":1},"first":{"$buf":0}}"#);
    assert_eq!(log[0].3, vec![vec![5], vec![9, 8]]);
    assert_eq!(call(&engine, "/viaHostAsync", json!([])).unwrap(), json!(1.5));
}

#[test]
fn plugin_engine_thrown_action_error_fields() {
    let (engine, _) = loaded(
        r#"
        definePlugin({
          act() { throw new ActionError("Pick a color.", { code: "no_color", fix: { a: 1 }, field: "color", status: 422 }); },
          async later() { await null; throw new ActionError("Later."); },
          type() { null.x; },
          value() { throw "just a string"; },
        });
        "#,
    );
    match call(&engine, "/act", json!([])) {
        Err(EngineError::Thrown { message, stack, json }) => {
            assert_eq!(message, "Pick a color.");
            assert!(stack.unwrap().contains("main.js"));
            let fields: Value = serde_json::from_str(&json.unwrap()).unwrap();
            assert_eq!(
                fields,
                json!({"message": "Pick a color.", "code": "no_color", "fix": {"a": 1}, "field": "color", "status": 422})
            );
        }
        other => panic!("{other:?}"),
    }
    match call(&engine, "/later", json!([])) {
        Err(EngineError::Thrown { json: Some(j), .. }) => {
            assert_eq!(serde_json::from_str::<Value>(&j).unwrap(), json!({"message": "Later.", "code": "bad_request"}))
        }
        other => panic!("{other:?}"),
    }
    match call(&engine, "/type", json!([])) {
        Err(EngineError::Thrown { message, json: None, .. }) => assert!(message.starts_with("TypeError"), "{message}"),
        other => panic!("{other:?}"),
    }
    match call(&engine, "/value", json!([])) {
        Err(EngineError::Thrown { message, stack: None, json: None }) => assert_eq!(message, "just a string"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn plugin_engine_time_limit_counts_javascript_and_sync_host_time_apart() {
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              spin() { for (;;) {} },
              async spinLater() { await null; for (;;) {} },
              async waitLong() { const r = await __hostAsync("wait", { ms: 900, v: 1 }); return r.v; },
              slowHost() { return __host("slow", { ms: 120 }); },
              tooSlowHost() { __host("slow", { ms: 600 }); for (;;) {} },
              manySlow() { for (let i = 0; i < 100; i++) __host("slow", { ms: 25 }); return "done"; },
              ok() { return "fine"; },
            });
            "#,
        )],
        "main.js",
        32 * MB,
        500,
    );
    engine.load().unwrap();
    let t = Instant::now();
    assert_eq!(call(&engine, "/spin", json!([])), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert_eq!(call(&engine, "/spinLater", json!([])), Err(EngineError::TimeLimit));
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!("fine"), "the engine lives on");
    assert_eq!(call(&engine, "/waitLong", json!([])).unwrap(), json!(1));
    // Time in a sync host function isn't JavaScript time, but it has a budget of its own (the
    // engine's limit per call): the wall clock of a call stays bounded.
    assert_eq!(call(&engine, "/slowHost", json!([])).unwrap(), json!("slept"));
    let t = Instant::now();
    assert_eq!(call(&engine, "/tooSlowHost", json!([])), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    let t = Instant::now();
    assert_eq!(call(&engine, "/manySlow", json!([])), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    // A budget replaces the default limit for one call.
    let t = Instant::now();
    assert_eq!(engine.call("/spin", "[]", vec![], 1, Some(50)).map(|_| ()), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_millis(450), "{:?}", t.elapsed());
}

#[test]
fn plugin_engine_memory_limit_kills_the_engine() {
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              grow() { const a = []; for (;;) a.push(new ArrayBuffer(1 << 20)); },
              big(buf) { return buf.byteLength; },
              ok() { return 1; },
            });
            "#,
        )],
        "main.js",
        16 * MB,
        5000,
    );
    engine.load().unwrap();
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!(1));
    // Buffers from the host are allocated by the engine and count too: too big for the runtime.
    let (engine2, _) = engine_with(&[("main.js", "definePlugin({ big(b) { return b.byteLength; } });")], "main.js", 4 * MB, 5000);
    engine2.load().unwrap();
    assert_eq!(engine2.call("/big", r#"[{"$buf":0}]"#, vec![vec![0; 8 * MB]], 1, None), Err(EngineError::Memory));
    assert_eq!(engine2.call("/big", "[]", vec![], 1, None), Err(EngineError::Dead));

    assert_eq!(call(&engine, "/grow", json!([])), Err(EngineError::Memory));
    assert!(engine.is_dead());
    assert_eq!(call(&engine, "/ok", json!([])), Err(EngineError::Dead));
    engine.close();
    engine.close();
    assert_eq!(call(&engine, "/ok", json!([])), Err(EngineError::Dead));
}

#[test]
fn plugin_engine_frees_its_runtime_after_running_out_of_memory() {
    // Ten engines in a row run out of memory: each is freed, none is leaked.
    for _ in 0..10 {
        let (engine, _) = engine_with(
            &[("main.js", "definePlugin({ grow() { const a = []; for (;;) a.push(new ArrayBuffer(1 << 20)); } });")],
            "main.js",
            16 * MB,
            5000,
        );
        engine.load().unwrap();
        assert_eq!(call(&engine, "/grow", json!([])), Err(EngineError::Memory));
        engine.close();
        assert!(engine.memory_in_use() < MB, "{} bytes left after running out of memory", engine.memory_in_use());
    }
    // A host function that panics (a bug in the app) fails that host call only.
    let (engine, _) = loaded(r#"definePlugin({ boom() { return __host("panic", {}); }, ok() { return 1; } });"#);
    match call(&engine, "/boom", json!([])) {
        Err(EngineError::Thrown { message, .. }) => {
            assert!(message.ends_with("The app failed while doing \"panic\" for the plugin."), "{message}")
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!(1));
    engine.close();
    assert_eq!(engine.memory_in_use(), 0);
    // A clean close frees everything.
    let (engine, _) = loaded("definePlugin({ ok() { return 1; } });");
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!(1));
    engine.close();
    assert_eq!(engine.memory_in_use(), 0);
}

#[test]
fn plugin_engine_cancel_while_javascript_runs() {
    let (engine, _) = engine_with(
        &[("main.js", "definePlugin({ spin() { for (;;) {} }, ok() { return 2; } });")],
        "main.js",
        32 * MB,
        20_000,
    );
    engine.load().unwrap();
    let e = engine.clone();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(150));
        e.cancel(7);
    });
    let t = Instant::now();
    assert_eq!(engine.call("/spin", "[]", vec![], 7, None).map(|_| ()), Err(EngineError::Cancelled));
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    stopper.join().unwrap();
    assert_eq!(engine.call("/ok", "[]", vec![], 7, None).unwrap().0, "2", "the id can be used again");
    engine.cancel(7); // it finished: nothing to cancel
    assert_eq!(engine.call("/ok", "[]", vec![], 7, None).unwrap().0, "2");
}

#[test]
fn plugin_engine_cancel_before_the_call_comes_is_kept() {
    // Stop and the call race from two threads: the cancel reaches the engine first.
    let (engine, _) = engine_with(
        &[("main.js", "definePlugin({ spin() { for (;;) {} }, ok() { return 2; } });")],
        "main.js",
        32 * MB,
        20_000,
    );
    engine.load().unwrap();
    engine.cancel(12345);
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!(2), "another call runs");
    let t = Instant::now();
    assert_eq!(engine.call("/spin", "[]", vec![], 12345, None).map(|_| ()), Err(EngineError::Cancelled));
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    assert_eq!(engine.call("/ok", "[]", vec![], 12345, None).unwrap().0, "2", "kept only until it came");
}

#[test]
fn plugin_engine_cancel_while_waiting_on_the_host() {
    let (engine, host) = loaded(
        r#"
        let seen = null;
        definePlugin({
          async wait() {
            try { await __hostAsync("hang", {}); } catch (e) { seen = [e instanceof ActionError, e.code]; throw e; }
          },
          seen() { return seen; },
        });
        "#,
    );
    let e = engine.clone();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        e.cancel(3);
    });
    assert_eq!(engine.call("/wait", "[]", vec![], 3, None).map(|_| ()), Err(EngineError::Cancelled));
    stopper.join().unwrap();
    assert_eq!(call(&engine, "/seen", json!([])).unwrap(), json!([true, "cancelled"]));
    // The host answering the cancelled call later is ignored, as is an unknown token.
    let token = host.tokens.lock().unwrap()[0];
    engine.resolve(token, true, "1", vec![]);
    engine.resolve(987654, true, "1", vec![]);
    assert_eq!(call(&engine, "/seen", json!([])).unwrap(), json!([true, "cancelled"]));
}

#[test]
fn plugin_engine_calls_interleave_at_awaits() {
    let (engine, host) = loaded(
        r#"
        let count = 0;
        definePlugin({
          async slow() { count++; const r = await __hostAsync("wait", { ms: 400, v: "slow" }); return [r.v, count]; },
          quick() { count++; return count; },
        });
        "#,
    );
    let e = engine.clone();
    let slow = thread::spawn(move || {
        let t = Instant::now();
        let r = e.call("/slow", "[]", vec![], 1, None).unwrap().0;
        (r, t.elapsed())
    });
    while host.log.lock().unwrap().is_empty() {
        thread::sleep(Duration::from_millis(5)); // until slow is waiting on the host
    }
    let t = Instant::now();
    assert_eq!(engine.call("/quick", "[]", vec![], 2, None).unwrap().0, "2");
    assert!(t.elapsed() < Duration::from_millis(350), "quick waited for slow: {:?}", t.elapsed());
    let (r, took) = slow.join().unwrap();
    assert_eq!(r, r#"["slow",2]"#);
    assert!(took >= Duration::from_millis(400));
}

#[test]
fn plugin_engine_many_threads_at_once() {
    let (engine, _) = loaded(
        r#"definePlugin({ async f(i) { const r = await __hostAsync("wait", { ms: 10, v: i }); return r.v * 2; } });"#,
    );
    let handles: Vec<_> = (0..16)
        .map(|i| {
            let e = engine.clone();
            thread::spawn(move || e.call("/f", &format!("[{i}]"), vec![], i, None).unwrap().0)
        })
        .collect();
    for (i, h) in handles.into_iter().enumerate() {
        assert_eq!(h.join().unwrap(), (i * 2).to_string());
    }
}

#[test]
fn plugin_engine_imports_only_its_own_files() {
    let files = [
        ("__ps/boot.js", r#"import "./runtime.js"; import "../plugin.js";"#),
        ("__ps/runtime.js", r#"const define = globalThis.definePlugin; globalThis.definePlugin = (d) => define({ ...d, wrapped: true });"#),
        ("plugin.js", r#"import { twice } from "./lib/util.js"; definePlugin({ f(x) { return twice(x); }, async g() { return (await import("./lib/util.js")).twice(5); } });"#),
        ("lib/util.js", r#"import { one } from "../shared.js"; export const twice = (x) => 2 * x * one;"#),
        ("shared.js", "export const one = 1;"),
        ("notes.txt", "not code"),
        ("broken.js", "this is not javascript"),
    ];
    let (engine, _) = engine_with(&files, "__ps/boot.js", 32 * MB, 2000);
    let decl: Value = serde_json::from_str(&engine.load().unwrap()).unwrap();
    assert_eq!(decl["wrapped"], true, "a runtime module can wrap definePlugin");
    assert_eq!(call(&engine, "/f", json!([4])).unwrap(), json!(8));
    assert_eq!(call(&engine, "/g", json!([])).unwrap(), json!(10));

    for (import, want) in [
        (r#"import "../outside.js";"#, "outside the plugin folder"),
        (r#"import "./missing.js";"#, "no file"),
        (r#"import "fs";"#, "relative path"),
        (r#"import "/abs.js";"#, "relative path"),
        (r#"import "./notes.txt";"#, "not a JavaScript module"),
        (r#"import "./broken.js";"#, "SyntaxError"),
        (r#"import "./lib/../../x.js";"#, "outside the plugin folder"),
    ] {
        let mut with_main = files.to_vec();
        with_main.push(("main.js", import));
        let (engine, _) = engine_with(&with_main, "main.js", 32 * MB, 2000);
        match engine.load() {
            Err(EngineError::Thrown { message, .. }) => assert!(message.contains(want), "{import}: {message}"),
            other => panic!("{import}: {other:?}"),
        }
    }
    let (engine, _) = engine_with(&[("../main.js", "definePlugin({})")], "../main.js", 32 * MB, 2000);
    assert!(matches!(engine.load(), Err(EngineError::Thrown { .. })), "file names can't leave the folder");
}

#[test]
fn plugin_engine_no_compiler_timers_or_host_globals() {
    let (engine, _) = loaded(
        r#"
        const tries = {
          eval: () => eval("1 + 1"),
          indirectEval: () => (0, globalThis.eval)("1 + 1"),
          Function: () => new Function("return 1")(),
          ctor: () => (function () {}).constructor("return 1")(),
          asyncCtor: () => (async function () {}).constructor("return 1"),
          genCtor: () => (function* () {}).constructor("yield 1"),
        };
        definePlugin({
          tries() {
            const out = {};
            for (const [k, f] of Object.entries(tries)) {
              try { out[k] = "ran: " + f(); } catch (e) { out[k] = e.name + ": " + e.message; }
            }
            return out;
          },
          globals() { return Object.getOwnPropertyNames(globalThis).sort(); },
          regexp() { return new RegExp("a+b").test("caab"); },
        });
        "#,
    );
    let tries = call(&engine, "/tries", json!([])).unwrap();
    for (k, v) in tries.as_object().unwrap() {
        assert_eq!(v, "TypeError: eval is not supported", "{k}");
    }
    let globals: Vec<String> = serde_json::from_value(call(&engine, "/globals", json!([])).unwrap()).unwrap();
    println!("plugin globals: {}", globals.join(" "));
    for absent in [
        "setTimeout", "setInterval", "queueMicrotask", "performance", "InternalError", "console", "print", "std", "os",
        "navigator", "SharedArrayBuffer", "Atomics",
    ] {
        assert!(!globals.contains(&absent.to_string()), "{absent} is a global");
    }
    for present in ["definePlugin", "ActionError", "__host", "__hostAsync", "JSON", "Promise", "Uint8Array", "Map", "Date", "Proxy", "WeakRef",
        "TextEncoder", "TextDecoder", "atob", "btoa"] {
        assert!(globals.contains(&present.to_string()), "{present} is missing");
    }
    assert_eq!(call(&engine, "/regexp", json!([])).unwrap(), json!(true));
}

#[test]
fn plugin_engine_reentrant_call_fails_instead_of_deadlocking() {
    let (engine, _) = loaded(r#"definePlugin({ f() { return __host("reenter", {}); } });"#);
    assert_eq!(engine.call("/f", "[]", vec![], 1, None).unwrap().0, json!("Err(Reentrant)").to_string());
}

#[test]
fn plugin_engine_close_fails_calls_in_flight() {
    let (engine, _) = loaded(r#"definePlugin({ async wait() { await __hostAsync("hang", {}); } });"#);
    let e = engine.clone();
    let waiting = thread::spawn(move || e.call("/wait", "[]", vec![], 1, None));
    thread::sleep(Duration::from_millis(100));
    engine.close();
    assert_eq!(waiting.join().unwrap(), Err(EngineError::Dead));
    assert_eq!(call(&engine, "/wait", json!([])), Err(EngineError::Dead));
}

#[test]
fn plugin_engine_close_interrupts_running_javascript() {
    let (engine, _) = engine_with(&[("main.js", "definePlugin({ spin() { for (;;) {} } });")], "main.js", 32 * MB, 60_000);
    engine.load().unwrap();
    let e = engine.clone();
    let spinning = thread::spawn(move || e.call("/spin", "[]", vec![], 1, None));
    thread::sleep(Duration::from_millis(100));
    let t = Instant::now();
    engine.close();
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert_eq!(spinning.join().unwrap().map(|_| ()), Err(EngineError::Dead));
}

#[test]
fn plugin_engine_regular_expressions_work_in_literals_and_at_run_time() {
    let (engine, _) = loaded(
        r#"
        const words = /^([a-z]+)-(\d+)$/i;
        definePlugin({
          id: "re",
          split(s) { const m = words.exec(s); return m ? [m[1], Number(m[2])] : null; },
          made(p, s) { return new RegExp(p, "g").test(s); },
          swap(s) { return s.replace(/(\w+) (\w+)/, "$2 $1"); },
        });
        "#,
    );
    assert_eq!(call(&engine, "/split", json!(["Knight-12"])).unwrap(), json!(["Knight", 12]));
    assert_eq!(call(&engine, "/split", json!(["no"])).unwrap(), json!(null));
    assert_eq!(call(&engine, "/made", json!(["b+", "abbbc"])).unwrap(), json!(true));
    assert_eq!(call(&engine, "/swap", json!(["hello world"])).unwrap(), json!("world hello"));
    match call(&engine, "/made", json!(["(", "x"])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("SyntaxError"), "{message}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn plugin_engine_text_encoding_and_base64() {
    let (engine, _) = loaded(
        r#"
        const name = (f) => { try { f(); return "none"; } catch (e) { return e.name; } };
        definePlugin({
          f() {
            const enc = new TextEncoder();
            const dec = new TextDecoder();
            const bytes = enc.encode("aé€😀");
            return {
              bytes: Array.from(bytes), back: dec.decode(bytes), fromBuffer: dec.decode(bytes.buffer),
              lone: Array.from(enc.encode("\uD800x")),
              broken: dec.decode(new Uint8Array([0x61, 0xE2, 0x82, 0x62, 0xFF])),
              bom: dec.decode(new Uint8Array([0xEF, 0xBB, 0xBF, 0x41])),
              into: enc.encodeInto("héllo", new Uint8Array(3)), encoding: dec.encoding,
              fatal: name(() => new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array([0xC3]))),
              latin1: name(() => new TextDecoder("latin1")),
              b64: btoa("helloÿ"), raw: atob(" aGVs bG//\n"), padded: atob("YQ=="),
              wide: name(() => btoa("€")), notBase64: name(() => atob("a")),
            };
          },
        });
        "#,
    );
    assert_eq!(
        call(&engine, "/f", json!([])).unwrap(),
        json!({
            "bytes": [0x61, 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80], "back": "aé€😀", "fromBuffer": "aé€😀",
            "lone": [0xEF, 0xBF, 0xBD, 0x78], "broken": "a\u{FFFD}b\u{FFFD}", "bom": "A",
            "into": {"read": 2, "written": 3}, "encoding": "utf-8", "fatal": "TypeError", "latin1": "RangeError",
            "b64": "aGVsbG//", "raw": "hello\u{FF}", "padded": "a",
            "wide": "InvalidCharacterError", "notBase64": "InvalidCharacterError",
        })
    );
}

#[test]
fn plugin_engine_wasm_pure_compute_roundtrip() {
    // Module with linear memory, bump allocator, stateful global (to prove fresh store per call),
    // xor transform export, and a bit-63 error export.
    let wasm = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 1)
          (global $heap (mut i32) (i32.const 1024))
          (global $calls (mut i32) (i32.const 0))

          (func (export "alloc") (param $n i32) (result i32)
            (local $p i32)
            (local.set $p (global.get $heap))
            (global.set $heap (i32.add (local.get $p) (local.get $n)))
            (local.get $p))

          ;; XOR each input byte with (opts[0] + calls), then increment $calls.
          ;; Because each call uses a fresh Store, $calls is always 0.
          (func (export "xor_bytes") (param $in_ptr i32) (param $in_len i32) (param $o_ptr i32) (param $o_len i32) (result i64)
            (local $key i32)
            (local $i i32)
            (local $out i32)
            (if (i32.gt_u (local.get $o_len) (i32.const 0))
              (then (local.set $key (i32.load8_u (local.get $o_ptr)))))
            (local.set $key (i32.add (local.get $key) (global.get $calls)))
            (global.set $calls (i32.add (global.get $calls) (i32.const 1)))
            (local.set $out (global.get $heap))
            (global.set $heap (i32.add (local.get $out) (local.get $in_len)))
            (block $done
              (loop $lp
                (br_if $done (i32.ge_u (local.get $i) (local.get $in_len)))
                (i32.store8
                  (i32.add (local.get $out) (local.get $i))
                  (i32.xor
                    (i32.load8_u (i32.add (local.get $in_ptr) (local.get $i)))
                    (local.get $key)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $lp)))
            (i64.or
              (i64.shl (i64.extend_i32_u (local.get $in_len)) (i64.const 32))
              (i64.extend_i32_u (local.get $out))))

          (data (i32.const 64) "bad input")
          (func (export "fail_msg") (param i32 i32 i32 i32) (result i64)
            (i64.or
              (i64.const -9223372036854775808) ;; bit 63 = error
              (i64.or
                (i64.shl (i64.const 9) (i64.const 32))
                (i64.const 64))))
        )
        "#,
    )
    .unwrap();

    let (engine, _) = loaded(
        r#"
        definePlugin({
          load(bytes) {
            const before = __wasmHas("xor.wasm");
            __wasmCompile("xor.wasm", bytes);
            return { before, after: __wasmHas("xor.wasm") };
          },
          run(input, opts) {
            return __wasmCall("xor.wasm", "xor_bytes", input, opts);
          },
          fail() {
            return __wasmCall("xor.wasm", "fail_msg", new Uint8Array(0), "");
          },
          dropMod() {
            return __wasmDrop("xor.wasm");
          }
        });
        "#,
    );

    let (j, _) = engine.call("/load", r#"[{"$buf":0}]"#, vec![wasm], 1, None).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&j).unwrap(), json!({"before": false, "after": true}));

    let input = vec![10u8, 20, 30, 40];
    let key = b'A';
    let expected: Vec<u8> = input.iter().map(|b| b ^ key).collect();

    // Call twice to verify fresh Store (global $calls resets to 0 on every call).
    for id in [2u64, 3u64] {
        let (j, bufs) = engine
            .call("/run", r#"[{"$buf":0},"A"]"#, vec![input.clone()], id, None)
            .unwrap();
        assert_eq!(serde_json::from_str::<Value>(&j).unwrap(), json!({"$buf": 0}));
        assert_eq!(bufs[0], expected);
    }

    match call(&engine, "/fail", json!([])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("bad input"), "{message}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(call(&engine, "/dropMod", json!([])).unwrap(), json!(true));
}

#[test]
fn plugin_engine_wasm_rejects_imports() {
    let wasi = wat::parse_str(
        r#"
        (module
          (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
        )
        "#,
    )
    .unwrap();
    let (engine, _) = loaded(r#"definePlugin({ load(b) { __wasmCompile("bad.wasm", b); } });"#);
    match engine.call("/load", r#"[{"$buf":0}]"#, vec![wasi], 1, None) {
        Err(EngineError::Thrown { message, .. }) => {
            assert!(message.contains("wasi_snapshot_preview1.fd_write"), "{message}");
            assert!(message.contains("zero imports"), "{message}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn plugin_engine_wasm_memory_limit_enforced() {
    // Module 1: declares 16385 pages (1 GiB + 64 KiB) initial memory, one page past the limit.
    let too_big_init = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 16385)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
          (func (export "noop") (param i32 i32 i32 i32) (result i64) (i64.const 0))
        )
        "#,
    )
    .unwrap();
    // Module 2: tries to grow memory past 1 GiB at runtime.
    let grow_oom = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 1)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
          (func (export "grow") (param i32 i32 i32 i32) (result i64)
            (if (i32.eq (memory.grow (i32.const 16384)) (i32.const -1))
              (then (unreachable)))
            (i64.const 0))
        )
        "#,
    )
    .unwrap();

    // Module 3: uses 10 MiB of memory, more than the JavaScript heap below, and returns 8 MiB of it.
    let big_output = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 160)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
          (func (export "fill") (param i32 i32 i32 i32) (result i64)
            (i64.shl (i64.const 8388608) (i64.const 32)))
        )
        "#,
    )
    .unwrap();

    // A 4 MiB JavaScript heap: WASM memory has its own limit, but its output must fit in the heap.
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              load(name, bytes) { __wasmCompile(name, bytes); },
              run(name, exp) { return __wasmCall(name, exp, new Uint8Array(0), ""); },
              ok() { return "alive"; }
            });
            "#,
        )],
        "main.js",
        4 * MB,
        2000,
    );
    engine.load().unwrap();
    engine.call("/load", r#"["big.wasm",{"$buf":0}]"#, vec![too_big_init], 1, None).unwrap();
    engine.call("/load", r#"["grow.wasm",{"$buf":0}]"#, vec![grow_oom], 2, None).unwrap();
    engine.call("/load", r#"["out.wasm",{"$buf":0}]"#, vec![big_output], 3, None).unwrap();
    match call(&engine, "/run", json!(["out.wasm", "fill"])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("larger than the plugin's memory"), "{message}"),
        other => panic!("{other:?}"),
    }

    match call(&engine, "/run", json!(["big.wasm", "noop"])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("memory limit"), "{message}"),
        other => panic!("{other:?}"),
    }
    match call(&engine, "/run", json!(["grow.wasm", "grow"])) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("memory limit"), "{message}"),
        other => panic!("{other:?}"),
    }
    // Engine stays alive and healthy after clean WASM Store drop.
    assert!(!engine.is_dead());
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!("alive"));
}

#[test]
fn plugin_engine_wasm_infinite_loop_hits_time_limit_and_cannot_be_caught() {
    let spinner = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 1)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
          (func (export "spin") (param i32 i32 i32 i32) (result i64)
            (loop $l (br $l))
            (i64.const 0))
        )
        "#,
    )
    .unwrap();

    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              load(b) { __wasmCompile("spin.wasm", b); },
              spin() { return __wasmCall("spin.wasm", "spin", new Uint8Array(0), ""); },
              swallow() {
                try { __wasmCall("spin.wasm", "spin", new Uint8Array(0), ""); }
                catch (e) { return "swallowed"; }
                return "done";
              },
              ok() { return 42; }
            });
            "#,
        )],
        "main.js",
        32 * MB,
        150,
    );
    engine.load().unwrap();
    engine.call("/load", r#"[{"$buf":0}]"#, vec![spinner], 1, None).unwrap();

    let t = Instant::now();
    assert_eq!(engine.call("/spin", "[]", vec![], 2, Some(150)).map(|_| ()), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_secs(2), "spin timeout took {:?}", t.elapsed());

    // Even wrapped in JS try/catch, timeout cannot be swallowed.
    let t = Instant::now();
    assert_eq!(engine.call("/swallow", "[]", vec![], 3, Some(150)).map(|_| ()), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_secs(2), "swallow timeout took {:?}", t.elapsed());

    // Engine keeps working after a timed-out WASM call.
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!(42));
}

#[test]
fn plugin_engine_wasm_infinite_loop_cancelled_by_stop_and_close() {
    let spinner = wat::parse_str(
        r#"
        (module
          (memory (export "memory") 1)
          (func (export "alloc") (param i32) (result i32) (i32.const 16))
          (func (export "spin") (param i32 i32 i32 i32) (result i64)
            (loop $l (br $l))
            (i64.const 0))
        )
        "#,
    )
    .unwrap();

    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              load(b) { __wasmCompile("spin.wasm", b); },
              spin() { return __wasmCall("spin.wasm", "spin", new Uint8Array(0), ""); },
              ok() { return "still ok"; }
            });
            "#,
        )],
        "main.js",
        32 * MB,
        60_000,
    );
    engine.load().unwrap();
    engine.call("/load", r#"[{"$buf":0}]"#, vec![spinner], 1, None).unwrap();

    // Test Stop-button cancel.
    let e = engine.clone();
    let h = thread::spawn(move || e.call("/spin", "[]", vec![], 10, None));
    thread::sleep(Duration::from_millis(80));
    let t = Instant::now();
    engine.cancel(10);
    assert_eq!(h.join().unwrap().map(|_| ()), Err(EngineError::Cancelled));
    assert!(t.elapsed() < Duration::from_millis(500), "cancel took {:?}", t.elapsed());
    assert_eq!(call(&engine, "/ok", json!([])).unwrap(), json!("still ok"));

    // Test close() interrupting an active WASM loop.
    let e = engine.clone();
    let h = thread::spawn(move || e.call("/spin", "[]", vec![], 11, None));
    thread::sleep(Duration::from_millis(80));
    let t = Instant::now();
    engine.close();
    assert_eq!(h.join().unwrap().map(|_| ()), Err(EngineError::Dead));
    assert!(t.elapsed() < Duration::from_secs(2), "close took {:?}", t.elapsed());
}

#[test]
fn plugin_engine_wasm_loaded_modules_share_one_size_budget() {
    // A valid module padded with a custom section to `size` bytes.
    fn padded(size: usize) -> Vec<u8> {
        let mut wasm = wat::parse_str(
            r#"(module (memory (export "memory") 1) (func (export "alloc") (param i32) (result i32) (i32.const 16)))"#,
        )
        .unwrap();
        let payload = size - wasm.len() - 1 - 5 - 2; // id, 5-byte LEB length, name length + name
        let mut len = (payload + 2) as u32;
        wasm.push(0);
        for i in 0..5 {
            wasm.push((len & 0x7f) as u8 | if i < 4 { 0x80 } else { 0 });
            len >>= 7;
        }
        wasm.extend_from_slice(&[1, b'p']);
        wasm.resize(size, 0);
        wasm
    }
    let size = 33 * MB; // two are past the 64 MB budget
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              load(name, bytes) { __wasmCompile(name, bytes); return true; },
              drop(name) { return __wasmDrop(name); },
            });
            "#,
        )],
        "main.js",
        160 * MB,
        10_000,
    );
    engine.load().unwrap();
    let load = |name: &str, id: u64| {
        engine.call("/load", &format!(r#"["{name}",{{"$buf":0}}]"#), vec![padded(size)], id, None)
    };
    assert!(load("a.wasm", 1).is_ok());
    assert!(load("a.wasm", 2).is_ok(), "reloading a module replaces its own share");
    match load("b.wasm", 3) {
        Err(EngineError::Thrown { message, .. }) => assert!(message.contains("may total at most 64 MB"), "{message}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(call(&engine, "/drop", json!(["a.wasm"])).unwrap(), json!(true));
    assert!(load("b.wasm", 4).is_ok(), "dropping a module frees its share");
}

#[test]
fn plugin_engine_host_budget_scales_with_budget_ms() {
    // Default engine limit is short (120 ms), so a 260 ms sync host call fails under the default
    // limit, but succeeds when a long budget (1500 ms) is passed via budget_ms.
    let (engine, _) = engine_with(
        &[(
            "main.js",
            r#"
            definePlugin({
              slowSync(ms) { return __host("slow", { ms }); },
            });
            "#,
        )],
        "main.js",
        32 * MB,
        120,
    );
    engine.load().unwrap();

    // Default limit (120 ms) expires on a 260 ms sync host call
    assert_eq!(
        engine.call("/slowSync", "[260]", vec![], 1, None).map(|_| ()),
        Err(EngineError::TimeLimit)
    );

    // Explicit long budget (1500 ms) scales CallRec.host_left as well, so the exact same call succeeds
    let (res, _) = engine.call("/slowSync", "[260]", vec![], 2, Some(1500)).unwrap();
    assert_eq!(res, "\"slept\"");

    // A budget shorter than the engine's limit bounds the call's JavaScript only: its time in sync
    // host functions keeps the engine's limit (the host budget is max(budget, limit)).
    let (long_engine, _) = engine_with(
        &[(
            "main.js",
            r#"definePlugin({
              slowSync(ms) { return __host("slow", { ms }); },
              spin() { for (;;) {} },
            });"#,
        )],
        "main.js",
        32 * MB,
        2000,
    );
    long_engine.load().unwrap();
    let (res, _) = long_engine.call("/slowSync", "[220]", vec![], 1, Some(60)).unwrap();
    assert_eq!(res, "\"slept\"");
    let t = Instant::now();
    assert_eq!(long_engine.call("/spin", "[]", vec![], 2, Some(60)).map(|_| ()), Err(EngineError::TimeLimit));
    assert!(t.elapsed() < Duration::from_millis(1000), "{:?}", t.elapsed());
}

#[test]
fn plugin_engine_reports_calls_waiting_on_the_host() {
    let (engine, _) = loaded(
        r#"
        definePlugin({
          async waitHost(ms) { await __hostAsync("wait", { ms }); return "answered"; },
          async waitNothing() { await new Promise(() => {}); },
          async hang() { await __hostAsync("hang", {}); },
        });
        "#,
    );
    // Waiting on an async host call: reported while it is pending, not after.
    let e = engine.clone();
    let h = thread::spawn(move || e.call("/waitHost", "[300]", vec![], 21, None));
    let t = Instant::now();
    let mut seen = false;
    while t.elapsed() < Duration::from_millis(250) {
        seen |= engine.waiting_on_host(21);
        thread::sleep(Duration::from_millis(10));
    }
    assert!(seen, "a call awaiting the host waits on the host");
    assert_eq!(h.join().unwrap().unwrap().0, "\"answered\"");
    assert!(!engine.waiting_on_host(21), "answered: it waits no more");

    // Awaiting a promise nothing settles: not waiting on the host (the host bounds that time).
    let e = engine.clone();
    let h = thread::spawn(move || e.call("/waitNothing", "[]", vec![], 22, None));
    thread::sleep(Duration::from_millis(100));
    assert!(!engine.waiting_on_host(22));
    engine.cancel(22);
    assert_eq!(h.join().unwrap().map(|_| ()), Err(EngineError::Cancelled));

    // A cancelled call's pending host calls are abandoned: it waits no more.
    let e = engine.clone();
    let h = thread::spawn(move || e.call("/hang", "[]", vec![], 23, None));
    let t = Instant::now();
    while !engine.waiting_on_host(23) && t.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(engine.waiting_on_host(23));
    engine.cancel(23);
    assert_eq!(h.join().unwrap().map(|_| ()), Err(EngineError::Cancelled));
    assert!(!engine.waiting_on_host(23));
}

#[test]
fn plugin_engine_action_error_string_shorthand_and_internal_status() {
    let (engine, _) = loaded(
        r#"
        definePlugin({
          shorthand() { throw new ActionError("Missing item.", "not_found"); },
          shorthandInternal() { throw new ActionError("Kernel crashed.", "internal"); },
          shorthandEmpty() { throw new ActionError("Fallback code.", ""); },
          withStatus() { throw new ActionError("Internal boom.", { code: "internal", status: 500, field: "mesh" }); },
          statusOnly() { throw new ActionError("Gone.", { status: 410 }); },
          circularFix() {
            const cyc = {};
            cyc.self = cyc;
            throw new ActionError("Bad fix.", { code: "internal", status: 503, field: "cfg", fix: cyc });
          },
        });
        "#,
    );

    match call(&engine, "/shorthand", json!([])) {
        Err(EngineError::Thrown { message, json: Some(j), .. }) => {
            assert_eq!(message, "Missing item.");
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Missing item.", "code": "not_found"})
            );
        }
        other => panic!("shorthand: {other:?}"),
    }

    match call(&engine, "/shorthandInternal", json!([])) {
        Err(EngineError::Thrown { message, json: Some(j), .. }) => {
            assert_eq!(message, "Kernel crashed.");
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Kernel crashed.", "code": "internal"})
            );
        }
        other => panic!("shorthandInternal: {other:?}"),
    }

    match call(&engine, "/shorthandEmpty", json!([])) {
        Err(EngineError::Thrown { json: Some(j), .. }) => {
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Fallback code.", "code": "bad_request"})
            );
        }
        other => panic!("shorthandEmpty: {other:?}"),
    }

    match call(&engine, "/withStatus", json!([])) {
        Err(EngineError::Thrown { json: Some(j), .. }) => {
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Internal boom.", "code": "internal", "field": "mesh", "status": 500})
            );
        }
        other => panic!("withStatus: {other:?}"),
    }

    match call(&engine, "/statusOnly", json!([])) {
        Err(EngineError::Thrown { json: Some(j), .. }) => {
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Gone.", "code": "bad_request", "status": 410})
            );
        }
        other => panic!("statusOnly: {other:?}"),
    }

    match call(&engine, "/circularFix", json!([])) {
        Err(EngineError::Thrown { json: Some(j), .. }) => {
            assert_eq!(
                serde_json::from_str::<Value>(&j).unwrap(),
                json!({"message": "Bad fix.", "code": "internal", "field": "cfg", "status": 503})
            );
        }
        other => panic!("circularFix: {other:?}"),
    }
}

#[test]
fn plugin_engine_nd_binary_descriptors_all_11_dtypes() {
    use crate::{NdBuffer, NdDtype, ALL_DTYPES};

    let (engine, _) = loaded(
        r#"
        definePlugin({
          roundtripAll(items) {
            return items.map((item) => {
              const dt = item.$nd.dtype;
              const ab = item.data;
              if (!(ab instanceof ArrayBuffer)) throw new Error("expected ArrayBuffer for " + dt);
              // Verify JS typed array views can wrap and pass back raw bytes for every dtype
              let view;
              switch (dt) {
                case "uint8": view = new Uint8Array(ab); break;
                case "int8": view = new Int8Array(ab); break;
                case "uint16": view = new Uint16Array(ab); break;
                case "int16": view = new Int16Array(ab); break;
                case "uint32": view = new Uint32Array(ab); break;
                case "int32": view = new Int32Array(ab); break;
                case "int64": view = new BigInt64Array(ab); break;
                case "float16": view = new Uint16Array(ab); break;
                case "float32": view = new Float32Array(ab); break;
                case "float64": view = new Float64Array(ab); break;
                case "bool": view = new Uint8Array(ab); break;
                default: throw new Error("unexpected dtype " + dt);
              }
              return { $nd: item.$nd, data: view };
            });
          },
        });
        "#,
    );

    assert_eq!(ALL_DTYPES.len(), 11);
    let mut bufs: Buffers = Vec::new();
    let mut wire_items = Vec::new();
    let mut originals = Vec::new();

    for (i, &dt) in ALL_DTYPES.iter().enumerate() {
        let shape = vec![2usize, 3usize];
        let nbytes = 6 * dt.item_size();
        let data: Vec<u8> = (0..nbytes)
            .map(|k| if dt == NdDtype::Bool { (k % 2) as u8 } else { ((i * 17 + k) & 0xFF) as u8 })
            .collect();
        let nd = NdBuffer::new(dt, shape, data).unwrap();
        wire_items.push(nd.to_wire_json(&mut bufs));
        originals.push(nd);
    }

    let args_json = json!([wire_items]).to_string();
    let (out_json, out_bufs) = engine.call("/roundtripAll", &args_json, bufs, 1, None).unwrap();
    let out_arr = serde_json::from_str::<Value>(&out_json).unwrap();
    let items = out_arr.as_array().unwrap();
    assert_eq!(items.len(), ALL_DTYPES.len());

    for (orig, item) in originals.iter().zip(items.iter()) {
        let decoded = NdBuffer::from_wire_json(item, &out_bufs).unwrap();
        assert_eq!(&decoded, orig, "mismatch for dtype {}", orig.dtype.as_str());
    }

    // The consuming variants move the bytes instead of copying them, and a buffer goes once.
    let nd = NdBuffer::new(NdDtype::Uint16, vec![2], vec![1, 2, 3, 4]).unwrap();
    let ptr = nd.data.as_ptr();
    let mut moved: Buffers = Vec::new();
    let wire = nd.into_wire_json(&mut moved);
    assert_eq!(moved[0].as_ptr(), ptr, "into_wire_json moves the bytes");
    let back = NdBuffer::take_from_wire_json(&wire, &mut moved).unwrap();
    assert_eq!(back.data.as_ptr(), ptr, "take_from_wire_json moves them back");
    assert!(moved[0].is_empty());
    let again = NdBuffer::take_from_wire_json(&wire, &mut moved).unwrap_err();
    assert!(again.contains("already used"), "{again}");
    let mut short: Buffers = vec![vec![0u8; 3]];
    assert!(NdBuffer::take_from_wire_json(&wire, &mut short).unwrap_err().contains("expects 4 bytes"));
    assert!(NdBuffer::take_from_wire_json(&wire, &mut Vec::new()).unwrap_err().contains("out of range"));

    // Validation catches wrong byte lengths and unsupported dtypes
    assert!(NdBuffer::new(NdDtype::Float16, vec![2, 2], vec![0u8; 7]).is_err());
    assert!(NdBuffer::new(NdDtype::Int64, vec![1], vec![0u8; 4]).is_err());
    assert!(NdBuffer::from_wire_json(&json!({"$nd": {"dtype": "complex64", "shape": [1]}, "data": {"$buf": 0}}), &[vec![0; 8]]).is_err());
}
