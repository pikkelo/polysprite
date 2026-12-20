use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::{Buffers, Engine, EngineError, Host, HostError};

const MIB: usize = 1024 * 1024;
const FIXTURE: &str = include_str!("../../../../../tests/nd/numpy_cases.json");

#[derive(Default)]
struct TestHost {
    engine: Mutex<Weak<Engine>>,
    waits: Mutex<Vec<(u64, u64)>>,
}

impl Host for TestHost {
    fn call(
        &self,
        name: &str,
        _: u64,
        _: &str,
        _: Buffers,
    ) -> Result<(String, Buffers), HostError> {
        Err(HostError {
            message: format!("Unexpected host call: {name}"),
            json: None,
        })
    }

    fn is_async(&self, name: &str) -> bool {
        name == "wait"
    }

    fn start(&self, _: &str, call: u64, _: &str, _: Buffers, token: u64) {
        self.waits.lock().unwrap().push((call, token));
    }
}

fn loaded(source: String, memory: usize, nd_limit: usize) -> (Arc<Engine>, Arc<TestHost>) {
    let host = Arc::new(TestHost::default());
    let files = HashMap::from([("main.js".to_string(), source)]);
    let engine = Arc::new(Engine::with_nd_limit(
        "nd-test",
        files,
        "main.js",
        memory,
        nd_limit,
        10_000,
        host.clone(),
    ));
    *host.engine.lock().unwrap() = Arc::downgrade(&engine);
    engine.load().unwrap();
    (engine, host)
}

fn unhex(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks_exact(2)
        .map(|x| u8::from_str_radix(std::str::from_utf8(x).unwrap(), 16).unwrap())
        .collect()
}

fn input(v: &Value, buffers: &mut Buffers) -> Value {
    if let Some(hex) = v["hex"].as_str() {
        let i = buffers.len();
        buffers.push(unhex(hex));
        return json!({ "dtype": v["dtype"], "shape": v["shape"], "data": { "$buf": i } });
    }
    v.clone()
}

fn compare(got: &Value, want: &Value, buffers: &Buffers, tolerance: u64) -> Result<(), String> {
    if let Some(expected) = want.as_array() {
        let values = got
            .as_array()
            .ok_or_else(|| format!("Expected list, got {got}"))?;
        if values.len() != expected.len() {
            return Err(format!(
                "Expected {} items, got {}",
                expected.len(),
                values.len()
            ));
        }
        for (v, e) in values.iter().zip(expected) {
            compare(v, e, buffers, tolerance)?;
        }
        return Ok(());
    }
    if let Some(hex) = want["hex"].as_str() {
        if got["dtype"] != want["dtype"] || got["shape"] != want["shape"] {
            return Err(format!(
                "Expected {} {}, got {} {}",
                want["dtype"], want["shape"], got["dtype"], got["shape"]
            ));
        }
        let index = got["data"]["$buf"]
            .as_u64()
            .ok_or("Missing typed array output buffer")? as usize;
        let got = &buffers[index];
        let want_bytes = unhex(hex);
        if got.len() != want_bytes.len() {
            return Err("Output byte size differs.".into());
        }
        let dtype = want["dtype"].as_str().unwrap();
        let width = match dtype {
            "float16" => 2,
            "float32" => 4,
            "float64" => 8,
            _ => 0,
        };
        if width == 0 {
            if got != &want_bytes {
                return Err(format!("Expected bytes {want_bytes:02x?}, got {got:02x?}"));
            }
        } else {
            for (i, (a, b)) in got
                .chunks_exact(width)
                .zip(want_bytes.chunks_exact(width))
                .enumerate()
            {
                let (a, ba) = float(a);
                let (b, bb) = float(b);
                let near = a.is_finite()
                    && b.is_finite()
                    && a.is_sign_negative() == b.is_sign_negative()
                    && ba.abs_diff(bb) <= tolerance;
                if ba != bb && !(a.is_nan() && b.is_nan()) && !near {
                    return Err(format!("Element {i} expected {b:?} ({bb:x}), got {a:?} ({ba:x}); tolerance {tolerance} ULP"));
                }
            }
        }
    } else if let (Some(a), Some(b)) = (got.as_f64(), want.as_f64()) {
        if a != b
            && !(tolerance > 0
                && (a - b).abs() <= b.abs().max(1.0) * f32::EPSILON as f64 * tolerance as f64)
        {
            return Err(format!("Expected {want}, got {got}"));
        }
    } else if got != want {
        return Err(format!("Expected {want}, got {got}"));
    }
    Ok(())
}

fn float(bytes: &[u8]) -> (f64, u64) {
    match bytes.len() {
        2 => {
            let b = u16::from_le_bytes(bytes.try_into().unwrap());
            (half::f16::from_bits(b).to_f64(), b as u64)
        }
        4 => {
            let b = u32::from_le_bytes(bytes.try_into().unwrap());
            (f32::from_bits(b) as f64, b as u64)
        }
        8 => {
            let b = u64::from_le_bytes(bytes.try_into().unwrap());
            (f64::from_bits(b), b)
        }
        _ => unreachable!(),
    }
}

#[test]
fn nd_numpy_fixture_in_quickjs() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    let expressions = cases
        .iter()
        .map(|c| format!("(a,b,c,d) => ({})", c["js"].as_str().unwrap()))
        .collect::<Vec<_>>()
        .join(",\n");
    let source = format!(
        r#"
        const nd = globalThis.__nd;
        const cases = [{expressions}];
        function unpack(x) {{
          if (x?.dtype) return nd.frombuffer(new Uint8Array(x.data), x.dtype, x.shape);
          if (x?.special) return Number(x.special);
          return x;
        }}
        function pack(x) {{
          if (x?.toTyped) return {{dtype:x.dtype, shape:x.shape, data:x.toTyped()}};
          if (Array.isArray(x)) return x.map(pack);
          if (Object.is(x,-0)) return {{special:"-0"}};
          if (typeof x === "number" && !Number.isFinite(x)) return {{special:String(x)}};
          return x;
        }}
        definePlugin({{run(i, values) {{ return pack(cases[i](...values.map(unpack))); }}}});
    "#
    );
    let (engine, _) = loaded(source, 64 * MIB, 64 * MIB);
    let mut failures = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let mut buffers = Vec::new();
        let inputs: Vec<_> = c["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| input(x, &mut buffers))
            .collect();
        let args = json!([i, inputs]).to_string();
        let result = engine.call("/run", &args, buffers, i as u64 + 1, None);
        let status = match result {
            Err(EngineError::Thrown { .. }) if c["error"] == true => Ok(()),
            Err(err) => Err(err.to_string()),
            Ok((got, _)) if c["error"] == true => Err(format!("Expected an error, got {got}")),
            Ok((got, buffers)) => compare(
                &serde_json::from_str(&got).unwrap(),
                &c["want"],
                &buffers,
                c["ulp"].as_u64().unwrap_or(0),
            ),
        };
        if let Err(err) = status {
            failures.push(format!("Case {i} {}: {err}", c["js"]));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} NumPy {} cases failed:\n{}",
        failures.len(),
        cases.len(),
        fixture["numpy"],
        failures.join("\n")
    );
}

fn invoke(engine: &Engine, name: &str, id: u64) -> Result<Value, EngineError> {
    engine
        .call(name, "[]", vec![], id, None)
        .map(|(json, _)| serde_json::from_str(&json).unwrap())
}

fn wait_token(host: &TestHost, id: u64) -> u64 {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(&(_, token)) = host
            .waits
            .lock()
            .unwrap()
            .iter()
            .find(|&&(call, _)| call == id)
        {
            return token;
        }
        assert!(
            Instant::now() < deadline,
            "Call {id} failed to reach the async host."
        );
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn nd_lifetime_and_budget_follow_overlapping_invocations() {
    let (engine, host) = loaded(r#"
        const nd = globalThis.__nd;
        let saved;
        definePlugin({
          async pending() { saved = nd.ones(100, 'uint8'); await __hostAsync('wait', {}); return saved.sum(); },
          foreign() { return saved.shape; },
          allocate() { return nd.ones(100, 'uint8').sum(); },
          returnArray() { return { value: nd.array(1) }; },
          tooMany() { nd.zeros(134217729,'uint8'); },
          tooMuch() { nd.zeros(150,'uint8'); },
          readonly() { nd.ones(1).broadcastTo([2]).set('...', 3); },
        });
    "#.to_string(), 16*MIB, 128);
    let in_flight = engine.clone();
    let thread = thread::spawn(move || invoke(&in_flight, "/pending", 1));
    let token = wait_token(&host, 1);
    assert!(invoke(&engine, "/foreign", 2)
        .unwrap_err()
        .to_string()
        .contains("different call"));
    match invoke(&engine, "/allocate", 3) {
        Err(EngineError::Thrown {
            json: Some(json), ..
        }) => assert!(json.contains("nd_limit"), "{json}"),
        other => panic!("Expected allocation error, got {other:?}"),
    }
    engine.resolve(token, true, "null", vec![]);
    assert_eq!(thread.join().unwrap().unwrap(), json!(100));
    assert!(invoke(&engine, "/foreign", 4)
        .unwrap_err()
        .to_string()
        .contains("ended"));
    assert_eq!(invoke(&engine, "/allocate", 5).unwrap(), json!(100));
    assert!(invoke(&engine, "/returnArray", 6)
        .unwrap_err()
        .to_string()
        .contains(".toTyped()"));
    assert!(invoke(&engine, "/tooMany", 7)
        .unwrap_err()
        .to_string()
        .contains("element limit"));
    assert!(invoke(&engine, "/tooMuch", 8)
        .unwrap_err()
        .to_string()
        .contains("memory limit"));
    assert!(invoke(&engine, "/readonly", 9)
        .unwrap_err()
        .to_string()
        .contains("read-only"));
}

#[test]
fn nd_argmin_at_preserves_ties_and_empty_groups() {
    let (engine, _) = loaded(r#"
        const nd = globalThis.__nd;
        definePlugin({run() {
          const groups = nd.array([2, 0, 0, 2, 0, 3, 3, 2], 'int32');
          const values = nd.array([NaN, -0, 0, 8, 3, NaN, NaN, 7], 'float64');
          const priorities = nd.array([0, 3, 2, 4, 1, 9, 7, 3], 'int32');
          const reversed = groups.get('::-1');
          const withTies = nd.argminAt(reversed, values.get('::-1'), 5, priorities.get('::-1'));
          const stable = nd.argminAt(groups, values, 5);
          let invalid = false;
          try { nd.argminAt(groups, values, 3); } catch { invalid = true; }
          return [withTies.toList(), stable.toList(), invalid];
        }});
    "#.to_string(), 16 * MIB, 4096);
    assert_eq!(invoke(&engine, "/run", 1).unwrap(),
        json!([[5, -1, 0, 1, -1], [1, -1, 7, 5, -1], true]));
}

#[test]
fn nd_contiguous_row_assignment_snapshots_inputs_and_validates_indices() {
    let (engine, _) = loaded(r#"
        const nd = globalThis.__nd;
        definePlugin({run() {
          const a = nd.arange(6, "int32");
          a.set(nd.array([4, -5, 4], "int32"), a.get("0:3"));
          let invalid = false;
          try { a.set(nd.array([1, 9]), a.get("2:4")); } catch { invalid = true; }
          const b = nd.array([true, true, false, true]);
          b.set(b, b.get("1:4"));
          return [a.toList(), invalid, b.toList()];
        }});
    "#.to_string(), 16 * MIB, 1024);
    assert_eq!(invoke(&engine, "/run", 1).unwrap(),
        json!([[0, 1, 2, 3, 2, 5], true, [true, false, false, true]]));
}

#[test]
fn nd_temporary_scopes_release_storage_and_preserve_outer_arrays() {
    let (engine, _) = loaded(r#"
        const nd = globalThis.__nd;
        definePlugin({run() {
          const outer = nd.ones(8, 'uint8');
          let expired;
          for (let i = 0; i < 3; i++) {
            try {
              nd.withTemporaryArrays(() => {
                const local = nd.ones(80, 'uint8');
                expired = nd.withTemporaryArrays(() => local.get('::-1'));
                outer.set(0, local.get(0).item() + i);
                throw new Error('exit');
              });
            } catch (error) {
              if (error.message !== 'exit') throw error;
            }
          }
          let invalid = false;
          try { expired.item(); } catch (error) { invalid = error.message.includes('ended'); }
          return [outer.sum(), invalid];
        }});
    "#.to_string(), 16 * MIB, 100);
    assert_eq!(invoke(&engine, "/run", 1).unwrap(), json!([10, true]));
}

#[test]
fn nd_timeout_and_cancel_interrupt_native_work_and_reclaim_arrays() {
    let (engine, host) = loaded(
        r#"
        const nd = globalThis.__nd;
        definePlugin({
          async run() {
            const a = nd.rng(5).random(2000000,{dtype:'float32'});
            await __hostAsync('wait', {});
            try { return a.argsort({kind:'stable'}).get(0).item(); }
            catch (_err) { return 'caught'; }
          },
          allocate() { return nd.ones(8000000,'uint8').get(0).item(); },
          allocateForever() { for (;;) nd.ones(8000000,'uint8').get(0).item(); },
        });
    "#
        .to_string(),
        16 * MIB,
        128 * MIB,
    );
    let copy = engine.clone();
    let pending = thread::spawn(move || invoke(&copy, "/run", 1));
    let token = wait_token(&host, 1);
    engine.resolve(token, true, "null", vec![]);
    thread::sleep(Duration::from_millis(10));
    engine.cancel(1);
    assert_eq!(pending.join().unwrap(), Err(EngineError::Cancelled));
    let timed = engine.call("/allocateForever", "[]", vec![], 2, Some(1));
    assert_eq!(timed.unwrap_err(), EngineError::TimeLimit);
    assert_eq!(invoke(&engine, "/allocate", 3).unwrap(), json!(1));
}

#[test]
fn nd_rng_repeats_and_matches_distribution_properties() {
    let (engine, _) = loaded(
        r#"
        const nd = globalThis.__nd;
        definePlugin({ run() {
          const a = nd.rng(1234), b = nd.rng(1234), n = 60000;
          const u = a.uniform(-2,4,n);
          const exact = u.arrayEqual(b.uniform(-2,4,n));
          const x = a.normal(3,2,n);
          const dice = a.integers(1,7,n,{dtype:"uint8"});
          return {exact, uniform:u.mean(), normal:x.mean(), variance:x.sub(3).pow(2).mean(),
              min:dice.min(), max:dice.max(), average:dice.mean(), scalar:a.random()};
        }});
    "#
        .to_string(),
        16 * MIB,
        16 * MIB,
    );
    let data = invoke(&engine, "/run", 1).unwrap();
    assert_eq!(data["exact"], true);
    assert_eq!(data["min"], 1);
    assert_eq!(data["max"], 6);
    for (name, mean, tolerance) in [
        ("uniform", 1.0, 0.03),
        ("normal", 3.0, 0.03),
        ("variance", 4.0, 0.09),
        ("average", 3.5, 0.03),
    ] {
        let actual = data[name].as_f64().unwrap();
        assert!((actual - mean).abs() < tolerance, "{name}: {actual}");
    }
    assert!((0.0..1.0).contains(&data["scalar"].as_f64().unwrap()));
}

#[test]
fn nd_native_allocation_can_exceed_the_js_heap() {
    let (engine, _) = loaded(
        r#"
        const nd = globalThis.__nd;
        definePlugin({ run() {
          const data = nd.zeros(20*1024*1024,"uint8");
          data.set(-1,42);
          return data.get(-1).item();
        }});
    "#
        .to_string(),
        8 * MIB,
        32 * MIB,
    );
    assert_eq!(invoke(&engine, "/run", 1).unwrap(), json!(42));
}

#[test]
fn nd_typed_chunks_preserve_broadcast_strides_and_stable_ties() {
    let (engine, _) = loaded(
        r#"
        const nd = globalThis.__nd;
        definePlugin({ run() {
          const input = nd.arange(131078, 'int32').reshape([2,65539]);
          const a = input.get('::-1,::-1').add(nd.array([[-10],[20]],'int8'));
          const keys = nd.array([NaN,-0,+0,-2,Infinity,NaN], 'float32');
          const empty = nd.zeros([2,0,3], 'float32').get(1);
          empty.set(nd.zeros(0,'bool'), 0);
          return { first:a.get('0,0').item(), pastChunk:a.get('0,65536').item(),
            nextRow:a.get('1,0').item(), ties:keys.argsort({kind:'stable'}).toList(),
            emptyNorm:nd.linalg.norm(empty,{axis:-1}).shape,
            scalarSort:nd.sort(1.5,{axis:null}).toList() };
        }});
        "#
        .to_string(),
        16 * MIB,
        32 * MIB,
    );
    assert_eq!(
        invoke(&engine, "/run", 1).unwrap(),
        json!({
            "first": 131067, "pastChunk": 65531, "nextRow": 65558, "ties": [3,1,2,4,0,5],
            "emptyNorm": [0], "scalarSort": [1.5],
        })
    );
}
