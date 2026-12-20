// The plugin prelude: the first module in every plugin runtime, evaluated before the plugin's own.
// It defines the plugin-facing globals (definePlugin, ActionError, __host, __hostAsync) and hands its
// internals to Rust only, through init(). Plugins can't import this module: imports resolve to the
// plugin's own files only.
//
// The internals use built-ins captured here, before any plugin code runs, so a plugin that patches
// a built-in can only confuse its own code, not the way results and errors cross to the host.

const { apply } = Reflect;
const { stringify, parse } = JSON;
const { isView } = ArrayBuffer;
const { isArray } = Array;
const { keys, defineProperty, freeze } = Object;
const ObjectCtor = Object;
const PromiseCtor = Promise;
const MapCtor = Map;
const WeakMapCtor = WeakMap;
const ErrorCtor = Error;
const TypeErrorCtor = TypeError;
const StringCtor = String;
const U8 = Uint8Array;
const AB = ArrayBuffer;
const BigIntCtor = BigInt;
const isInteger = Number.isInteger;
const ndHandles = new WeakMapCtor();
const ndGet = WeakMapCtor.prototype.get;
const ndSet = WeakMapCtor.prototype.set;
const ndTypes = freeze({
  bool: Uint8Array, uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array,
  uint32: Uint32Array, int32: Int32Array, int64: BigInt64Array,
  float16: globalThis.Float16Array || Uint16Array, float32: Float32Array, float64: Float64Array,
});
const ndTypeNames = freeze({
  Uint8Array: "uint8", Uint8ClampedArray: "uint8", Int8Array: "int8", Uint16Array: "uint16",
  Int16Array: "int16", Uint32Array: "uint32", Int32Array: "int32", BigInt64Array: "int64",
  Float16Array: "float16", Float32Array: "float32", Float64Array: "float64",
});
const typedTag = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(U8.prototype), Symbol.toStringTag).get;
const promiseThen = Promise.prototype.then;
const mapGet = Map.prototype.get;
const mapSet = Map.prototype.set;
const mapDelete = Map.prototype.delete;
const mapClear = Map.prototype.clear;
const weakGet = WeakMap.prototype.get;
const weakSet = WeakMap.prototype.set;
const replaceAll = String.prototype.replaceAll;
const fromCharCode = String.fromCharCode;
const charCodeAt = String.prototype.charCodeAt;
const toLowerCase = String.prototype.toLowerCase;
const trim = String.prototype.trim;
const RangeErrorCtor = RangeError;
const globals = globalThis;

// Globals QuickJS adds that aren't ECMAScript, and shared memory: Atomics.wait would block the
// engine thread where neither the time limit nor cancel reach it. A plugin sees only the language, the
// host, and the prelude's own atob, btoa, TextEncoder and TextDecoder (defined after these go).
const REMOVED = ["SharedArrayBuffer", "Atomics", "InternalError", "queueMicrotask", "navigator", "performance", "gc", "print",
  "console", "os", "std", "scriptArgs", "bjson", "structuredClone", "setTimeout", "clearTimeout",
  "setInterval", "clearInterval", "DOMException", "atob", "btoa"];

let declared;      // the object the plugin passed to definePlugin
let loading = true;
const fns = new MapCtor();      // "$fn" ref -> [function, the object holding it]
const pending = new MapCtor();  // async host call token -> [resolve, reject]
const nativeErrors = new WeakMapCtor();

class ActionError extends ErrorCtor {
  // new ActionError("Plain words for people.", { code, fix, field, status })
  // or string shorthand: new ActionError("Plain words for people.", "not_found")
  constructor(message, options) {
    super(StringCtor(message));
    const o = typeof options === "string"
      ? { code: options }
      : options === undefined || options === null
        ? {}
        : ObjectCtor(options);
    this.name = "ActionError";
    const rawCode = o.code === undefined || o.code === null ? "" : StringCtor(o.code);
    this.code = rawCode === "" ? "bad_request" : rawCode;
    if (o.fix !== undefined) this.fix = o.fix;
    if (o.field !== undefined) this.field = o.field;
    if (o.exporter !== undefined) this.exporter = o.exporter;
    if (o.status !== undefined) this.status = o.status;
  }
}

function definePlugin(plugin) {
  if (!loading) throw new ErrorCtor("definePlugin can only run while the plugin loads.");
  if (declared !== undefined) throw new ErrorCtor("definePlugin was already called.");
  if (plugin === null || typeof plugin !== "object") throw new TypeErrorCtor("definePlugin takes an object.");
  declared = plugin;
  return plugin;
}

function isBinary(v) {
  return v instanceof AB || isView(v);
}

function bytesOf(v) {
  if (v instanceof AB) return new U8(v);
  if (isView(v)) return new U8(v.buffer, v.byteOffset, v.byteLength);
  throw new TypeErrorCtor("Buffers must be ArrayBuffers or typed arrays.");
}

// value -> [json, [Uint8Array...]]: binary data anywhere in the value becomes {"$buf": index}.
// Buffers passed explicitly come first, so the value can refer to them by index.
function encode(value, extra, mode) {
  const bufs = [];
  if (extra !== undefined && extra !== null) {
    if (!isArray(extra)) throw new TypeErrorCtor("Buffers must be an array.");
    for (let i = 0; i < extra.length; i++) bufs[bufs.length] = bytesOf(extra[i]);
  }
  const json = stringify(value, function (key, v) {
    const id = v !== null && typeof v === "object" ? apply(ndGet, ndHandles, [v]) : undefined;
    if (id !== undefined) {
      if (!mode) throw new ErrorCtor("Convert ctx.nd arrays with .toTyped() or store them as blobs before returning or passing them to another call.");
      return { $ndHandle: id };
    }
    if (mode === "nd") {
      if (typeof v === "bigint") return { $ndNumber: StringCtor(v) };
      if (typeof v === "number") {
        if (v !== v) return { $ndNumber: "nan" };
        if (v === Infinity) return { $ndNumber: "inf" };
        if (v === -Infinity) return { $ndNumber: "-inf" };
        if (v === 0 && 1 / v < 0) return { $ndNumber: "-0" };
        if (!isInteger(v)) return { $ndNumber: "f" + StringCtor(v) };
      }
    }
    if (v !== null && typeof v === "object" && isBinary(v)) {
      bufs[bufs.length] = bytesOf(v);
      const data = { $buf: bufs.length - 1 };
      if (mode === "nd") {
        const dtype = v instanceof AB ? "uint8" : ndTypeNames[apply(typedTag, v, [])];
        if (!dtype) throw new TypeErrorCtor("Unsupported ctx.nd typed array.");
        return { $nd: dtype, data };
      }
      return data;
    }
    return v;
  });
  return [json === undefined ? "null" : json, bufs];
}

// json + [ArrayBuffer...] -> value: {"$buf": index} becomes that ArrayBuffer.
function decode(json, bufs, convert) {
  return parse(json, function (key, v) {
    if (v !== null && typeof v === "object" && !isArray(v)) {
      const k = keys(v);
      if (k.length === 1 && k[0] === "$buf") {
        const i = v.$buf;
        if (typeof i === "number" && i >= 0 && i < bufs.length && i % 1 === 0) return bufs[i];
      }
      if (convert) return convert(v);
    }
    return v;
  });
}

// A failed host call: {"message", ...ActionError fields}. With any of those fields it is an ActionError.
function hostError(json) {
  let f;
  try { f = parse(json); } catch { f = json; }
  if (f === null || typeof f !== "object") return new ErrorCtor(StringCtor(f));
  const message = typeof f.message === "string" ? f.message : "The host call failed.";
  if (f.code != null || f.fix != null || f.field != null || f.status != null) {
    const error = new ActionError(message, f);
    apply(weakSet, nativeErrors, [error, { __proto__: null, message, code: f.code, status: f.status,
      needsUserOk: f.fix?.needs_user_ok === true }]);
    return error;
  }
  return new ErrorCtor(message);
}

// A thrown value -> {"message", "stack"?, "error"?}; "error" is the JSON of an ActionError's fields.
function describeError(e) {
  try {
    if (e instanceof ActionError) {
      const message = StringCtor(e.message);
      const native = apply(weakGet, nativeErrors, [e]);
      let error;
      try {
        error = stringify({ __proto__: null, message, code: e.code, fix: e.fix, field: e.field, status: e.status, exporter: typeof e.exporter === "string" ? e.exporter : undefined, native });
      } catch {
        error = stringify({
          __proto__: null,
          message,
          code: StringCtor(e.code),
          field: typeof e.field === "string" ? e.field : undefined,
          status: typeof e.status === "number" ? e.status : undefined,
        });
      }
      return stringify({ __proto__: null, message, stack: typeof e.stack === "string" ? e.stack : undefined, error });
    }
    if (e instanceof ErrorCtor) {
      const name = typeof e.name === "string" && e.name ? e.name + ": " : "";
      return stringify({ __proto__: null, message: name + StringCtor(e.message), stack: typeof e.stack === "string" ? e.stack : undefined });
    }
    return stringify({ __proto__: null, message: StringCtor(e) });
  } catch {
    return '{"message":"The plugin threw a value that can\'t be shown."}';
  }
}

// Text and base64 as the web has them (pure functions, no I/O): TextEncoder and TextDecoder for UTF-8 only,
// atob and btoa. Whole buffers only: TextDecoder has no streaming.

function codeUnits(units, out) {
  // units (UTF-16 code units, numbers) appended to the string out, in chunks fromCharCode can take
  for (let i = 0; i < units.length; i += 8192) out += apply(fromCharCode, null, units.slice(i, i + 8192));
  return out;
}

function utf8Encode(s, dest) {
  // s as UTF-8 into dest (a Uint8Array) or a new one; lone surrogates become U+FFFD.
  // Returns [bytes, code units read, bytes written].
  const n = s.length;
  const out = dest === undefined ? new U8(n * 3) : dest;
  const room = out.length;
  let w = 0;
  let i = 0;
  while (i < n) {
    let c = apply(charCodeAt, s, [i]);
    let units = 1;
    if (c >= 0xD800 && c <= 0xDBFF && i + 1 < n) {
      const d = apply(charCodeAt, s, [i + 1]);
      if (d >= 0xDC00 && d <= 0xDFFF) { c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00); units = 2; }
    }
    if (c >= 0xD800 && c <= 0xDFFF) c = 0xFFFD;
    const size = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
    if (w + size > room) break;
    if (size === 1) out[w++] = c;
    else if (size === 2) { out[w++] = 0xC0 | (c >> 6); out[w++] = 0x80 | (c & 63); }
    else if (size === 3) { out[w++] = 0xE0 | (c >> 12); out[w++] = 0x80 | ((c >> 6) & 63); out[w++] = 0x80 | (c & 63); }
    else {
      out[w++] = 0xF0 | (c >> 18); out[w++] = 0x80 | ((c >> 12) & 63);
      out[w++] = 0x80 | ((c >> 6) & 63); out[w++] = 0x80 | (c & 63);
    }
    i += units;
  }
  return [out, i, w];
}

function utf8Decode(b, fatal, ignoreBOM) {
  // The WHATWG UTF-8 decoder: each bad sequence (its longest valid start) becomes one U+FFFD.
  const n = b.length;
  let i = !ignoreBOM && n >= 3 && b[0] === 0xEF && b[1] === 0xBB && b[2] === 0xBF ? 3 : 0;
  let s = "";
  let units = [];
  let need = 0, seen = 0, cp = 0, lower = 0x80, upper = 0xBF;
  function put(c) {
    if (c > 0xFFFF) { c -= 0x10000; units[units.length] = 0xD800 + (c >> 10); units[units.length] = 0xDC00 + (c & 1023); }
    else units[units.length] = c;
    if (units.length >= 8192) { s = codeUnits(units, s); units = []; }
  }
  function bad() {
    if (fatal) throw new TypeErrorCtor("The data isn't valid UTF-8.");
    put(0xFFFD);
  }
  while (i < n) {
    const x = b[i];
    if (need === 0) {
      i++;
      if (x <= 0x7F) put(x);
      else if (x >= 0xC2 && x <= 0xDF) { need = 1; cp = x & 0x1F; }
      else if (x >= 0xE0 && x <= 0xEF) { need = 2; cp = x & 0xF; if (x === 0xE0) lower = 0xA0; if (x === 0xED) upper = 0x9F; }
      else if (x >= 0xF0 && x <= 0xF4) { need = 3; cp = x & 7; if (x === 0xF0) lower = 0x90; if (x === 0xF4) upper = 0x8F; }
      else bad();
      continue;
    }
    if (x < lower || x > upper) { // the sequence ends here; this byte starts again
      need = seen = cp = 0; lower = 0x80; upper = 0xBF;
      bad();
      continue;
    }
    i++;
    lower = 0x80; upper = 0xBF;
    cp = (cp << 6) | (x & 0x3F);
    if (++seen === need) { put(cp); need = seen = cp = 0; }
  }
  if (need !== 0) bad();
  return codeUnits(units, s);
}

class TextEncoder {
  get encoding() { return "utf-8"; }
  encode(input) {
    const r = utf8Encode(input === undefined ? "" : StringCtor(input));
    return r[0].slice(0, r[2]);
  }
  encodeInto(input, dest) {
    if (!(dest instanceof U8)) throw new TypeErrorCtor("encodeInto writes into a Uint8Array.");
    const r = utf8Encode(StringCtor(input), dest);
    return { read: r[1], written: r[2] };
  }
}

class TextDecoder {
  constructor(label, options) {
    const l = label === undefined ? "utf-8" : apply(toLowerCase, apply(trim, StringCtor(label), []), []);
    if (l !== "utf-8" && l !== "utf8" && l !== "unicode-1-1-utf-8") {
      throw new RangeErrorCtor("TextDecoder reads UTF-8 only, not '" + StringCtor(label) + "'.");
    }
    const o = options === undefined || options === null ? {} : ObjectCtor(options);
    defineProperty(this, "fatal", { value: !!o.fatal, enumerable: true });
    defineProperty(this, "ignoreBOM", { value: !!o.ignoreBOM, enumerable: true });
  }
  get encoding() { return "utf-8"; }
  decode(input, options) {
    if (options !== undefined && options !== null && ObjectCtor(options).stream) {
      throw new TypeErrorCtor("TextDecoder decodes whole buffers here; join the parts first.");
    }
    if (input === undefined) return "";
    return utf8Decode(bytesOf(input), this.fatal, this.ignoreBOM);
  }
}

const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

function invalidCharacter(message) {
  const e = new ErrorCtor(message);
  e.name = "InvalidCharacterError";
  return e;
}

function btoa(data) {
  const s = StringCtor(data);
  const n = s.length;
  const units = [];
  for (let i = 0; i < n; i += 3) {
    const a = apply(charCodeAt, s, [i]);
    const b = i + 1 < n ? apply(charCodeAt, s, [i + 1]) : 0;
    const c = i + 2 < n ? apply(charCodeAt, s, [i + 2]) : 0;
    if (a > 255 || b > 255 || c > 255) throw invalidCharacter("btoa takes characters from U+0000 to U+00FF only.");
    const v = (a << 16) | (b << 8) | c;
    units[units.length] = apply(charCodeAt, B64, [v >> 18]);
    units[units.length] = apply(charCodeAt, B64, [(v >> 12) & 63]);
    units[units.length] = i + 1 < n ? apply(charCodeAt, B64, [(v >> 6) & 63]) : 61;
    units[units.length] = i + 2 < n ? apply(charCodeAt, B64, [v & 63]) : 61;
  }
  return codeUnits(units, "");
}

function atob(data) {
  const s = StringCtor(data);
  const vals = [];
  for (let i = 0; i < s.length; i++) {
    const c = apply(charCodeAt, s, [i]);
    if (c === 9 || c === 10 || c === 12 || c === 13 || c === 32) continue;
    vals[vals.length] = c;
  }
  let n = vals.length;
  if (n % 4 === 0 && n > 0 && vals[n - 1] === 61) { n--; if (vals[n - 1] === 61) n--; }
  if (n % 4 === 1) throw invalidCharacter("atob was given text that isn't base64.");
  const units = [];
  let acc = 0, bits = 0;
  for (let i = 0; i < n; i++) {
    const c = vals[i];
    const v = c >= 65 && c <= 90 ? c - 65 : c >= 97 && c <= 122 ? c - 71 : c >= 48 && c <= 57 ? c + 4
      : c === 43 ? 62 : c === 47 ? 63 : -1;
    if (v < 0) throw invalidCharacter("atob was given text that isn't base64.");
    acc = ((acc << 6) | v) & 0xFFFFFF;
    bits += 6;
    if (bits >= 8) { bits -= 8; units[units.length] = (acc >> bits) & 255; }
  }
  return codeUnits(units, "");
}

function escapeKey(key) {
  return apply(replaceAll, apply(replaceAll, StringCtor(key), ["~", "~0"]), ["/", "~1"]);
}

// The declaration as JSON, each function replaced by {"$fn": its JSON Pointer path}.
function describe() {
  if (declared === undefined) throw new ErrorCtor("The plugin never called definePlugin.");
  apply(mapClear, fns, []);
  const paths = new WeakMapCtor();
  return stringify(declared, function (key, v) {
    const base = apply(weakGet, paths, [this]);
    const path = base === undefined ? "" : base + "/" + escapeKey(key);
    if (typeof v === "function") {
      apply(mapSet, fns, [path, [v, this]]);
      return { $fn: path };
    }
    if (v !== null && typeof v === "object") {
      if (isBinary(v)) throw new TypeErrorCtor("definePlugin: " + (path || "/") + " holds binary data.");
      apply(weakSet, paths, [v, path]);
    }
    return v;
  });
}

export function init(native) {
  const nativeHost = native.host;
  const nativeStart = native.start;
  const nativeDone = native.done;
  const nativeWasmHas = native.wasmHas;
  const nativeWasmCompile = native.wasmCompile;
  const nativeWasmCall = native.wasmCall;
  const nativeWasmDrop = native.wasmDrop;
  const nativeNd = native.nd;

  function readNd(v) {
    if (typeof v.$ndHandle === "number") {
      const array = new NdArray();
      apply(ndSet, ndHandles, [array, v.$ndHandle]);
      return freeze(array);
    }
    if (typeof v.$ndNumber === "string") {
      switch (v.$ndNumber) {
        case "nan": return NaN;
        case "inf": return Infinity;
        case "-inf": return -Infinity;
        case "-0": return -0;
        default: return BigIntCtor(v.$ndNumber);
      }
    }
    return v;
  }

  function ndCall(op, args) {
    const e = encode(args, undefined, "nd");
    const r = nativeNd(op, e[0], e[1]);
    if (!r[0]) throw hostError(r[1]);
    return decode(r[1], r[2], readNd);
  }

  class NdArray {
    get dtype() { return ndMeta(this).dtype; }
    get shape() { return ndMeta(this).shape; }
    get ndim() { return ndMeta(this).shape.length; }
    get size() { return ndMeta(this).size; }
    get T() { return ndCall("transpose", [this]); }
    toTyped() {
      const v = ndCall("toTyped", [this]);
      return new ndTypes[v.$nd.dtype](v.data);
    }
    toBlob() { return toBlob(this); }
    toImage(options) { return toImage(this, options); }
  }

  function ndMeta(array) {
    // Metadata also goes through Rust, so stale handles fail before any property is read.
    const e = encode([array], undefined, "nd");
    const r = nativeNd("meta", e[0], e[1]);
    if (!r[0]) throw hostError(r[1]);
    return parse(r[1]);
  }

  // Wire tensors are also accepted by inference APIs that use the existing $nd contract.
  function nd(dtype, shape, data) { return { $nd: { dtype, shape }, data }; }
  const methods = ("astype reshape copy ravel transpose broadcastTo get set take nonzero addAt " +
    "add sub mul div floorDiv mod fmod pow neg abs sqrt cbrt exp sin cos tanh arccos floor ceil round rint trunc " +
    "clip maximum minimum hypot copysign isfinite isnan sign eq ne lt le gt ge and or xor not allclose arrayEqual " +
    "sum prod mean max min any all countNonzero argmax argmin median percentile cumsum maximumAccumulate " +
    "repeat sort argsort unique searchsorted matmul dot cross norm item toList").split(" ");
  const functions = methods.concat(("array asarray zeros ones full empty zerosLike onesLike fullLike emptyLike " +
    "arange linspace eye frombuffer where concatenate stack vstack dstack lexsort argminAt").split(" "));
  for (const op of methods) {
    if (op === "reshape" || op === "transpose" || op === "sort") continue;
    defineProperty(NdArray.prototype, op, { value: function (...args) { return ndCall(op, [this, ...args]); } });
  }
  for (const op of functions) nd[op] = (...args) => ndCall(op, args);
  for (const op of ["reshape", "transpose"]) {
    const axes = args => args.length > 1 ? args : args[0];
    defineProperty(NdArray.prototype, op, { value: function (...args) { return ndCall(op, [this, axes(args)]); } });
    nd[op] = (array, ...args) => ndCall(op, [array, axes(args)]);
  }
  defineProperty(NdArray.prototype, "sort", { value: function (options) {
    ndCall("sortInPlace", options === undefined ? [this] : [this, options]);
  } });
  nd.arange = (start, stop, step, options) => {
    if ((typeof stop === "object" && stop !== null) || typeof stop === "string") {
      return ndCall("arange", [start, null, null, stop]);
    }
    if ((typeof step === "object" && step !== null) || typeof step === "string") {
      return ndCall("arange", [start, stop, null, step]);
    }
    return ndCall("arange", [start, stop, step, options]);
  };
  const unsupported = { einsum: "matmul", meshgrid: "broadcastTo", asStrided: "get", strideTricks: "get" };
  for (const name of keys(unsupported)) {
    nd[name] = () => { throw new ErrorCtor("np." + name + " isn't in ctx.nd; use " + unsupported[name]); };
  }
  nd.linalg = freeze({ norm: nd.norm });
  nd.rng = seed => {
    const id = ndCall("rng", [seed]);
    const rng = {};
    for (const op of ["random", "uniform", "normal", "integers"]) {
      rng[op] = (...args) => ndCall(op, [id, ...args]);
    }
    return freeze(rng);
  };
  function toBlob(array) { return __host("nd.toBlob", { array }); }
  function toImage(array, options) { return __host("nd.toImage", { array, options }); }
  nd.toBlob = toBlob;
  nd.toImage = toImage;
  nd.fromBlob = (blob, dtype, shape) => __host("nd.fromBlob", { blob, dtype, shape });
  nd.fromImage = blob => __host("nd.fromImage", { blob });
  nd.load = (blob, options = {}) => {
    const arrays = __host("kernels.run", { op: "npz_read", args: { ...options, data: blob }, nd: true });
    for (const name of keys(arrays)) {
      const array = arrays[name];
      if (options.json?.includes(name) || ["string", "int32-scalar", "indices"].includes(options.convert?.[name])) continue;
      if (apply(ndGet, ndHandles, [array]) === undefined) {
        throw new ErrorCtor(`Cannot load NPZ array "${name}" with dtype ${array.descr} into ctx.nd.`);
      }
    }
    return arrays;
  };
  nd.savez = (arrays, options = {}) => __host("kernels.run", {
    op: "npz_write", args: { ...options, arrays, compressed: false },
  }).blob;
  nd.savezCompressed = (arrays, options = {}) => __host("kernels.run", {
    op: "npz_write", args: { ...options, arrays, compressed: true },
  }).blob;
  nd.withTemporaryArrays = callback => {
    ndCall("beginTemporary", []);
    try {
      const result = callback();
      if (result instanceof PromiseCtor) throw new TypeErrorCtor("Use a synchronous callback with nd.withTemporaryArrays.");
      return result;
    } finally {
      ndCall("endTemporary", []);
    }
  };
  freeze(NdArray.prototype);
  freeze(nd);

  function finish(seq, value) {
    let out;
    try {
      out = encode(value);
    } catch (e) {
      nativeDone(seq, false, describeError(e), []);
      return;
    }
    nativeDone(seq, true, out[0], out[1]);
  }

  // Runs thunk for engine call `seq` and reports its settled result to Rust.
  function run(seq, thunk) {
    const p = new PromiseCtor((resolve) => resolve(thunk()));
    apply(promiseThen, p, [(v) => finish(seq, v), (e) => nativeDone(seq, false, describeError(e), [])]);
  }

  function __host(name, args, buffers) {
    const handles = name === "kernels.run" || name === "nd.toBlob" || name === "nd.toImage";
    const resultHandles = handles || name === "nd.fromBlob" || name === "nd.fromImage";
    const e = encode(args, buffers, handles ? "kernel" : undefined);
    const r = nativeHost(StringCtor(name), e[0], e[1]);
    if (!r[0]) throw hostError(r[1]);
    return decode(r[1], r[2], resultHandles ? readNd : undefined);
  }

  function __hostAsync(name, args, buffers) {
    return new PromiseCtor((resolve, reject) => {
      const e = encode(args, buffers);
      const r = nativeStart(StringCtor(name), e[0], e[1]);
      if (typeof r === "number") {
        apply(mapSet, pending, [r, [resolve, reject]]);
        return;
      }
      if (!r[0]) throw hostError(r[1]);
      resolve(decode(r[1], r[2]));
    });
  }

  function __wasmHas(name) {
    return !!nativeWasmHas(StringCtor(name));
  }

  function __wasmCompile(name, bytes) {
    nativeWasmCompile(StringCtor(name), bytesOf(bytes));
  }

  function __wasmCall(name, exportName, inputBytes, optionsJson) {
    const inp = inputBytes === undefined || inputBytes === null ? new U8(0) : bytesOf(inputBytes);
    const opts = optionsJson === undefined || optionsJson === null ? "" : StringCtor(optionsJson);
    return nativeWasmCall(StringCtor(name), StringCtor(exportName), inp, opts);
  }

  function __wasmDrop(name) {
    return !!nativeWasmDrop(StringCtor(name));
  }

  const add = [["definePlugin", definePlugin], ["ActionError", ActionError], ["__host", __host],
    ["__hostAsync", __hostAsync], ["__wasmHas", __wasmHas], ["__wasmCompile", __wasmCompile],
    ["__wasmCall", __wasmCall], ["__wasmDrop", __wasmDrop], ["TextEncoder", TextEncoder],
    ["TextDecoder", TextDecoder], ["atob", atob], ["btoa", btoa], ["__nd", nd]];
  for (let i = 0; i < REMOVED.length; i++) delete globals[REMOVED[i]];
  for (let i = 0; i < add.length; i++) {
    // Writable and configurable: the app's own runtime module (evaluated before the plugin's code)
    // may wrap definePlugin, or keep __host for itself and delete the global.
    defineProperty(globals, add[i][0], { value: add[i][1], writable: true, enumerable: false, configurable: true });
  }

  return freeze({
    load(seq, evaluated) {
      const p = new PromiseCtor((resolve) => resolve(evaluated));
      apply(promiseThen, p, [() => {
        let json;
        try {
          json = describe();
        } catch (e) {
          nativeDone(seq, false, describeError(e), []);
          return;
        }
        loading = false;
        nativeDone(seq, true, json, []);
      }, (e) => nativeDone(seq, false, describeError(e), [])]);
    },
    call(seq, ref, json, bufs) {
      run(seq, () => {
        const entry = apply(mapGet, fns, [ref]);
        if (entry === undefined) throw new ErrorCtor("The plugin has no function " + ref + ".");
        const args = decode(json, bufs);
        if (!isArray(args)) throw new TypeErrorCtor("Call arguments must be a JSON array.");
        return apply(entry[0], entry[1], args);
      });
    },
    settle(token, ok, json, bufs) {
      const p = apply(mapGet, pending, [token]);
      if (p === undefined) return;
      apply(mapDelete, pending, [token]);
      if (!ok) {
        p[1](hostError(json));
        return;
      }
      let v;
      try {
        v = decode(json, bufs);
      } catch (e) {
        p[1](e);
        return;
      }
      p[0](v);
    },
  });
}
