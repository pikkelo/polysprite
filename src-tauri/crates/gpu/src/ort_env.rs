//! The worker's one ONNX Runtime environment and its session builder, used by the sandboxed plugin ONNX runner.
//!
//! ONNX Runtime comes from `runtime/ort` (the CPU core and the WebGPU plugin EP). A vendor's own ONNX Runtime package
//! (NVIDIA CUDA, AMD MIGraphX, Intel OpenVINO, ...) can be dropped into `runtime/ort/vendor` (or the folder
//! `POLYSPRITE_ORT_VENDOR_DIR` names): its core library is then loaded instead of the bundled one, because a vendor
//! provider only works with the core it was built with, and its providers are registered next to WebGPU. Sessions
//! that may use the GPU try the vendor's GPU first, then WebGPU, then the CPU.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::ep::{CPU as CPUExecutionProvider, WebGPU as WebGPUExecutionProvider};
use ort::memory::DeviceType;
use ort::session::{builder::GraphOptimizationLevel, Session};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn abs_clean(p: PathBuf) -> PathBuf {
    if p.is_absolute() {
        return p;
    }
    std::path::absolute(&p)
        .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(&p)))
        .unwrap_or(p)
}

fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(abs_clean(pb));
        }
    }
    let lib_names: &[&str] = if cfg!(windows) {
        &["onnxruntime.dll"]
    } else if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib"]
    } else {
        &["libonnxruntime.so", "libonnxruntime.so.1.32.0"]
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    for lib_name in lib_names {
        if let Ok(dir) = std::env::var("POLYSPRITE_ORT_DIR") {
            candidates.push(PathBuf::from(&dir).join(lib_name));
        }
        if let Ok(home) = std::env::var("POLYSPRITE_PYTHON_HOME") {
            candidates.push(PathBuf::from(&home).join("ort").join(lib_name));
        }
        // ONNX Runtime is in runtime/ort of the app folder: the exe's folder, or a checkout above it.
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent();
            for _ in 0..4 {
                let Some(dir) = cur else { break };
                candidates.push(dir.join("runtime").join("ort").join(lib_name));
                cur = dir.parent();
            }
        }
        candidates.push(PathBuf::from("runtime").join("ort").join(lib_name));
    }
    candidates.into_iter().find(|p| p.is_file()).map(abs_clean)
}

/// The vendor runtime folder: `POLYSPRITE_ORT_VENDOR_DIR`, else `vendor` beside the bundled core.
fn find_vendor_dir(bundled_core: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("POLYSPRITE_ORT_VENDOR_DIR") {
        let dir = PathBuf::from(dir);
        return dir.is_dir().then(|| abs_clean(dir));
    }
    let dir = bundled_core?.parent()?.join("vendor");
    dir.is_dir().then_some(dir)
}

fn is_shared_lib(name: &str) -> bool {
    if cfg!(windows) {
        name.to_ascii_lowercase().ends_with(".dll")
    } else if cfg!(target_os = "macos") {
        name.ends_with(".dylib")
    } else {
        name.ends_with(".so") || name.contains(".so.")
    }
}

fn shared_libs_in(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut libs: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            (is_shared_lib(&name) && e.path().is_file()).then(|| (name, e.path()))
        })
        .collect();
    libs.sort();
    libs
}

/// The ONNX Runtime core library in a vendor folder.
fn vendor_core(libs: &[(String, PathBuf)]) -> Option<PathBuf> {
    let core = |n: &str| {
        let n = n.to_ascii_lowercase();
        n == "onnxruntime.dll" || n == "libonnxruntime.dylib" || n == "libonnxruntime.so" || n.starts_with("libonnxruntime.so.")
    };
    libs.iter().find(|(n, _)| core(n)).map(|(_, p)| p.clone())
}

/// The vendor's execution provider libraries (`onnxruntime_providers_*`), without the shared bridge and WebGPU,
/// which comes from the bundled runtime.
fn vendor_providers(libs: &[(String, PathBuf)]) -> Vec<(String, PathBuf)> {
    libs.iter()
        .filter_map(|(n, p)| {
            let stem = n.split('.').next()?.trim_start_matches("lib");
            let ep = stem.strip_prefix("onnxruntime_providers_")?;
            (ep != "shared" && ep != "webgpu").then(|| (stem.to_string(), p.clone()))
        })
        .collect()
}

/// Load the vendor runtime's own libraries (CUDA, cuDNN, ...) by full path. Its providers and those libraries open
/// each other by bare name later, which then finds the loaded copy. They stay loaded for the life of the worker.
/// Dependency order is unknown, so the ones that fail are retried after the others.
fn preload_vendor_libs(libs: &[(String, PathBuf)]) {
    let mut pending: Vec<&PathBuf> = libs
        .iter()
        .filter(|(n, _)| !n.to_ascii_lowercase().contains("onnxruntime"))
        .map(|(_, p)| p)
        .collect();
    for _ in 0..4 {
        let before = pending.len();
        // SAFETY: loading a library runs its initializers; these are the vendor's runtime libraries the user
        // placed in the vendor folder, the same ones its ONNX Runtime package loads itself.
        pending.retain(|p| match unsafe { libloading::Library::new(p.as_os_str()) } {
            Ok(lib) => {
                std::mem::forget(lib);
                false
            }
            Err(_) => true,
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
    for p in pending {
        eprintln!("[ORT] Warning: vendor library {} did not load", p.display());
    }
}

fn find_webgpu_plugin(ort_dylib: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_WEBGPU_PLUGIN_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(abs_clean(pb));
        }
    }
    let plugin_name = if cfg!(windows) {
        "onnxruntime_providers_webgpu.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime_providers_webgpu.dylib"
    } else {
        "libonnxruntime_providers_webgpu.so"
    };
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(dir) = ort_dylib.parent() {
        cands.push(dir.join(plugin_name));
    }
    if let Ok(dir) = std::env::var("POLYSPRITE_ORT_DIR") {
        cands.push(PathBuf::from(dir).join(plugin_name));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            let Some(dir) = cur else { break };
            cands.push(dir.join("runtime").join("ort").join(plugin_name));
            cur = dir.parent();
        }
    }
    cands.into_iter().find(|p| p.is_file()).map(abs_clean)
}

pub fn ensure_ort_env() -> Result<&'static Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        let gpu_enabled = !std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|s| s.trim() == "-1");
        let bundled = find_ort_dylib();
        let mut vendor_libs: Vec<(String, PathBuf)> = Vec::new();
        let mut builder = None;
        if let Some(dir) = gpu_enabled.then(|| find_vendor_dir(bundled.as_deref())).flatten() {
            let libs = shared_libs_in(&dir);
            match vendor_core(&libs) {
                None => eprintln!(
                    "[ORT] Warning: {} has no ONNX Runtime core library; a vendor's providers only work with the core \
                     from the same package, so the folder is ignored",
                    dir.display()
                ),
                Some(core) => {
                    preload_vendor_libs(&libs);
                    match ort::init_from(&core) {
                        Ok(b) => {
                            eprintln!("[ORT] Using the vendor ONNX Runtime from {}", dir.display());
                            builder = Some(b);
                            vendor_libs = libs;
                        }
                        Err(e) => eprintln!(
                            "[ORT] Warning: the vendor ONNX Runtime {} did not load ({}); using the bundled one",
                            core.display(),
                            e
                        ),
                    }
                }
            }
        }
        let builder = match builder {
            Some(b) => b,
            None => {
                let dylib = bundled.as_ref().ok_or_else(|| {
                    "onnxruntime shared library not found (runtime/ort, or set ORT_DYLIB_PATH or POLYSPRITE_ORT_DIR)"
                        .to_string()
                })?;
                ort::init_from(dylib).map_err(|e| format!("ort::init_from({}) failed: {}", dylib.display(), e))?
            }
        };
        let env = builder
            .with_name("polysprite")
            .build()
            .map_err(|e| format!("ort::Environment::build failed: {}", e))?;

        for (name, lib) in vendor_providers(&vendor_libs) {
            match env.register_ep_library(&name, &lib) {
                Ok(()) => eprintln!("[ORT] Registered vendor EP library {}", lib.display()),
                Err(e) => eprintln!("[ORT] Warning: register_ep_library({}) failed: {}", lib.display(), e),
            }
        }
        if let Some(plugin) = bundled.as_deref().filter(|_| gpu_enabled).and_then(find_webgpu_plugin) {
            match env.register_ep_library("WebGpuExecutionProvider", &plugin) {
                Ok(()) => eprintln!("[ORT] Registered WebGPU plugin EP from {}", plugin.display()),
                Err(e) => eprintln!("[ORT] Warning: register_ep_library({}) failed: {}", plugin.display(), e),
            }
        }
        Ok(env)
    });
    res.as_ref().map_err(|e| e.clone())
}

/// Where a session runs, best first: a vendor GPU provider, WebGPU, the CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Vendor,
    WebGpu,
    Cpu,
}

fn is_webgpu_ep(name: &str) -> bool {
    name.contains("WebGpu") || name.contains("WebGPU")
}

/// Vendor GPU providers by preference. TensorRT comes last: it builds an engine per input shape, which makes the
/// first run of every shape slow.
fn vendor_rank(ep: &str) -> usize {
    const ORDER: &[&str] = &[
        "NvTensorRTRTXExecutionProvider",
        "CUDAExecutionProvider",
        "MIGraphXExecutionProvider",
        "OpenVINOExecutionProvider",
        "DmlExecutionProvider",
    ];
    match ORDER.iter().position(|n| *n == ep) {
        Some(i) => i,
        None if ep == "TensorrtExecutionProvider" => ORDER.len() + 1,
        None => ORDER.len(),
    }
}

fn vendor_gpu_device(env: &Environment) -> Option<ort::device::Device<'_>> {
    env.devices()
        .filter(|d| {
            let ep = d.ep().unwrap_or("");
            d.hardware_device().ty() == DeviceType::GPU && !ep.is_empty() && !is_webgpu_ep(ep) && ep != "CPUExecutionProvider"
        })
        .min_by_key(|d| vendor_rank(d.ep().unwrap_or("")))
}

/// Whether a vendor runtime with a GPU provider is loaded.
pub fn has_vendor_gpu(env: &Environment) -> bool {
    vendor_gpu_device(env).is_some()
}

struct GpuCandidate {
    vendor: String,
    description: String,
    discrete: Option<bool>,
}

fn is_software_gpu_name(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains("basic render")
        || low.contains("llvmpipe")
        || low.contains("swiftshader")
        || low.contains("lavapipe")
        || low.contains("warp")
}

fn kv_lookup(kvps: *const ort::sys::OrtKeyValuePairs, key: &std::ffi::CStr) -> Option<String> {
    if kvps.is_null() {
        return None;
    }
    let val = unsafe { (ort::api().GetKeyValue)(kvps, key.as_ptr()) };
    if val.is_null() {
        return None;
    }
    unsafe { std::ffi::CStr::from_ptr(val) }
        .to_str()
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "discrete" => Some(true),
        "0" | "false" | "no" | "integrated" => Some(false),
        _ => None,
    }
}

fn inspect_ort_gpu_candidate(dev: &ort::device::Device<'_>) -> GpuCandidate {
    use ort::AsPointer;
    let hw = dev.hardware_device();
    let vendor = hw.vendor().unwrap_or("").trim().to_string();
    let hw_meta = unsafe { (ort::api().HardwareDevice_Metadata)(hw.ptr()) };
    let ep_meta = unsafe { (ort::api().EpDevice_EpMetadata)(dev.ptr()) };

    let discrete = kv_lookup(hw_meta, c"Discrete")
        .or_else(|| kv_lookup(hw_meta, c"discrete"))
        .or_else(|| kv_lookup(ep_meta, c"Discrete"))
        .or_else(|| kv_lookup(ep_meta, c"discrete"))
        .and_then(|v| parse_bool_flag(&v));

    let description = kv_lookup(hw_meta, c"Description")
        .or_else(|| kv_lookup(hw_meta, c"AdapterName"))
        .or_else(|| kv_lookup(ep_meta, c"Description"))
        .unwrap_or_default();

    GpuCandidate {
        vendor,
        description,
        discrete,
    }
}

/// The adapter preference for WebGPU and the worker's VRAM probe: a hardware adapter
/// over a software one, then a discrete one over an unknown one over an integrated one; the earliest wins a tie.
pub(crate) fn adapter_rank(names: &[&str], discrete: Option<bool>) -> (u8, u8) {
    let hardware = !names.iter().any(|n| is_software_gpu_name(n));
    let disc_rank = match discrete {
        Some(true) => 2,
        None => 1,
        Some(false) => 0,
    };
    (u8::from(hardware), disc_rank)
}

/// The best WebGPU adapter by `adapter_rank`.
fn select_best_gpu_index(candidates: &[GpuCandidate]) -> Option<usize> {
    (0..candidates.len()).max_by_key(|&i| {
        let c = &candidates[i];
        (adapter_rank(&[c.description.as_str(), c.vendor.as_str()], c.discrete), std::cmp::Reverse(i))
    })
}

pub(crate) fn make_session(
    env: &Environment,
    onnx_path: &Path,
    model: &super::onnx_plugin::OnnxModel,
    backend: Backend,
) -> Result<Session, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Session::builder: {}", e))?
        // Only ONNX protobuf has passed the external-tensor checks.
        .with_config_entry("session.load_model_format", "ONNX")
        .map_err(|e| format!("ONNX model format: {}", e))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("opt_level: {}", e))?;

    // Diagnostic: `POLYSPRITE_ORT_PROFILE=<dir>` writes one ONNX Runtime profile per session.
    if let Some(dir) = std::env::var_os("POLYSPRITE_ORT_PROFILE") {
        let stem = onnx_path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        builder = builder
            .with_profiling(Path::new(&dir).join(stem))
            .map_err(|e| format!("with_profiling: {}", e))?;
    }

    if backend == Backend::Vendor {
        let dev = vendor_gpu_device(env).ok_or("no vendor GPU provider is loaded")?;
        eprintln!(
            "[ORT] Binding {} to {} (vendor={}, id={})",
            onnx_path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
            dev.ep().unwrap_or("?"),
            dev.hardware_device().vendor().unwrap_or("?"),
            dev.hardware_device().id(),
        );
        builder = builder
            .with_devices([dev], None)
            .map_err(|e| format!("with_devices(vendor): {}", e))?;
    } else if backend == Backend::WebGpu {
        let mut gpu_devs: Vec<_> = env
            .devices()
            .filter(|d| {
                let is_gpu = d.hardware_device().ty() == DeviceType::GPU;
                let is_wgpu = d.ep().map(is_webgpu_ep).unwrap_or(false);
                is_gpu && is_wgpu
            })
            .collect();
        if gpu_devs.is_empty() {
            gpu_devs = env
                .devices()
                .filter(|d| d.hardware_device().ty() == DeviceType::GPU)
                .collect();
        }
        // WebGPU EP accepts exactly one GPU device per session; use Dawn Vulkan on Win/Linux
        // (avoids D3D12 Agility SDK / Windows Developer Mode dependency and DXC shader issues).
        let mut candidates: Vec<GpuCandidate> = gpu_devs.iter().map(inspect_ort_gpu_candidate).collect();
        // If ORT didn't tag `Discrete` in metadata, cross-match vendor/name against GGML Vulkan devices.
        if candidates.len() > 1 && candidates.iter().any(|c| c.discrete.is_none()) {
            let ggml_devs = super::devices::ggml_gpu_devices();
            for c in &mut candidates {
                if c.discrete.is_some() {
                    continue;
                }
                let needle_desc = c.description.to_ascii_lowercase();
                let needle_vend = c.vendor.to_ascii_lowercase();
                if let Some(m) = ggml_devs.iter().find(|g| {
                    let gn = g.name.to_ascii_lowercase();
                    (!needle_desc.is_empty() && (gn.contains(&needle_desc) || needle_desc.contains(&gn)))
                        || (!needle_vend.is_empty() && gn.contains(&needle_vend))
                }) {
                    c.discrete = Some(m.discrete);
                }
            }
        }
        if let Some(best_idx) = select_best_gpu_index(&candidates) {
            let best = gpu_devs.swap_remove(best_idx);
            let vendor = best.hardware_device().vendor().unwrap_or("?");
            let backend = std::env::var("POLYSPRITE_WEBGPU_BACKEND").unwrap_or_else(|_| {
                if cfg!(target_os = "macos") {
                    "Metal".to_string()
                } else {
                    "Vulkan".to_string()
                }
            });
            eprintln!(
                "[ORT] Binding {} to {} (vendor={}, id={}, dawnBackendType={})",
                onnx_path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                best.ep().unwrap_or("?"),
                vendor,
                best.hardware_device().id(),
                backend,
            );
            let ep_name = best.ep().unwrap_or("WebGpuExecutionProvider");
            let opts = vec![
                (format!("{}.dawnBackendType", ep_name), backend),
            ];
            builder = builder
                .with_devices([best], Some(&opts))
                .map_err(|e| format!("with_devices(webgpu): {}", e))?;
        } else {
            builder = builder
                .with_execution_providers([
                    WebGPUExecutionProvider::default().build(),
                    CPUExecutionProvider::default().build(),
                ])
                .map_err(|e| format!("execution_providers(webgpu): {}", e))?;
        }
    } else {
        builder = builder
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .map_err(|e| format!("execution_providers(cpu): {}", e))?;
    }

    model.add_external_weights(&mut builder)?;
    builder
        .commit_from_memory(&model.bytes)
        .map_err(|e| format!("load {}: {}", onnx_path.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn libs(names: &[&str]) -> Vec<(String, PathBuf)> {
        names.iter().map(|n| (n.to_string(), PathBuf::from("vendor").join(n))).collect()
    }

    #[test]
    fn vendor_folder_needs_its_own_core_and_registers_only_its_providers() {
        let win = libs(&[
            "cudnn64_9.dll",
            "onnxruntime.dll",
            "onnxruntime_providers_cuda.dll",
            "onnxruntime_providers_shared.dll",
            "onnxruntime_providers_tensorrt.dll",
            "onnxruntime_providers_webgpu.dll",
        ]);
        assert_eq!(vendor_core(&win), Some(PathBuf::from("vendor").join("onnxruntime.dll")));
        let names: Vec<String> = vendor_providers(&win).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["onnxruntime_providers_cuda", "onnxruntime_providers_tensorrt"]);

        let linux = libs(&["libcudnn.so.9", "libonnxruntime.so.1.32.0", "libonnxruntime_providers_migraphx.so"]);
        assert_eq!(vendor_core(&linux), Some(PathBuf::from("vendor").join("libonnxruntime.so.1.32.0")));
        let names: Vec<String> = vendor_providers(&linux).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["onnxruntime_providers_migraphx"]);

        assert_eq!(vendor_core(&libs(&["onnxruntime_providers_cuda.dll", "cudart64_13.dll"])), None);
    }

    #[test]
    fn vendor_gpu_providers_rank_cuda_before_tensorrt() {
        assert!(vendor_rank("CUDAExecutionProvider") < vendor_rank("MIGraphXExecutionProvider"));
        assert!(vendor_rank("OpenVINOExecutionProvider") < vendor_rank("SomeNewExecutionProvider"));
        assert!(vendor_rank("SomeNewExecutionProvider") < vendor_rank("TensorrtExecutionProvider"));
    }

    #[test]
    fn select_best_gpu_prefers_discrete_over_igpu_and_software() {
        let igpu_first = vec![
            GpuCandidate {
                vendor: "Intel".into(),
                description: "Intel UHD Graphics".into(),
                discrete: Some(false),
            },
            GpuCandidate {
                vendor: "NVIDIA".into(),
                description: "NVIDIA GeForce RTX 3090".into(),
                discrete: Some(true),
            },
        ];
        assert_eq!(select_best_gpu_index(&igpu_first), Some(1));

        let sw_first = vec![
            GpuCandidate {
                vendor: "Microsoft".into(),
                description: "Microsoft Basic Render Driver".into(),
                discrete: Some(true),
            },
            GpuCandidate {
                vendor: "AMD".into(),
                description: "AMD Radeon Graphics".into(),
                discrete: Some(false),
            },
        ];
        assert_eq!(select_best_gpu_index(&sw_first), Some(1));

        let dual_discrete = vec![
            GpuCandidate {
                vendor: "AMD".into(),
                description: "Radeon RX 7600".into(),
                discrete: Some(true),
            },
            GpuCandidate {
                vendor: "NVIDIA".into(),
                description: "GeForce RTX 4090".into(),
                discrete: Some(true),
            },
        ];
        // Two discrete cards: the first, the one the VRAM probe measures too.
        assert_eq!(select_best_gpu_index(&dual_discrete), Some(0));
        assert_eq!(select_best_gpu_index(&[]), None);
    }
}
