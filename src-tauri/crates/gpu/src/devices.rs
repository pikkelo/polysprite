use std::ffi::{c_char, CStr};

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlGpuDevice {
    index: i32,
    name: [c_char; 128],
    description: [c_char; 64],
    discrete: u8,
    vram_total: u64,
    vram_free: u64,
}

impl Default for GgmlGpuDevice {
    fn default() -> Self {
        Self { index: 0, name: [0; 128], description: [0; 64], discrete: 0, vram_total: 0, vram_free: 0 }
    }
}

extern "C" {
    fn polysprite_ggml_list_gpu_devices(out: *mut GgmlGpuDevice, max_devices: i32) -> i32;
}

/// Live GPU device and dedicated VRAM snapshot from GGML's Vulkan/Metal backend.
#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub description: String,
    pub discrete: bool,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
    pub vram_free_mb: f64,
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().trim().to_string()
}

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Query GGML GPU devices and live dedicated VRAM budget (via `ggml_backend_dev_get_props`).
pub fn ggml_gpu_devices() -> Vec<GpuDeviceInfo> {
    let mut raw = [GgmlGpuDevice::default(); 16];
    let count = unsafe { polysprite_ggml_list_gpu_devices(raw.as_mut_ptr(), raw.len() as i32) };
    let n = (count.max(0) as usize).min(raw.len());
    raw[..n]
        .iter()
        .map(|dev| {
            let total_mb = (dev.vram_total as f64) / (1024.0 * 1024.0);
            let free_mb = (dev.vram_free as f64) / (1024.0 * 1024.0);
            GpuDeviceInfo {
                index: dev.index.max(0) as usize,
                name: c_buf_to_string(&dev.name),
                description: c_buf_to_string(&dev.description),
                discrete: dev.discrete != 0,
                vram_total_mb: round1(total_mb),
                vram_used_mb: round1((total_mb - free_mb).max(0.0)),
                vram_free_mb: round1(free_mb),
            }
        })
        .collect()
}
