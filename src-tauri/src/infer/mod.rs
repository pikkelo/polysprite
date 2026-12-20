//! The GPU worker and its CPU maths, re-exported from the `polysprite_gpu` and `polysprite_kernels`
//! crates so `crate::infer::*` paths keep working.

pub use polysprite_gpu::{hy3d, sd_ffi, worker};
pub use polysprite_kernels::{bake, glb, isosurface, mvpaint, raster};
