//! Polysprite kernels: pure operations on meshes and images (GLB IO, decimation, UVs, bake, rig,
//! palettes, figure count ...). Data in, data out: no app state, no HTTP, no GPU. The app
//! (`polysprite`), the studio kernel (`polysprite_studio_kernel`) and the GPU worker
//! (`polysprite_gpu`) all call these.

pub mod align3d;
pub mod anim3d;
pub mod bake;
pub mod bake3d;
pub mod bg_remover;
pub mod cutsuggest;
pub mod detail_texel;
pub mod error;
pub mod expressions;
pub mod fsio;
pub mod glb;
pub mod glb_io;
pub mod glb_patch;
pub mod guided_div4;
pub mod hidden_fill;
pub mod isosurface;
pub mod knife3d;
pub mod knife_caps;
mod mc_tables;
pub mod median_cut;
pub mod mesh_ops;
pub mod mvpaint;
pub mod npz_io;
pub mod outfit_ops;
pub mod outline;
mod paint_follow;
pub mod paint_layer;
pub mod palette_ops;
pub mod palette_tuner;
pub mod par;
pub mod parts3d;
pub mod pixel;
pub mod pixel_post;
pub mod plugin_ops;
pub mod png_optimize;
pub mod preview3d;
pub mod propicons;
pub mod raster;
pub mod retopo;
pub mod rig3d;
pub mod rig_api;
pub mod sculpt_layer;
pub mod sprite_cleanup;
pub mod symfill;
pub mod tex_post;
pub mod tone_match;
pub mod tpose_utils;
pub mod uv_unwrap;
pub mod weight_paint;

pub use error::{KernelError, KernelErrorKind};
