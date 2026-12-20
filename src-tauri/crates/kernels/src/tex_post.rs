//! The texture post-process on data (moved from the app's `routes_palette.rs`): the texture settings
//! (`normalize_tex_post_cfg`), the view-palette plan, the tuner inputs, and the atlas pass that turns
//! `baked_raw.glb` into `final.glb` (palette remap or ramp tuner, atlas size, sampler).
//!
//! The session parts stay in the app: it gathers a `PostSources` (the concept and T-pose images, the
//! outfit's `view_palette.json`, the folders palettes are read from) and calls these. `texture_post_glb`
//! is the whole atlas pass in one call, as `apply_texture_post_for_outfit` runs it.

use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbImage};
use serde_json::{json, Value};

use crate::error::KernelError;
use crate::glb_patch::GlbDoc;
use crate::palette_ops::{
    downscale_atlas_rgb, load_palette_anchors, load_preset_authored_ramps, parse_bayer_order,
    parse_palette_anchors, parse_preset_authored_ramps, patch_glb_atlas_bytes, short_hash_bytes,
    try_load_preset_palette,
};
use crate::palette_tuner::{normalize_recipe, recipe_is_active, tune_atlas};
use crate::pixel::remap_palette;
use crate::pixel_post::{
    builtin_palette, extract_palette_kmeans, load_palette_rgb, read_palette_meta_bytes,
    read_palette_strip_bytes,
};

const PALETTE_MAX_COLORS: usize = 256;

// ---------------------------------------------------------------------------
// Texture settings
// ---------------------------------------------------------------------------

/// The texture settings `current` with the concept's pixel settings (`concept_cfg`) applied. The app
/// passes both complete, over its own defaults.
fn sync_tex_cfg_from_concept(concept_cfg: &Value, current: &Value) -> Value {
    let c = concept_cfg;
    let c_enabled = c.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
    let c_pal = if c_enabled {
        c.get("palette_mode").and_then(|v| v.as_str()).unwrap_or("auto")
    } else {
        "none"
    };
    let eff_pal = match c_pal {
        "none" | "preset" | "auto" => c_pal,
        _ => "auto",
    };
    let c_grid = if c_enabled {
        c.get("grid_mode").and_then(|v| v.as_str()).unwrap_or("div4")
    } else {
        "none"
    };
    // The sync covers palette and dither. Atlas size and filtering follow the concept only until the
    // person picks their own (0 = 2048 is a real choice, not "unset").
    let own_size = current.get("tex_size").and_then(|v| v.as_u64());
    let own_nearest = current.get("nearest_sampler").and_then(|v| v.as_bool());
    let mut out = if current.is_object() { current.clone() } else { json!({}) };
    out["enabled"] = json!(true);
    out["sync_with_concept"] = json!(true);
    out["tex_size"] = json!(own_size.unwrap_or(if c_enabled { 512 } else { 0 }));
    out["palette_mode"] = json!(eff_pal);
    out["palette_name"] = json!(c
        .get("palette_name")
        .and_then(|v| v.as_str())
        .unwrap_or("resurrect-64-1x.png"));
    out["auto_colors"] = json!(c.get("auto_colors").and_then(|v| v.as_u64()).unwrap_or(24));
    out["dither"] = json!(if c_enabled {
        c.get("dither").and_then(|v| v.as_str()).unwrap_or("none")
    } else {
        "none"
    });
    out["dither_amount"] = json!(c.get("dither_amount").and_then(|v| v.as_f64()).unwrap_or(0.1));
    out["nearest_sampler"] = json!(own_nearest.unwrap_or(c_enabled && c_grid != "none"));
    out
}

/// The texture settings a request runs with: `raw_cfg` (the request's) over `base_cfg` (the
/// session's, over the app's defaults), synced with the concept's pixel settings (`concept_cfg`) when
/// `sync_with_concept` is on (`default_sync` when neither says; off when nothing says).
pub fn normalize_tex_post_cfg(
    raw_cfg: Option<&Value>,
    base_cfg: Option<&Value>,
    default_sync: Option<bool>,
    concept_cfg: Option<&Value>,
) -> Value {
    let mut base = json!({"sync_with_concept": default_sync.unwrap_or(false)});
    if let (Some(bm), Some(in_m)) = (base.as_object_mut(), base_cfg.and_then(|v| v.as_object())) {
        for (k, v) in in_m {
            bm.insert(k.clone(), v.clone());
        }
    }
    base["enabled"] = json!(true);

    match raw_cfg.and_then(|v| v.as_object()) {
        None => {
            let tsz = base.get("tex_size").and_then(|v| v.as_u64()).unwrap_or(0);
            base["tex_size"] = json!(tsz);
            if base
                .get("sync_with_concept")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                if let Some(cc) = concept_cfg {
                    sync_tex_cfg_from_concept(cc, &base)
                } else {
                    base
                }
            } else {
                base
            }
        }
        Some(raw_obj) => {
            let has_explicit_sync = raw_obj.contains_key("sync_with_concept");
            let mut merged = base;
            if let Some(mm) = merged.as_object_mut() {
                for (k, v) in raw_obj {
                    mm.insert(k.clone(), v.clone());
                }
                mm.insert("enabled".into(), json!(true));
            }
            if !has_explicit_sync {
                if let Some(ds) = default_sync {
                    merged["sync_with_concept"] = json!(ds);
                }
            }
            let sync_on = merged
                .get("sync_with_concept")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            merged["sync_with_concept"] = json!(sync_on);
            let tsz = merged.get("tex_size").and_then(|v| v.as_u64()).unwrap_or(0);
            merged["tex_size"] = json!(tsz);
            if sync_on {
                if let Some(cc) = concept_cfg {
                    sync_tex_cfg_from_concept(cc, &merged)
                } else {
                    merged
                }
            } else {
                merged
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The view palette and the tuner's inputs
// ---------------------------------------------------------------------------

/// What the texture post reads besides the atlas and its settings.
#[derive(Clone, Copy)]
pub struct PostSources<'a> {
    /// The project's concept image.
    pub concept: Option<&'a DynamicImage>,
    /// The outfit's T-pose image.
    pub tpose: Option<&'a DynamicImage>,
    /// The outfit's `view_palette.json` (`{}` when there is none).
    pub view_state: &'a Value,
    /// The project folder (for `project:` palettes).
    pub workspace_dir: Option<&'a Path>,
    /// The preset palettes folder.
    pub palettes_dir: &'a Path,
}

/// The palette's reference image for `mode`: the T-pose first for "tpose", else the concept first.
fn ref_for_mode<'a>(src: &PostSources<'a>, mode: &str) -> Option<&'a DynamicImage> {
    if mode == "tpose" {
        src.tpose.or(src.concept)
    } else {
        src.concept.or(src.tpose)
    }
}

/// The signature of the view palette these settings would bake with (compared with the one in
/// `view_palette.json`): "off", "preset:<name>:<hash>", "<mode>:<k>:<hash>", "auto-<src>:<k>:<hash>"
/// or "auto:<k>".
pub fn view_palette_plan_sig(cfg: &Value, src: &PostSources) -> String {
    let mode = cfg
        .get("palette_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    let k = cfg
        .get("auto_colors")
        .and_then(|v| v.as_u64())
        .unwrap_or(24)
        .clamp(2, 256);
    if mode == "none"
        || !cfg
            .get("palette_views")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
    {
        return "off".to_string();
    }
    if mode == "preset" {
        let name = cfg.get("palette_name").and_then(|v| v.as_str()).unwrap_or("");
        if let Some(pal) = try_load_preset_palette(name, src.workspace_dir, src.palettes_dir) {
            let flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
            return format!("preset:{}:{}", name, short_hash_bytes(&flat));
        }
    }
    if mode == "concept" || mode == "tpose" {
        if let Some(im) = ref_for_mode(src, mode) {
            let raw = im.to_rgb8();
            return format!("{}:{}:{}", mode, k, short_hash_bytes(raw.as_raw()));
        }
    }
    let st = src.view_state;
    let auto_src = cfg
        .get("auto_source")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "views" | "concept" | "mix"))
        .or_else(|| {
            st.get("auto_source")
                .and_then(|v| v.as_str())
                .filter(|s| matches!(*s, "views" | "concept" | "mix"))
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "views".to_string());
    if auto_src == "concept" || auto_src == "mix" {
        if let Some(im) = src.concept.or(src.tpose) {
            let raw = im.to_rgb8();
            return format!("auto-{}:{}:{}", auto_src, k, short_hash_bytes(raw.as_raw()));
        }
    }
    format!("auto:{}", k)
}

/// The palette the views were baked with, when `view_palette.json` has one and it matches what these
/// settings would bake with now.
pub fn baked_view_palette(cfg: &Value, src: &PostSources) -> Option<Vec<[u8; 3]>> {
    let st = src.view_state;
    let sig = st.get("sig").and_then(|v| v.as_str()).unwrap_or("off");
    if sig == "off" || sig != view_palette_plan_sig(cfg, src) {
        return None;
    }
    let arr = st.get("palette")?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let rgb = item.as_array()?;
        if rgb.len() != 3 {
            return None;
        }
        out.push([
            rgb[0].as_u64()? as u8,
            rgb[1].as_u64()? as u8,
            rgb[2].as_u64()? as u8,
        ]);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Whether the atlas is downscaled by mode (the views were snapped to a palette that still applies).
pub fn view_palette_use_mode(cfg: &Value, src: &PostSources) -> bool {
    if baked_view_palette(cfg, src).is_none() {
        return false;
    }
    let st = src.view_state;
    if let Some(snapped) = st.get("views_snapped").and_then(|v| v.as_bool()) {
        snapped
    } else {
        st.get("seam_mode").and_then(|v| v.as_str()) == Some("nearest")
    }
}

/// The k-means palette the tuner seeds with (`k` clamped to 2..256, opaque pixels only).
pub fn kmeans_seeds(img: &DynamicImage, k: usize) -> Vec<[u8; 3]> {
    extract_palette_kmeans(img, k.clamp(2, PALETTE_MAX_COLORS), true)
}

/// The palette tuner's inputs for an atlas.
#[derive(Clone, Debug, Default)]
pub struct TunerInputs {
    pub seeds: Vec<[u8; 3]>,
    pub preset: Option<Vec<[u8; 3]>>,
    pub preset_name: String,
    pub preset_ramps: Option<Vec<Vec<usize>>>,
    pub preset_ramp_names: Vec<String>,
    pub preset_anchors: Option<Vec<[u8; 3]>>,
}

/// The tuner's seeds and target palette for `atlas` under `cfg`. `kmeans` is `kmeans_seeds` (the app
/// passes a cached one).
pub fn resolve_tuner_inputs(
    cfg: &Value,
    src: &PostSources,
    atlas: &RgbImage,
    kmeans: &dyn Fn(&DynamicImage, usize) -> Vec<[u8; 3]>,
) -> TunerInputs {
    let mode = cfg
        .get("palette_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    let k = cfg
        .get("auto_colors")
        .and_then(|v| v.as_u64())
        .unwrap_or(32)
        .clamp(2, 256) as usize;
    let atlas_dyn = DynamicImage::ImageRgb8(atlas.clone());
    let ws = src.workspace_dir;

    if mode == "preset" {
        let name = cfg.get("palette_name").and_then(|v| v.as_str()).unwrap_or("");
        if let Some(preset) = try_load_preset_palette(name, ws, src.palettes_dir) {
            let (p_ramps, p_names) = match load_preset_authored_ramps(name, &preset, ws) {
                Some((r, n)) => (Some(r), n),
                None => (None, Vec::new()),
            };
            let p_anchors = load_palette_anchors(name, &preset, ws);
            return TunerInputs {
                seeds: kmeans(&atlas_dyn, k),
                preset: Some(preset),
                preset_name: name.to_string(),
                preset_ramps: p_ramps,
                preset_ramp_names: p_names,
                preset_anchors: p_anchors,
            };
        }
    }

    let sync_concept = cfg
        .get("sync_with_concept")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if mode == "concept" || (sync_concept && mode == "auto") {
        if let Some(ref_im) = src.concept.or(src.tpose) {
            return TunerInputs {
                seeds: kmeans(&atlas_dyn, k),
                preset: Some(kmeans(ref_im, k)),
                preset_name: "Concept".to_string(),
                ..Default::default()
            };
        }
    }

    if let Some(vp) = baked_view_palette(cfg, src) {
        return TunerInputs { seeds: vp, ..Default::default() };
    }

    if mode == "tpose" {
        if let Some(ref_im) = src.tpose.or(src.concept) {
            return TunerInputs { seeds: kmeans(ref_im, k), ..Default::default() };
        }
    }

    TunerInputs { seeds: kmeans(&atlas_dyn, k), ..Default::default() }
}

// ---------------------------------------------------------------------------
// The atlas pass
// ---------------------------------------------------------------------------

/// Everything the atlas pass needs, worked out from the settings before the atlas is read.
#[derive(Clone, Debug)]
pub struct AtlasPlan {
    /// The tuner's inputs and recipe when the tuner is on (it then replaces the palette remap).
    pub tuner: Option<(TunerInputs, Value)>,
    pub palette_mode: String,
    pub palette_name: String,
    pub auto_colors: usize,
    pub dither: String,
    pub dither_amount: f32,
    /// The palette the views were baked with (used as is when there is one).
    pub view_palette: Option<Vec<[u8; 3]>>,
    /// The reference image for "concept" / "tpose" palettes.
    pub ref_image: Option<DynamicImage>,
    pub workspace_dir: Option<PathBuf>,
    pub palettes_dir: PathBuf,
}

/// The atlas settings: `(tex_size, nearest_sampler)`.
pub fn atlas_settings(cfg: &Value) -> (u32, bool) {
    let tex_size = cfg.get("tex_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let nearest = cfg
        .get("nearest_sampler")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    (tex_size, nearest)
}

/// Whether the ramp tuner runs for `cfg`.
pub fn tuner_on(cfg: &Value) -> bool {
    let pal_mode = cfg
        .get("palette_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    pal_mode != "none" && recipe_is_active(cfg.get("palette_tuner"))
}

/// The atlas pass's plan for `cfg` (`tuner`: the tuner inputs when `tuner_on(cfg)`).
pub fn atlas_plan(cfg: &Value, src: &PostSources, view_palette: Option<Vec<[u8; 3]>>, tuner: Option<TunerInputs>) -> AtlasPlan {
    let dither = cfg
        .get("dither")
        .and_then(|v| v.as_str())
        .unwrap_or("none")
        .to_string();
    let dither_amount = cfg
        .get("dither_amount")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.1) as f32;
    let palette_mode = cfg
        .get("palette_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("none")
        .to_string();
    let palette_name = cfg
        .get("palette_name")
        .and_then(|v| v.as_str())
        .unwrap_or("resurrect-64-1x.png")
        .to_string();
    let auto_colors = cfg
        .get("auto_colors")
        .and_then(|v| v.as_u64())
        .unwrap_or(24)
        .clamp(2, 256) as usize;
    let recipe = normalize_recipe(cfg.get("palette_tuner"));
    AtlasPlan {
        tuner: tuner.map(|t| (t, recipe)),
        ref_image: ref_for_mode(src, &palette_mode).cloned(),
        palette_mode,
        palette_name,
        auto_colors,
        dither,
        dither_amount,
        view_palette,
        workspace_dir: src.workspace_dir.map(Path::to_path_buf),
        palettes_dir: src.palettes_dir.to_path_buf(),
    }
}

/// The atlas pass on one atlas: the ramp tuner, or the remap to the palette (the baked view palette,
/// the concept / T-pose k-means, or the preset or auto palette), or the atlas as it is.
pub fn post_atlas(atlas_rgb: &RgbImage, plan: &AtlasPlan) -> Result<RgbImage, String> {
    if let Some((inputs, recipe)) = &plan.tuner {
        let res = tune_atlas(
            atlas_rgb,
            &inputs.seeds,
            recipe,
            inputs.preset.as_deref(),
            &plan.dither,
            plan.dither_amount,
            1,
            &inputs.preset_name,
            false,
            inputs.preset_ramps.as_deref(),
            inputs.preset_anchors.as_deref(),
        )?;
        return Ok(res.image);
    }

    let pal_mode = plan.palette_mode.as_str();
    if pal_mode.is_empty() || pal_mode == "none" {
        return Ok(atlas_rgb.clone());
    }

    let ws_dir = plan.workspace_dir.as_deref();
    let out_pal: Option<Vec<[u8; 3]>> = if let Some(vp) = plan.view_palette.clone() {
        Some(vp)
    } else if pal_mode == "concept" || pal_mode == "tpose" {
        let ref_dyn = plan
            .ref_image
            .clone()
            .unwrap_or_else(|| DynamicImage::ImageRgb8(atlas_rgb.clone()));
        Some(extract_palette_kmeans(&ref_dyn, plan.auto_colors, true))
    } else {
        let ref_dyn = DynamicImage::ImageRgb8(atlas_rgb.clone());
        load_palette_rgb(
            pal_mode,
            &plan.palette_name,
            plan.auto_colors,
            &ref_dyn,
            true,
            ws_dir,
            &plan.palettes_dir,
        )
    };

    let Some(pal) = out_pal.filter(|p| !p.is_empty()) else {
        return Ok(atlas_rgb.clone());
    };
    let anchors = if pal_mode == "preset" {
        load_palette_anchors(&plan.palette_name, &pal, ws_dir)
    } else {
        None
    };
    let match_pal = anchors.as_deref().unwrap_or(&pal);
    let match_flat: Vec<u8> = match_pal.iter().flat_map(|c| c.iter().copied()).collect();
    let out_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
    let (w, h) = (atlas_rgb.width() as usize, atlas_rgb.height() as usize);
    let mapped = remap_palette(
        h,
        w,
        atlas_rgb.as_raw(),
        &match_flat,
        &out_flat,
        true,
        parse_bayer_order(&plan.dither),
        plan.dither_amount,
        1,
    )?;
    RgbImage::from_raw(atlas_rgb.width(), atlas_rgb.height(), mapped)
        .ok_or_else(|| "remap atlas dimensions mismatch".to_string())
}

/// The atlas the tuner reads (the app caches it): the GLB's base colour texture as RGB, downscaled to
/// `tex_size` by mode or BOX.
pub fn pre_atlas(raw_glb: &[u8], tex_size: u32, use_mode: bool) -> Result<RgbImage, String> {
    let doc = GlbDoc::from_bytes(raw_glb)?;
    let png = doc
        .base_color_png()
        .ok_or_else(|| "GLB has no embedded texture.".to_string())?;
    let base = image::load_from_memory(&png).map_err(|e| format!("decode glb texture: {}", e))?;
    downscale_atlas_rgb(&base.to_rgb8(), tex_size, use_mode)
}

/// The atlas pass's plan from the settings, as the app works it out: the view palette, mode
/// downscale, and (when the tuner is on) its inputs from `pre_atlas(tex_size, use_mode)`.
pub fn plan_texture_post(
    cfg: &Value,
    src: &PostSources,
    pre_atlas: &mut dyn FnMut(u32, bool) -> Result<RgbImage, String>,
    kmeans: &dyn Fn(&DynamicImage, usize) -> Vec<[u8; 3]>,
) -> Result<(AtlasPlan, bool), String> {
    let use_mode = view_palette_use_mode(cfg, src);
    let view_pal = baked_view_palette(cfg, src);
    let tuner = if tuner_on(cfg) {
        let (tsz, _) = atlas_settings(cfg);
        let pre = pre_atlas(tsz, use_mode)?;
        Some(resolve_tuner_inputs(cfg, src, &pre, kmeans))
    } else {
        None
    };
    Ok((atlas_plan(cfg, src, view_pal, tuner), use_mode))
}

/// `final.glb` from `baked_raw.glb` (both as bytes): the whole atlas pass of
/// `apply_texture_post_for_outfit` for the settings `cfg` (already normalized, with
/// `palette_tuner_applied`). The touch-ups, face and re-rig come after (`paint_layer`).
/// `plan_glb`: plan the pass (the tuner's seeds) from this GLB's atlas instead of `raw_glb`'s, so an
/// edited copy of a raw bake gets exactly the colours of the outfit's own pass.
pub fn texture_post_glb(raw_glb: &[u8], plan_glb: Option<&[u8]>, cfg: &Value, src: &PostSources) -> Result<Vec<u8>, String> {
    let plan_src = plan_glb.unwrap_or(raw_glb);
    let mut pre = |tsz: u32, use_mode: bool| pre_atlas(plan_src, tsz, use_mode);
    let (plan, use_mode) = plan_texture_post(cfg, src, &mut pre, &kmeans_seeds)?;
    let (tex_size, nearest) = atlas_settings(cfg);
    patch_glb_atlas_bytes(raw_glb, tex_size, nearest, use_mode, |a| post_atlas(a, &plan))
}

// ---------------------------------------------------------------------------
// Pure zero-disk-I/O texture post-processing (pre-resolved RGB palettes, KernelError)
// ---------------------------------------------------------------------------

/// A preset/project palette resolved into memory ahead of time (zero disk I/O inside `tex_post`).
#[derive(Clone, Debug, Default)]
pub struct ResolvedPresetPalette {
    pub name: String,
    pub colors: Vec<[u8; 3]>,
    pub anchors: Option<Vec<[u8; 3]>>,
    pub ramps: Option<Vec<Vec<usize>>>,
    pub ramp_names: Vec<String>,
}

impl ResolvedPresetPalette {
    /// Decode a preset/project palette directly from its PNG strip bytes (including `tEXt` anchors and ramps).
    pub fn from_strip_png(name: impl Into<String>, png_bytes: &[u8]) -> Result<Self, KernelError> {
        let colors = read_palette_strip_bytes(png_bytes)?;
        if colors.is_empty() {
            return Err(KernelError::invalid("palette strip contains no colors"));
        }
        let meta = read_palette_meta_bytes(png_bytes);
        let anchors = parse_palette_anchors(&colors, &meta);
        let (ramps, ramp_names) = match parse_preset_authored_ramps(&colors, &meta) {
            Some((r, n)) => (Some(r), n),
            None => (None, Vec::new()),
        };
        Ok(Self {
            name: name.into(),
            colors,
            anchors,
            ramps,
            ramp_names,
        })
    }

    /// Construct from explicit resolved RGB colors.
    pub fn from_rgb(name: impl Into<String>, colors: Vec<[u8; 3]>) -> Self {
        Self {
            name: name.into(),
            colors,
            ..Default::default()
        }
    }
}

/// Pure, path-free equivalent of [`PostSources`] for `studio-kernel`.
#[derive(Clone, Copy)]
pub struct PurePostSources<'a> {
    pub concept: Option<&'a DynamicImage>,
    pub tpose: Option<&'a DynamicImage>,
    pub view_state: &'a Value,
    pub preset_palette: Option<&'a ResolvedPresetPalette>,
}

/// Pure, path-free equivalent of [`AtlasPlan`].
#[derive(Clone, Debug)]
pub struct PureAtlasPlan {
    pub tuner: Option<(TunerInputs, Value)>,
    pub palette_mode: String,
    pub palette_name: String,
    pub auto_colors: usize,
    pub dither: String,
    pub dither_amount: f32,
    pub view_palette: Option<Vec<[u8; 3]>>,
    pub ref_image: Option<DynamicImage>,
    pub preset_palette: Option<ResolvedPresetPalette>,
}

fn ref_for_mode_pure<'a>(src: &PurePostSources<'a>, mode: &str) -> Option<&'a DynamicImage> {
    if mode == "tpose" {
        src.tpose.or(src.concept)
    } else {
        src.concept.or(src.tpose)
    }
}

fn resolve_preset_colors(cfg_name: &str, preset: Option<&ResolvedPresetPalette>) -> Option<Vec<[u8; 3]>> {
    if let Some(p) = preset.filter(|p| !p.colors.is_empty()) {
        return Some(p.colors.clone());
    }
    builtin_palette(cfg_name)
}

/// Pure path-free equivalent of [`view_palette_plan_sig`].
pub fn view_palette_plan_sig_pure(cfg: &Value, src: &PurePostSources) -> String {
    let mode = cfg.get("palette_mode").and_then(|v| v.as_str()).unwrap_or("none");
    let k = cfg.get("auto_colors").and_then(|v| v.as_u64()).unwrap_or(24).clamp(2, 256);
    if mode == "none" || !cfg.get("palette_views").and_then(|v| v.as_bool()).unwrap_or(true) {
        return "off".to_string();
    }
    if mode == "preset" {
        let name = cfg.get("palette_name").and_then(|v| v.as_str()).unwrap_or("");
        if let Some(pal) = resolve_preset_colors(name, src.preset_palette) {
            let flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
            return format!("preset:{}:{}", name, short_hash_bytes(&flat));
        }
    }
    if mode == "concept" || mode == "tpose" {
        if let Some(im) = ref_for_mode_pure(src, mode) {
            let raw = im.to_rgb8();
            return format!("{}:{}:{}", mode, k, short_hash_bytes(raw.as_raw()));
        }
    }
    let st = src.view_state;
    let auto_src = cfg
        .get("auto_source")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "views" | "concept" | "mix"))
        .or_else(|| {
            st.get("auto_source")
                .and_then(|v| v.as_str())
                .filter(|s| matches!(*s, "views" | "concept" | "mix"))
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "views".to_string());
    if auto_src == "concept" || auto_src == "mix" {
        if let Some(im) = src.concept.or(src.tpose) {
            let raw = im.to_rgb8();
            return format!("auto-{}:{}:{}", auto_src, k, short_hash_bytes(raw.as_raw()));
        }
    }
    format!("auto:{}", k)
}

/// Pure path-free equivalent of [`baked_view_palette`].
pub fn baked_view_palette_pure(cfg: &Value, src: &PurePostSources) -> Option<Vec<[u8; 3]>> {
    let st = src.view_state;
    let sig = st.get("sig").and_then(|v| v.as_str()).unwrap_or("off");
    if sig == "off" || sig != view_palette_plan_sig_pure(cfg, src) {
        return None;
    }
    let arr = st.get("palette")?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let rgb = item.as_array()?;
        if rgb.len() != 3 {
            return None;
        }
        out.push([
            rgb[0].as_u64()? as u8,
            rgb[1].as_u64()? as u8,
            rgb[2].as_u64()? as u8,
        ]);
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Pure path-free equivalent of [`view_palette_use_mode`].
pub fn view_palette_use_mode_pure(cfg: &Value, src: &PurePostSources) -> bool {
    if baked_view_palette_pure(cfg, src).is_none() {
        return false;
    }
    let st = src.view_state;
    if let Some(snapped) = st.get("views_snapped").and_then(|v| v.as_bool()) {
        snapped
    } else {
        st.get("seam_mode").and_then(|v| v.as_str()) == Some("nearest")
    }
}

/// Pure path-free equivalent of [`resolve_tuner_inputs`].
pub fn resolve_tuner_inputs_pure(
    cfg: &Value,
    src: &PurePostSources,
    atlas: &RgbImage,
    kmeans: &dyn Fn(&DynamicImage, usize) -> Vec<[u8; 3]>,
) -> TunerInputs {
    let mode = cfg.get("palette_mode").and_then(|v| v.as_str()).unwrap_or("none");
    let k = cfg.get("auto_colors").and_then(|v| v.as_u64()).unwrap_or(32).clamp(2, 256) as usize;
    let atlas_dyn = DynamicImage::ImageRgb8(atlas.clone());

    if mode == "preset" {
        let name = cfg.get("palette_name").and_then(|v| v.as_str()).unwrap_or("");
        if let Some(preset) = resolve_preset_colors(name, src.preset_palette) {
            let p_ramps = src.preset_palette.and_then(|p| p.ramps.clone());
            let p_names = src
                .preset_palette
                .map(|p| p.ramp_names.clone())
                .unwrap_or_default();
            let p_anchors = src.preset_palette.and_then(|p| p.anchors.clone());
            return TunerInputs {
                seeds: kmeans(&atlas_dyn, k),
                preset: Some(preset),
                preset_name: name.to_string(),
                preset_ramps: p_ramps,
                preset_ramp_names: p_names,
                preset_anchors: p_anchors,
            };
        }
    }

    let sync_concept = cfg.get("sync_with_concept").and_then(|v| v.as_bool()).unwrap_or(false);
    if mode == "concept" || (sync_concept && mode == "auto") {
        if let Some(ref_im) = src.concept.or(src.tpose) {
            return TunerInputs {
                seeds: kmeans(&atlas_dyn, k),
                preset: Some(kmeans(ref_im, k)),
                preset_name: "Concept".to_string(),
                ..Default::default()
            };
        }
    }

    if let Some(vp) = baked_view_palette_pure(cfg, src) {
        return TunerInputs { seeds: vp, ..Default::default() };
    }

    if mode == "tpose" {
        if let Some(ref_im) = src.tpose.or(src.concept) {
            return TunerInputs { seeds: kmeans(ref_im, k), ..Default::default() };
        }
    }

    TunerInputs { seeds: kmeans(&atlas_dyn, k), ..Default::default() }
}

/// Pure path-free equivalent of [`atlas_plan`].
pub fn atlas_plan_pure(
    cfg: &Value,
    src: &PurePostSources,
    view_palette: Option<Vec<[u8; 3]>>,
    tuner: Option<TunerInputs>,
) -> PureAtlasPlan {
    let dither = cfg.get("dither").and_then(|v| v.as_str()).unwrap_or("none").to_string();
    let dither_amount = cfg.get("dither_amount").and_then(|v| v.as_f64()).unwrap_or(0.1) as f32;
    let palette_mode = cfg.get("palette_mode").and_then(|v| v.as_str()).unwrap_or("none").to_string();
    let palette_name = cfg
        .get("palette_name")
        .and_then(|v| v.as_str())
        .unwrap_or("resurrect-64-1x.png")
        .to_string();
    let auto_colors = cfg.get("auto_colors").and_then(|v| v.as_u64()).unwrap_or(24).clamp(2, 256) as usize;
    let recipe = normalize_recipe(cfg.get("palette_tuner"));
    PureAtlasPlan {
        tuner: tuner.map(|t| (t, recipe)),
        ref_image: ref_for_mode_pure(src, &palette_mode).cloned(),
        palette_mode,
        palette_name,
        auto_colors,
        dither,
        dither_amount,
        view_palette,
        preset_palette: src.preset_palette.cloned(),
    }
}

/// Pure path-free equivalent of [`post_atlas`], returning `Result<RgbImage, KernelError>`.
pub fn post_atlas_pure(atlas_rgb: &RgbImage, plan: &PureAtlasPlan) -> Result<RgbImage, KernelError> {
    if let Some((inputs, recipe)) = &plan.tuner {
        let res = tune_atlas(
            atlas_rgb,
            &inputs.seeds,
            recipe,
            inputs.preset.as_deref(),
            &plan.dither,
            plan.dither_amount,
            1,
            &inputs.preset_name,
            false,
            inputs.preset_ramps.as_deref(),
            inputs.preset_anchors.as_deref(),
        )
        .map_err(KernelError::invalid)?;
        return Ok(res.image);
    }

    let pal_mode = plan.palette_mode.as_str();
    if pal_mode.is_empty() || pal_mode == "none" {
        return Ok(atlas_rgb.clone());
    }

    let out_pal: Option<Vec<[u8; 3]>> = if let Some(vp) = plan.view_palette.clone() {
        Some(vp)
    } else if pal_mode == "concept" || pal_mode == "tpose" {
        let ref_dyn = plan
            .ref_image
            .clone()
            .unwrap_or_else(|| DynamicImage::ImageRgb8(atlas_rgb.clone()));
        Some(extract_palette_kmeans(&ref_dyn, plan.auto_colors, true))
    } else if pal_mode == "preset" {
        resolve_preset_colors(&plan.palette_name, plan.preset_palette.as_ref()).or_else(|| {
            let ref_dyn = DynamicImage::ImageRgb8(atlas_rgb.clone());
            Some(extract_palette_kmeans(&ref_dyn, plan.auto_colors.max(2), true))
        })
    } else {
        let ref_dyn = DynamicImage::ImageRgb8(atlas_rgb.clone());
        Some(extract_palette_kmeans(&ref_dyn, plan.auto_colors.max(2), true))
    };

    let Some(pal) = out_pal.filter(|p| !p.is_empty()) else {
        return Ok(atlas_rgb.clone());
    };
    let anchors = if pal_mode == "preset" {
        plan.preset_palette
            .as_ref()
            .and_then(|p| p.anchors.as_ref())
            .filter(|a| a.len() == pal.len())
            .cloned()
    } else {
        None
    };
    let match_pal = anchors.as_deref().unwrap_or(&pal);
    let match_flat: Vec<u8> = match_pal.iter().flat_map(|c| c.iter().copied()).collect();
    let out_flat: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
    let (w, h) = (atlas_rgb.width() as usize, atlas_rgb.height() as usize);
    let mapped = remap_palette(
        h,
        w,
        atlas_rgb.as_raw(),
        &match_flat,
        &out_flat,
        true,
        parse_bayer_order(&plan.dither),
        plan.dither_amount,
        1,
    )
    .map_err(KernelError::invalid)?;
    RgbImage::from_raw(atlas_rgb.width(), atlas_rgb.height(), mapped)
        .ok_or_else(|| KernelError::internal("remap atlas dimensions mismatch"))
}

/// Pure path-free equivalent of [`plan_texture_post`].
pub fn plan_texture_post_pure(
    cfg: &Value,
    src: &PurePostSources,
    pre_atlas_fn: &mut dyn FnMut(u32, bool) -> Result<RgbImage, KernelError>,
    kmeans: &dyn Fn(&DynamicImage, usize) -> Vec<[u8; 3]>,
) -> Result<(PureAtlasPlan, bool), KernelError> {
    let use_mode = view_palette_use_mode_pure(cfg, src);
    let view_pal = baked_view_palette_pure(cfg, src);
    let tuner = if tuner_on(cfg) {
        let (tsz, _) = atlas_settings(cfg);
        let pre = pre_atlas_fn(tsz, use_mode)?;
        Some(resolve_tuner_inputs_pure(cfg, src, &pre, kmeans))
    } else {
        None
    };
    Ok((atlas_plan_pure(cfg, src, view_pal, tuner), use_mode))
}

/// Pure zero-disk-I/O equivalent of [`texture_post_glb`], returning `Result<Vec<u8>, KernelError>`.
pub fn texture_post_glb_pure(
    raw_glb: &[u8],
    plan_glb: Option<&[u8]>,
    cfg: &Value,
    src: &PurePostSources,
) -> Result<Vec<u8>, KernelError> {
    let plan_src = plan_glb.unwrap_or(raw_glb);
    let mut pre = |tsz: u32, use_mode: bool| {
        pre_atlas(plan_src, tsz, use_mode).map_err(KernelError::invalid)
    };
    let (plan, use_mode) = plan_texture_post_pure(cfg, src, &mut pre, &kmeans_seeds)?;
    let (tex_size, nearest) = atlas_settings(cfg);
    patch_glb_atlas_bytes(raw_glb, tex_size, nearest, use_mode, |a| {
        post_atlas_pure(a, &plan).map_err(|e| e.message)
    })
    .map_err(KernelError::invalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_io::{save_glb, MeshData};
    use crate::pixel_post::{encode_palette_strip_bytes, inspect_glb_atlas_bytes};
    use image::{ImageFormat, Rgb};
    use std::collections::HashMap;
    use std::io::Cursor;

    #[test]
    fn tex_post_pure_bytes_pipeline_uses_resolved_palette_without_disk_io() {
        let mut atlas = RgbImage::new(32, 32);
        for (x, y, p) in atlas.enumerate_pixels_mut() {
            *p = if x < 16 && y < 16 { Rgb([210, 40, 40]) } else { Rgb([30, 120, 220]) };
        }
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(atlas)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let glb = save_glb(&MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            texture_png: Some(png),
            alpha_cutout: false,
        })
        .unwrap();

        let pal_colors = [[15, 56, 15], [155, 188, 15]];
        let strip_png = encode_palette_strip_bytes(&pal_colors, &HashMap::new()).unwrap();
        let preset = ResolvedPresetPalette::from_strip_png("custom", &strip_png).unwrap();
        let empty = json!({});
        let src = PurePostSources {
            concept: None,
            tpose: None,
            view_state: &empty,
            preset_palette: Some(&preset),
        };
        let cfg = json!({
            "palette_mode": "preset",
            "palette_name": "custom",
            "tex_size": 32,
            "nearest_sampler": true,
            "dither": "none",
            "dither_amount": 0.0
        });
        let out_glb = texture_post_glb_pure(&glb, None, &cfg, &src).unwrap();
        let info = inspect_glb_atlas_bytes(&out_glb).unwrap();
        assert_eq!(info["width"], 32);
        assert_eq!(info["nearest"], true);
        assert!(info["colors"].as_u64().unwrap() <= 2);
    }
}
