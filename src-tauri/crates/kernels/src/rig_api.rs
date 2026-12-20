//! The rig family's kernels on bytes and JSON, as the plugin bridge calls them: rigs (prepare, read,
//! assemble, scaffold, weight transfer), weight fixes (save, edit, re-apply, follow), clips (retarget,
//! encode, decode, built-in, embed), parts (detect ... bake) and icons. Every argument is required (the
//! calling plugin owns the defaults); refusals the routes answer with a status come back as
//! `(status, message)` (400, 404, 409, 500). Nothing here reads or writes files.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::anim3d::{self, AnimClip, UnifiedClip};
use crate::outfit_ops;
use crate::parts3d::{self, MeshContext, PartUpdate, PartsDoc};
use crate::propicons;
use crate::rig3d::{self, RigBinding, RigInfo};
pub use crate::rig3d::read_rig_glb as read_binding;
use crate::weight_paint::{self, WeightEditReq, WeightFixes, WeightFixesReport};

pub type Refusal = (u16, String);

fn bad(e: impl Into<String>) -> Refusal {
    (400, e.into())
}

fn ser<T: serde::Serialize>(v: &T) -> Result<Value, String> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------------------------
// Rigs

/// The model with its scene transforms baked and any old skeleton and clips removed.
pub fn prepare(mesh: &[u8]) -> Result<Vec<u8>, String> {
    rig3d::prepare_rig_glb(mesh)
}

/// Digests of the geometry only (positions and triangles in scene order; positions alone): a
/// texture change keeps both, a different primitive layout of the same vertices keeps the second.
pub fn geometry_fingerprint(mesh: &[u8]) -> Result<(String, String), String> {
    let (doc, _, verts, faces, slices) = rig3d::load_glb_for_rig(mesh, "free")?;
    let mut h = Sha256::new();
    for v in &verts {
        for c in v {
            h.update(c.to_le_bytes());
        }
    }
    h.update(format!("{}", verts.len()).as_bytes());
    let positions = format!("{:x}", h.clone().finalize());
    for f in &faces {
        for &i in f {
            h.update((i as u32).to_le_bytes());
        }
    }
    h.update(format!(":{}", faces.len()).as_bytes());
    for ((mesh, primitive), start, end) in slices {
        let mode = doc["meshes"][mesh]["primitives"][primitive]["mode"].as_u64().unwrap_or(4);
        h.update((end - start).to_le_bytes());
        h.update(mode.to_le_bytes());
    }
    Ok((format!("{:x}", h.finalize()), positions))
}

/// Ordered positions can agree even when the worker packed the primitives differently.
pub fn same_positions(a: &[u8], b: &[u8], tolerance: f64) -> Result<bool, String> {
    let (_, _, a, _, _) = rig3d::load_glb_for_rig(a, "free")?;
    let (_, _, b, _, _) = rig3d::load_glb_for_rig(b, "free")?;
    Ok(a.len() == b.len() && a.iter().zip(b).all(|(p, q)| {
        p.iter().zip(q).all(|(x, y)| (f64::from(*x) - f64::from(y)).abs() <= tolerance)
    }))
}

/// The model's vertex count as the rig sees it (scene order, every primitive).
pub fn vertex_count(mesh: &[u8]) -> Result<usize, String> {
    Ok(rig3d::load_glb_for_rig(mesh, "free")?.2.len())
}

/// The skeleton of a rigged model: {bones, parents, joint_positions, vertex_count} and, with
/// `with_weights`, each vertex's {joints, weights}.
pub fn skeleton(rigged: &[u8], with_weights: bool) -> Result<Value, String> {
    let b = rig3d::read_rig_glb(rigged)?;
    let mut out = json!({
        "bones": b.bones, "parents": b.parents, "joint_positions": b.joint_positions,
        "vertex_count": b.joints.len(),
    });
    if with_weights {
        out["joints"] = ser(&b.joints)?;
        out["weights"] = ser(&b.weights)?;
    }
    Ok(out)
}

/// Joint positions with overrides (a list of [x, y, z] per bone or {bone: [x, y, z]}) applied.
pub fn apply_joint_overrides(
    auto: &[[f32; 3]],
    bones: &[String],
    overrides: Option<&Value>,
) -> Result<(Vec<[f32; 3]>, bool), String> {
    rig3d::validate_and_apply_joint_overrides(auto, bones, overrides.filter(|v| !v.is_null()))
}

/// A model bound to `skeleton`'s bones (moved by `overrides`) with placeholder weights: what the
/// rig model predicts new weights for. Returns (model, joint positions used, whether they moved).
pub fn scaffold(
    mesh: &[u8],
    skeleton: &[u8],
    overrides: Option<&Value>,
    preset: &str,
    auto_seed_wiggle: bool,
) -> Result<(Vec<u8>, Vec<[f32; 3]>, bool), String> {
    let b = rig3d::read_rig_glb(skeleton)?;
    let (positions, changed) = apply_joint_overrides(&b.joint_positions, &b.bones, overrides)?;
    let n = vertex_count(mesh)?;
    let binding = RigBinding {
        bones: b.bones,
        parents: b.parents,
        joint_positions: positions.clone(),
        joints: vec![[0, 0, 0, 0]; n],
        weights: vec![[1.0, 0.0, 0.0, 0.0]; n],
    };
    let (out, _) = rig3d::assemble_rig_glb(mesh, &binding, preset, false, None, Some(&[][..]), &[], auto_seed_wiggle)?;
    Ok((out, positions, changed))
}

/// Imported clips as (id, clip file bytes), in file-name order; unreadable ones are left out.
fn custom_clips(files: &[(String, Vec<u8>)]) -> Vec<AnimClip> {
    files.iter().filter_map(|(id, raw)| anim3d::load_custom_clip_npz_bytes(raw, id)).collect()
}

/// Bind `mesh` with the skeleton and weights of `skin` (bone names replaced by `rename` when given),
/// baking the chosen library clips and the imported ones. Returns (model, rig info).
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    mesh: &[u8],
    skin: &[u8],
    rename: Option<&[String]>,
    preset: &str,
    include_test_anims: bool,
    overrides: Option<&Value>,
    selected_clips: Option<&[String]>,
    imported: &[(String, Vec<u8>)],
    auto_seed_wiggle: bool,
) -> Result<(Vec<u8>, Value), String> {
    let mut binding = rig3d::read_rig_glb(skin)?;
    if let Some(names) = rename {
        if names.len() != binding.bones.len() {
            return Err(format!("The rig has {} joints, not {}.", binding.bones.len(), names.len()));
        }
        binding.bones = names.to_vec();
    }
    bind(mesh, &binding, preset, include_test_anims, overrides, selected_clips, imported, auto_seed_wiggle)
}

#[allow(clippy::too_many_arguments)]
pub fn bind(
    mesh: &[u8],
    binding: &RigBinding,
    preset: &str,
    include_test_anims: bool,
    overrides: Option<&Value>,
    selected_clips: Option<&[String]>,
    imported: &[(String, Vec<u8>)],
    auto_seed_wiggle: bool,
) -> Result<(Vec<u8>, Value), String> {
    let custom = custom_clips(imported);
    let (out, info) = rig3d::assemble_rig_glb(
        mesh,
        binding,
        preset,
        include_test_anims,
        overrides.filter(|v| !v.is_null()),
        selected_clips,
        &custom,
        auto_seed_wiggle,
    )?;
    Ok((out, ser(&info)?))
}

/// Skin weights carried from the base rig's model onto `mesh` (nearest surface, loose parts kept
/// rigid), bound into `mesh` without clips.
pub fn transfer(
    mesh: &[u8],
    base: &[u8],
    rigid_loose_parts: bool,
    smooth_iters: usize,
    preset: &str,
    auto_seed_wiggle: bool,
) -> Result<Vec<u8>, String> {
    let binding = outfit_ops::transfer_skin_weights(mesh, base, rigid_loose_parts, smooth_iters)?;
    let (out, _) = rig3d::assemble_rig_glb(mesh, &binding, preset, false, None, Some(&[][..]), &[], auto_seed_wiggle)?;
    Ok(out)
}

/// The saved weight fixes (clip file bytes, or None: no file) re-applied to a freshly rigged model.
pub fn fixes_after_rig(rigged: Vec<u8>, info: Value, fixes: Option<&[u8]>) -> Result<(Vec<u8>, Value), String> {
    let info: RigInfo = serde_json::from_value(info).map_err(|e| format!("rig_info: {e}"))?;
    let loaded = match fixes {
        None => Ok(None),
        Some(raw) => weight_paint::load_fixes_bytes(Some(raw)),
    };
    let (out, info) = weight_paint::weight_fixes_after_rig_bytes(loaded, rigged, info);
    Ok((out, ser(&info)?))
}

/// Loose parts marked with wiggle weights (replacing any).
pub fn wiggle(mesh: &[u8], intensity: f32, overrides: Option<&Value>) -> Result<(Vec<u8>, Value), String> {
    let (out, info) = rig3d::auto_seed_glb_wiggle(mesh, intensity, overrides.filter(|v| !v.is_null()))?;
    Ok((out, ser(&info)?))
}

// ---------------------------------------------------------------------------------------------
// Weight fixes

fn load_fixes(raw: Option<&[u8]>) -> Result<Option<WeightFixes>, String> {
    match raw {
        None => Ok(None),
        Some(b) => weight_paint::load_fixes_bytes(Some(b)),
    }
}

/// The rigged model's bones ({name, label, parent}), vertex count, and the saved fixes: {count,
/// status} (none, ok, stale), or {error} when the file can't be read, or null without a file.
pub fn skin_info(rigged: &[u8], fixes: Option<&[u8]>) -> Result<Value, String> {
    let (skin, saved) = weight_structure(rigged, fixes)?;
    let bones = skin.bones.iter().zip(&skin.parents).map(|(n, p)| {
        json!({"name": n, "label": weight_paint::friendly_bone_name(n), "parent": p})
    }).collect::<Vec<_>>();
    Ok(json!({"bones": bones, "vertex_count": skin.vcount, "fixes": saved}))
}

pub fn weight_structure(rigged: &[u8], fixes: Option<&[u8]>) -> Result<(weight_paint::SkinData, Value), String> {
    let skin = weight_paint::read_skin(rigged)?;
    let saved = match fixes {
        None => Value::Null,
        Some(raw) => match weight_paint::load_fixes_bytes(Some(raw)) {
            Err(e) => json!({"error": e}),
            Ok(fx) => json!({
                "count": fx.as_ref().map_or(0, |f| f.count()),
                "status": weight_paint::status_of(fx.as_ref(), skin.vcount, &skin.bones, Some(&skin.positions)),
            }),
        },
    };
    Ok((skin, saved))
}

/// A changed rigged model: the new model, its report and the fixes file to keep.
pub struct FixesWrite {
    pub mesh: Vec<u8>,
    pub report: WeightFixesReport,
    pub fixes: Vec<u8>,
    pub count: usize,
}

fn write_fixes(rigged: &[u8], fx: &WeightFixes) -> Result<FixesWrite, Refusal> {
    let (mesh, report) = weight_paint::apply_fixes(rigged, Some(fx)).map_err(|e| (500, e))?;
    let fixes = weight_paint::encode_fixes(fx).map_err(|e| (500, e))?;
    Ok(FixesWrite { mesh, report, fixes, count: fx.count() })
}

/// Painted weight rows kept as weight fixes and written into the rigged model. Returns (write,
/// rows carried over from the saved fixes).
pub fn skin_commit(
    rigged: &[u8],
    fixes: Option<&[u8]>,
    vertex_count: usize,
    bones: &[String],
    vidx: &[i32],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
) -> Result<(FixesWrite, usize), Refusal> {
    let (rows, carried) = prepare_weight_rows(rigged, fixes, vertex_count, bones, vidx, joints, weights)?;
    Ok((write_fixes(rigged, &rows)?, carried))
}

pub fn prepare_weight_rows(
    rigged: &[u8],
    fixes: Option<&[u8]>,
    vertex_count: usize,
    bones: &[String],
    vidx: &[i32],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
) -> Result<(WeightFixes, usize), Refusal> {
    let skin = weight_paint::read_skin(rigged).map_err(|e| bad(format!("Invalid weight rows: {e}")))?;
    let ww: Vec<[f64; 4]> = weights.iter().map(|r| r.map(|x| x as f64)).collect();
    let new_fx = weight_paint::validate_save_rows(&skin, vertex_count, bones, vidx, joints, &ww)?;
    weight_paint::merge_saved_fixes(load_fixes(fixes), &skin, &new_fx)
}

/// Smooth or assign weights and keep them as fixes. None when nothing changed; else (write,
/// changed vertices, rows carried over).
pub fn skin_edit(rigged: &[u8], fixes: Option<&[u8]>, req: &WeightEditReq) -> Result<Option<(FixesWrite, usize, usize)>, Refusal> {
    let Some((rows, changed, carried)) = edit_weight_rows(rigged, fixes, req)? else {
        return Ok(None);
    };
    Ok(Some((write_fixes(rigged, &rows)?, changed, carried)))
}

pub fn edit_weight_rows(
    rigged: &[u8], fixes: Option<&[u8]>, req: &WeightEditReq,
) -> Result<Option<(WeightFixes, usize, usize)>, Refusal> {
    let Some((skin, new_fx, changed)) = weight_paint::weight_edit_rows(rigged, req)? else {
        return Ok(None);
    };
    let (merged, carried) = weight_paint::merge_saved_fixes(load_fixes(fixes), &skin, &new_fx)?;
    Ok(Some((merged, changed, carried)))
}

/// The saved fixes moved onto a rebuilt model. Returns (write, the count before).
pub fn skin_reapply(rigged: &[u8], fixes: Option<&[u8]>) -> Result<(FixesWrite, usize), Refusal> {
    let (fx, before) = relocate_weight_rows(rigged, fixes)?;
    Ok((write_fixes(rigged, &fx)?, before))
}

pub fn relocate_weight_rows(rigged: &[u8], fixes: Option<&[u8]>) -> Result<(WeightFixes, usize), Refusal> {
    weight_paint::reapplied_fixes(load_fixes(fixes), rigged)
}

/// Saved fixes moved by a 4x4 transform (rows first); None when there is nothing to move.
pub fn fixes_transform(fixes: &[u8], mat: &[[f64; 4]; 4]) -> Result<Option<Vec<u8>>, String> {
    match weight_paint::load_fixes_bytes(Some(fixes)) {
        Ok(Some(fx)) if fx.count() > 0 => Ok(Some(weight_paint::encode_fixes(&weight_paint::transform_fixes(&fx, mat))?)),
        _ => Ok(None),
    }
}

/// Saved fixes following vertices moved in place; None when they don't apply.
pub fn fixes_follow(fixes: &[u8], positions: &[[f64; 3]]) -> Result<Option<Vec<u8>>, String> {
    match weight_paint::load_fixes_bytes(Some(fixes)) {
        Ok(Some(fx)) => match weight_paint::fixes_follow_positions(&fx, positions) {
            Some(m) => Ok(Some(weight_paint::encode_fixes(&m)?)),
            None => Ok(None),
        },
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------
// Clips

/// An uploaded animation (.bvh, .glb) retargeted onto the humanoid skeleton: [(meta, clip file)].
pub fn retarget(raw: &[u8], filename: &str, hips_y: f32) -> Result<Vec<(Value, Vec<u8>)>, String> {
    anim3d::retarget_animation_file(raw, filename, hips_y)?
        .into_iter()
        .map(|c| {
            let npz = anim3d::encode_custom_clip_npz(&c)?;
            Ok((json!({"id": c.id, "name": c.name, "duration": c.duration, "frames": c.frames}), npz))
        })
        .collect()
}

/// The imported clips' {id, name, duration, frames}; unreadable ones are left out.
pub fn imported_meta(files: &[(String, Vec<u8>)]) -> Value {
    Value::Array(
        custom_clips(files)
            .into_iter()
            .map(|c| json!({"id": c.id, "name": c.name, "duration": c.duration, "frames": c.frames}))
            .collect(),
    )
}

pub fn clip_encode(clip: Value) -> Result<Vec<u8>, String> {
    let c: UnifiedClip = serde_json::from_value(clip).map_err(|e| format!("clip: {e}"))?;
    anim3d::encode_unified_clip_npz(&c)
}

pub fn clip_decode(raw: &[u8], id: &str) -> Result<Value, String> {
    ser(&anim3d::load_unified_clip_npz_bytes(raw, id)?)
}

/// Sample a built-in motion preset in the supplied skeleton's rest space.
pub fn preset_tracks(id: &str, origin: [f32; 3], joints: &[[f32; 3]]) -> Result<Value, String> {
    let clip = anim3d::builtin_mixamo_unified_clip(id, origin, Some(joints), None)
        .ok_or_else(|| format!("Unknown built-in clip '{id}'"))?;
    ser(&clip)
}

/// Unified clips embedded into a rigged or node-hierarchy model. Returns (model, clip names).
pub fn clips_embed(mesh: &[u8], clips: Value, replace: bool) -> Result<(Vec<u8>, Vec<String>), String> {
    let parsed: Vec<UnifiedClip> = serde_json::from_value(clips).map_err(|e| format!("clips: {e}"))?;
    rig3d::embed_unified_clips_in_glb(mesh, &parsed, replace)
}

// ---------------------------------------------------------------------------------------------
// Parts

pub fn parts_mesh(mesh: &[u8], band_frac: f64, tiny_frac: f64) -> Result<MeshContext, String> {
    MeshContext::from_glb_bytes(mesh, band_frac, tiny_frac)
}

pub fn parts_doc(v: Value) -> Result<PartsDoc, String> {
    serde_json::from_value(v).map_err(|e| format!("doc: {e}"))
}

pub fn parts_doc_value(d: &PartsDoc) -> Result<Value, String> {
    ser(d)
}

/// The parts doc in parts.json's bytes, or None when they hold no parts.
pub fn parts_load(raw: &[u8]) -> Option<Value> {
    std::str::from_utf8(raw)
        .ok()
        .and_then(|s| serde_json::from_str::<PartsDoc>(s).ok())
        .filter(|d| !d.parts.is_empty())
        .and_then(|d| ser(&d).ok())
}

/// The bytes parts.json holds (pretty JSON).
pub fn parts_save(doc: Value) -> Result<Vec<u8>, String> {
    let d = parts_doc(doc)?;
    serde_json::to_vec_pretty(&ser(&d)?).map_err(|e| e.to_string())
}

pub fn parts_detect(ctx: &MeshContext, name: &str, prev: Option<Value>, guess_roles: Option<bool>) -> Result<Value, String> {
    let prev = prev.map(parts_doc).transpose()?;
    ser(&parts3d::detect_parts(ctx, name, prev.as_ref(), guess_roles))
}

pub fn parts_reconcile(doc: Value, ctx: &MeshContext, name: &str) -> Result<(Value, bool), String> {
    let (d, changed) = parts3d::reconcile(&parts_doc(doc)?, ctx, name);
    Ok((ser(&d)?, changed))
}

pub fn parts_set_root(doc: Value, pid: &str) -> Result<Value, String> {
    let mut d = parts_doc(doc)?;
    parts3d::set_root(&mut d, pid)?;
    ser(&d)
}

pub fn parts_recompute(doc: Value, ctx: &MeshContext, pid: &str, only_pivot_axis: bool) -> Result<Value, String> {
    let mut d = parts_doc(doc)?;
    parts3d::recompute_part(&mut d, ctx, pid, only_pivot_axis);
    ser(&d)
}

pub fn parts_update(doc: Value, updates: Value) -> Result<(Value, Vec<String>), String> {
    let mut d = parts_doc(doc)?;
    let ups: Vec<PartUpdate> = serde_json::from_value(updates).map_err(|e| format!("updates: {e}"))?;
    let touched = parts3d::apply_updates(&mut d, &ups)?;
    Ok((ser(&d)?, touched))
}

pub fn parts_merge(doc: Value, ctx: &MeshContext, ids: &[String], into: Option<&str>) -> Result<(Value, String), String> {
    let mut d = parts_doc(doc)?;
    let kept = parts3d::merge_parts(&mut d, ctx, ids, into)?;
    Ok((ser(&d)?, kept))
}

pub fn parts_split(doc: Value, ctx: &MeshContext, pid: &str, name: &str) -> Result<(Value, Vec<String>), String> {
    let mut d = parts_doc(doc)?;
    let ids = parts3d::split_part(&mut d, ctx, pid, name)?;
    Ok((ser(&d)?, ids))
}

pub fn parts_vertex_map(doc: Value, ctx: &MeshContext) -> Result<Vec<usize>, String> {
    let d = parts_doc(doc)?;
    let groups = parts3d::part_groups(&d, ctx)?;
    Ok(parts3d::vertex_parts(&d, ctx, &groups))
}

pub fn parts_payload(doc: Value, ctx: &MeshContext) -> Result<Map<String, Value>, String> {
    Ok(parts3d::parts_doc_payload(&parts_doc(doc)?, ctx))
}

pub fn parts_choices() -> Map<String, Value> {
    parts3d::parts_choices()
}

pub fn parts_bake(
    ctx: &MeshContext,
    doc: Value,
    mode: &str,
    clips: Option<&[String]>,
    toon: Option<bool>,
    name: &str,
) -> Result<(Vec<u8>, Value), String> {
    parts3d::bake_prop_glb(ctx, &parts_doc(doc)?, mode, clips, toon, name)
}

pub fn parts_text(doc: Value, ctx: &MeshContext, mode: &str, info: Option<&Value>, name: &str) -> Result<String, String> {
    Ok(parts3d::parts_txt(&parts_doc(doc)?, ctx, mode, info, name))
}

pub fn parts_suggest_names(doc: Value, ctx: &MeshContext) -> Result<Value, String> {
    ser(&parts3d::suggest_part_names(&parts_doc(doc)?, ctx)?)
}

pub fn parts_clip(doc: Value, ctx: &MeshContext, preset: &str) -> Result<Value, String> {
    ser(&parts3d::build_prop_preset_unified_clip(&parts_doc(doc)?, ctx, preset)?)
}

pub fn parts_signature(ctx: &MeshContext) -> Result<Value, String> {
    ser(&ctx.signature())
}

// ---------------------------------------------------------------------------------------------
// Icons

/// Inventory icons of a model: [(size, RGBA image)].
#[allow(clippy::too_many_arguments)]
pub fn icons(
    mesh: &[u8],
    sizes: &[u32],
    yaw: f64,
    pitch: f64,
    shading: &str,
    palette: Option<&[[u8; 3]]>,
    outline: &str,
    outline_color: &str,
    outline_darken: f32,
    outline_hex: &str,
    frame_turn: bool,
) -> Result<Vec<(u32, image::RgbaImage)>, String> {
    propicons::render_icons(mesh, sizes, yaw, pitch, shading, palette, outline, outline_color, outline_darken, outline_hex, frame_turn)
}

/// Icon pixels each part covers as the front-most surface; None when mesh and map don't fit.
pub fn icon_part_pixels(mesh: &[u8], vertex_part: &[usize], n_parts: usize, size: u32, yaw: f64, pitch: f64) -> Option<Vec<f64>> {
    propicons::part_pixels(mesh, vertex_part, n_parts, size, yaw, pitch)
}
