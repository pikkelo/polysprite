//! Blob-aware & `$nd`-aware direct Rust dispatch to `polysprite_kernels` pure operations.
//!
//! Keeps large binary buffers (images, meshes, textures, numpy archives) inside the
//! invocation's `BlobStore` (`{"$blob": id}`) with zero base64 or JS heap copies.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{Cursor, Read, Write};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, GrayImage, ImageDecoder, ImageEncoder, ImageFormat, RgbImage, RgbaImage};
use polysprite_kernels as pk;
use polysprite_plugin_engine::{Buffers, NdBuffer, NdDtype, NdView};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{KernelError, KernelResult};

/// Dispatch a `ctx.kernels.<op>(args)` call directly into pure Rust `polysprite_kernels`.
/// Tensor (`$nd`) arguments are moved out of `buffers` (an argument's buffer is taken once).
pub fn dispatch_kernel(
    op: &str,
    args: &Value,
    buffers: &mut Buffers,
    blobs: &mut BlobStore,
    out_buffers: &mut Buffers,
) -> KernelResult<Value> {
    dispatch_kernel_with_nd(op, args, buffers, blobs, out_buffers, &HashMap::new())
}

pub(super) fn dispatch_kernel_with_nd(
    op: &str,
    args: &Value,
    buffers: &mut Buffers,
    blobs: &mut BlobStore,
    out_buffers: &mut Buffers,
    tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    macro_rules! dispatch {
        ($($name:literal, $arguments:literal, $result:literal => $handler:expr;)*) => {
            match op {
                $($name => $handler,)*
                other => Err(KernelError::not_found(format!("Unknown kernel operation '{other}'."))),
            }
        };
    }
    pk::with_kernel_operations!(dispatch, args, buffers, blobs, out_buffers, tensors)
}

// -------------------------------------------------------------------------------------------------
// Input/Output binary & image helpers

fn read_bytes_value(val: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Vec<u8>> {
    if let Some(handle) = BlobHandle::from_value(val) {
        return Ok(blobs.get_handle(&handle)?.to_vec());
    }
    if let Some(obj) = val.as_object() {
        if let Some(idx) = obj.get("$buf").and_then(|v| v.as_u64()) {
            let raw = buffers
                .get(idx as usize)
                .ok_or_else(|| KernelError::bad_request("Buffer index out of range."))?;
            return Ok(raw.clone());
        }
        if let Some(b64) = obj.get("$b64").and_then(|v| v.as_str()) {
            return B64
                .decode(b64)
                .map_err(|e| KernelError::bad_request(format!("Invalid base64 payload: {e}")));
        }
    }
    if let Some(s) = val.as_str() {
        return B64
            .decode(s)
            .map_err(|e| KernelError::bad_request(format!("Invalid base64 string: {e}")));
    }
    Err(KernelError::bad_request(
        "Expected a binary blob handle, buffer, or base64 string.",
    ))
}

fn op_hash_sha256(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let value = need(args, "data")?;
    let values = value.as_array().map(Vec::as_slice).unwrap_or(std::slice::from_ref(value));
    let mut sha = Sha256::new();
    let mut len = 0;
    for value in values {
        let data = match BlobHandle::from_value(value) {
            Some(handle) => Cow::Borrowed(blobs.get_handle(&handle)?),
            None => Cow::Owned(read_bytes_value(value, buffers, blobs)?),
        };
        len += data.len();
        sha.update(data);
    }
    Ok(json!({ "sha256": format!("{:x}", sha.finalize()), "bytes": len }))
}

fn read_bytes_field(
    args: &Value,
    key: &str,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Vec<u8>> {
    let val = args
        .get(key)
        .ok_or_else(|| KernelError::bad_request(format!("Missing required field '{key}'.")))?;
    read_bytes_value(val, buffers, blobs)
}

// Input caps: plugins pass sizes and archives straight from their callers, so every size that drives
// an allocation is bounded here and refused with a plain error instead of exhausting memory.
const MAX_IMAGE_SIDE: u32 = 16384;
const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;
const MAX_IMAGE_DECODE_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_ARCHIVE_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SHEET_TILES: usize = 256;
const MAX_RENDER_VIEWS: usize = 32;
const MAX_ICON_SIDE: u64 = 1024;
const MAX_ICON_SIZES: usize = 16;
const MAX_PICK_SIDE: u64 = 8192;
const MAX_ATLAS_PX: u64 = 8192;
const MAX_SDF_RES: u64 = 512;

fn decode_image(bytes: &[u8]) -> KernelResult<DynamicImage> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| KernelError::bad_request(format!("Could not decode image: {e}")))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_IMAGE_DECODE_BYTES);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|e| KernelError::bad_request(format!("Could not decode image: {e}")))
}

/// Refuse an output picture bigger than `MAX_IMAGE_SIDE` a side or `MAX_IMAGE_PIXELS` in all.
fn check_output_size(what: &str, w: u64, h: u64) -> KernelResult<()> {
    if w == 0 || h == 0 || w > MAX_IMAGE_SIDE as u64 || h > MAX_IMAGE_SIDE as u64 || w * h > MAX_IMAGE_PIXELS {
        return Err(KernelError::bad_request(format!(
            "{what} must be 1 to {MAX_IMAGE_SIDE} pixels a side and at most {} megapixels; got {w}x{h}.",
            MAX_IMAGE_PIXELS / (1024 * 1024)
        )));
    }
    Ok(())
}

fn encode_png_dynamic(img: &DynamicImage) -> KernelResult<Vec<u8>> {
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, ImageFormat::Png)
        .map_err(|e| KernelError::internal(format!("Failed to encode PNG: {e}")))?;
    Ok(cur.into_inner())
}

fn encode_png_rgb(img: &RgbImage) -> KernelResult<Vec<u8>> {
    encode_png_dynamic(&DynamicImage::ImageRgb8(img.clone()))
}

fn encode_png_rgba(img: &RgbaImage) -> KernelResult<Vec<u8>> {
    encode_png_dynamic(&DynamicImage::ImageRgba8(img.clone()))
}

fn store_blob(blobs: &mut BlobStore, bytes: Vec<u8>) -> KernelResult<Value> {
    Ok(blobs.insert(bytes)?.to_value())
}

fn parse_palette_arg(val: &Value) -> KernelResult<Vec<[u8; 3]>> {
    let arr = val
        .as_array()
        .ok_or_else(|| KernelError::bad_request("Palette must be an array of RGB triples or hex colors."))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(s) = item.as_str() {
            let rgb = pk::palette_tuner::parse_hex_rgb(s)
                .ok_or_else(|| KernelError::bad_request(format!("Invalid hex color '{s}'.")))?;
            out.push(rgb);
        } else if let Some(triple) = item.as_array() {
            if triple.len() < 3 {
                return Err(KernelError::bad_request("RGB color needs 3 numbers."));
            }
            let r = triple[0].as_u64().unwrap_or(0).min(255) as u8;
            let g = triple[1].as_u64().unwrap_or(0).min(255) as u8;
            let b = triple[2].as_u64().unwrap_or(0).min(255) as u8;
            out.push([r, g, b]);
        }
    }
    Ok(out)
}

fn parse_mat16(val: &Value) -> KernelResult<[f64; 16]> {
    let arr = val
        .as_array()
        .ok_or_else(|| KernelError::bad_request("Matrix must be a 16-element array."))?;
    if arr.len() != 16 {
        return Err(KernelError::bad_request("Matrix must have 16 elements."));
    }
    let mut out = [0.0f64; 16];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or_else(|| KernelError::bad_request("Matrix element must be finite."))?;
    }
    Ok(out)
}

// -------------------------------------------------------------------------------------------------
// Argument readers: a required argument that is missing, null or of the wrong type is refused.

fn req_arg<'a>(args: &'a Value, key: &str) -> KernelResult<&'a Value> {
    match args.get(key) {
        Some(v) if !v.is_null() => Ok(v),
        _ => Err(KernelError::bad_request(format!("Missing required field '{key}'."))),
    }
}

fn opt_arg<'a>(args: &'a Value, key: &str) -> Option<&'a Value> {
    args.get(key).filter(|v| !v.is_null())
}

fn req_u64(args: &Value, key: &str) -> KernelResult<u64> {
    req_arg(args, key)?
        .as_u64()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a whole number of 0 or more.")))
}

fn req_f64(args: &Value, key: &str) -> KernelResult<f64> {
    req_arg(args, key)?
        .as_f64()
        .filter(|f| f.is_finite())
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a finite number.")))
}

fn req_bool(args: &Value, key: &str) -> KernelResult<bool> {
    req_arg(args, key)?
        .as_bool()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be true or false.")))
}

fn req_str<'a>(args: &'a Value, key: &str) -> KernelResult<&'a str> {
    req_arg(args, key)?
        .as_str()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a string.")))
}

fn req_array<'a>(args: &'a Value, key: &str) -> KernelResult<&'a Vec<Value>> {
    req_arg(args, key)?
        .as_array()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be an array.")))
}

/// Camera directions as `[elev, azim]` pairs in degrees.
fn parse_cameras(args: &Value, key: &str) -> KernelResult<Vec<(f32, f32)>> {
    let arr = req_array(args, key)?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let pair = c.as_array().filter(|p| p.len() == 2);
        let num = |j: usize| pair.and_then(|p| p[j].as_f64()).filter(|f| f.is_finite());
        match (num(0), num(1)) {
            (Some(e), Some(a)) => out.push((e as f32, a as f32)),
            _ => {
                return Err(KernelError::bad_request(format!(
                    "'{key}[{i}]' must be an [elev, azim] pair of numbers."
                )))
            }
        }
    }
    Ok(out)
}

/// Optional stamps: rows of `[x, y, z, radius, strength, stroke]` (absent or null: none).
fn parse_stamps(args: &Value, key: &str) -> KernelResult<Vec<pk::detail_texel::Stamp>> {
    let Some(val) = opt_arg(args, key) else {
        return Ok(Vec::new());
    };
    let rows = val
        .as_array()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be an array of stamps.")))?;
    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let nums: Option<Vec<f64>> = row
            .as_array()
            .filter(|r| r.len() == 6)
            .and_then(|r| r.iter().map(|x| x.as_f64().filter(|f| f.is_finite())).collect());
        let nums = nums.ok_or_else(|| {
            KernelError::bad_request(format!(
                "'{key}[{i}]' must be [x, y, z, radius, strength, stroke] with finite numbers."
            ))
        })?;
        out.push([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]]);
    }
    Ok(out)
}

/// Optional reserved UV charts: `[{stamps: [[x, y, z, r], ...], axis: [x, y, z], max_angle: degrees}]`.
fn parse_charts(args: &Value, key: &str) -> KernelResult<Vec<pk::uv_unwrap::ReservedChart>> {
    let Some(val) = opt_arg(args, key) else {
        return Ok(Vec::new());
    };
    let items = val.as_array().ok_or_else(|| {
        KernelError::bad_request(format!(
            "'{key}' must be an array of {{stamps: [[x, y, z, r], ...], axis: [x, y, z], max_angle: degrees}}."
        ))
    })?;
    let mut out = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        let what = format!("'{key}[{i}]'");
        let obj = it.as_object().ok_or_else(|| {
            KernelError::bad_request(format!("{what} must be an object with stamps, axis and max_angle."))
        })?;
        if let Some(k) = obj.keys().find(|k| !["stamps", "axis", "max_angle"].contains(&k.as_str())) {
            return Err(KernelError::bad_request(format!(
                "{what} has unknown key '{k}'; known keys: stamps, axis, max_angle."
            )));
        }
        let get = |name: &str| {
            obj.get(name)
                .filter(|v| !v.is_null())
                .ok_or_else(|| KernelError::bad_request(format!("{what} needs '{name}'.")))
        };
        let rows = get("stamps")?
            .as_array()
            .ok_or_else(|| KernelError::bad_request(format!("{what}: stamps must be rows [x, y, z, radius].")))?;
        let mut stamps = Vec::with_capacity(rows.len());
        for r in rows {
            let nums: Option<Vec<f64>> = r
                .as_array()
                .filter(|r| r.len() == 4)
                .and_then(|r| r.iter().map(|x| x.as_f64().filter(|f| f.is_finite())).collect());
            match nums {
                Some(n) if n[3] > 0.0 => stamps.push([n[0] as f32, n[1] as f32, n[2] as f32, n[3] as f32]),
                _ => {
                    return Err(KernelError::bad_request(format!(
                        "{what}: each stamp is [x, y, z, radius] with finite numbers and radius > 0."
                    )))
                }
            }
        }
        let axis: Option<Vec<f64>> = get("axis")?
            .as_array()
            .filter(|a| a.len() == 3)
            .and_then(|a| a.iter().map(|x| x.as_f64().filter(|f| f.is_finite())).collect());
        let axis = axis
            .filter(|a| a.iter().map(|x| x * x).sum::<f64>() >= 1e-12)
            .ok_or_else(|| KernelError::bad_request(format!("{what}: axis must be a non-zero direction [x, y, z].")))?;
        let angle = get("max_angle")?
            .as_f64()
            .filter(|a| a.is_finite() && (0.0..=180.0).contains(a))
            .ok_or_else(|| KernelError::bad_request(format!("{what}: max_angle must be 0 to 180 degrees.")))?;
        out.push(pk::uv_unwrap::ReservedChart {
            stamps,
            axis: [axis[0] as f32, axis[1] as f32, axis[2] as f32],
            max_angle_deg: angle as f32,
        });
    }
    Ok(out)
}

/// Optional per-row numbers: exactly `n` finite numbers (absent or null: none).
fn parse_weights(args: &Value, key: &str, n: usize, per: &str) -> KernelResult<Option<Vec<f32>>> {
    let Some(val) = opt_arg(args, key) else {
        return Ok(None);
    };
    let nums: Option<Vec<f32>> = val
        .as_array()
        .and_then(|a| a.iter().map(|x| x.as_f64().filter(|f| f.is_finite()).map(|f| f as f32)).collect());
    match nums {
        Some(v) if v.len() == n => Ok(Some(v)),
        _ => Err(KernelError::bad_request(format!(
            "'{key}' must be {n} finite numbers, one per {per}."
        ))),
    }
}

/// The UV layout mode: "xatlas", "axis" or "panels".
fn uv_mode_arg<'a>(args: &'a Value, key: &str) -> KernelResult<&'a str> {
    let mode = req_str(args, key)?;
    if !["xatlas", "axis", "panels"].contains(&mode.to_ascii_lowercase().as_str()) {
        return Err(KernelError::bad_request(format!(
            "'{key}' must be \"xatlas\", \"axis\" or \"panels\"; got {mode:?}."
        )));
    }
    Ok(mode)
}

/// The decimation target and options (`retopo::RetopoOptions`), every one required.
fn retopo_args(args: &Value) -> KernelResult<(usize, pk::retopo::RetopoOptions)> {
    let target = req_u64(args, "target_faces")?;
    if target < 4 {
        return Err(KernelError::bad_request(format!("target_faces must be at least 4; got {target}.")));
    }
    let target = usize::try_from(target)
        .map_err(|_| KernelError::bad_request(format!("target_faces is too large; got {target}.")))?;
    let opts = pk::retopo::RetopoOptions {
        planar_weight: req_f64(args, "planar_weight")?,
        rgf_sigma_frac: req_f64(args, "rgf_sigma_frac")? as f32,
        visibility_min_weight: req_f64(args, "visibility_min_weight")? as f32,
        visibility_gamma: req_f64(args, "visibility_gamma")? as f32,
        auto_symmetry: req_bool(args, "auto_symmetry")?,
        flip_slivers: req_bool(args, "flip_slivers")?,
    };
    Ok((target, opts))
}

/// A required array of image blobs, decoded.
fn read_image_list(
    args: &Value,
    key: &str,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Vec<DynamicImage>> {
    let arr = req_array(args, key)?;
    if arr.len() > MAX_RENDER_VIEWS {
        return Err(KernelError::bad_request(format!(
            "'{key}' holds at most {MAX_RENDER_VIEWS} pictures; got {}.",
            arr.len()
        )));
    }
    arr.iter().map(|v| decode_image(&read_bytes_value(v, buffers, blobs)?)).collect()
}

/// A grey picture (depth maps are saved grey; a colour one is reduced to its luma).
fn to_grey(img: &DynamicImage) -> GrayImage {
    img.to_luma8()
}

fn encode_png_grey(img: &GrayImage) -> KernelResult<Vec<u8>> {
    encode_png_dynamic(&DynamicImage::ImageLuma8(img.clone()))
}

fn faces_of(indices: &[u32]) -> Vec<[usize; 3]> {
    indices
        .chunks_exact(3)
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect()
}

// -------------------------------------------------------------------------------------------------
// Archive & NPZ operations

fn op_zip_create(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let entries = args
        .get("entries")
        .and_then(|v| v.as_object())
        .ok_or_else(|| KernelError::bad_request("zip_create requires an 'entries' object."))?;
    let mut buf = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut buf);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, val) in entries {
            let data = if let Some(text) = val.as_str() {
                text.as_bytes().to_vec()
            } else {
                read_bytes_value(val, buffers, blobs)?
            };
            writer
                .start_file(name, opts)
                .map_err(|e| KernelError::internal(format!("zip write failed: {e}")))?;
            writer
                .write_all(&data)
                .map_err(|e| KernelError::internal(format!("zip write failed: {e}")))?;
        }
        writer
            .finish()
            .map_err(|e| KernelError::internal(format!("zip finish failed: {e}")))?;
    }
    let zip_bytes = buf.into_inner();
    let size = zip_bytes.len();
    let blob = store_blob(blobs, zip_bytes)?;
    Ok(json!({ "blob": blob, "bytes": size }))
}

fn op_zip_list(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "data", buffers, blobs)?;
    let mut archive = ZipArchive::new(Cursor::new(raw))
        .map_err(|e| KernelError::bad_request(format!("Invalid zip archive: {e}")))?;
    let mut names = Vec::with_capacity(archive.len());
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            names.push(json!({ "name": f.name(), "size": f.size() }));
        }
    }
    Ok(json!({ "entries": names }))
}

fn op_zip_read(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "data", buffers, blobs)?;
    let name = args
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| KernelError::bad_request("zip_read requires 'name'."))?;
    let mut archive = ZipArchive::new(Cursor::new(raw))
        .map_err(|e| KernelError::bad_request(format!("Invalid zip archive: {e}")))?;
    let mut entry = archive
        .by_name(name)
        .map_err(|_| KernelError::not_found(format!("Zip entry '{name}' not found.")))?;
    let out = read_capped(&mut entry, MAX_ARCHIVE_ENTRY_BYTES, name)?;
    let len = out.len();
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "bytes": len }))
}

/// Read at most `cap` bytes; more is refused instead of read (a zip bomb stops at the cap).
fn read_capped(src: impl Read, cap: u64, name: &str) -> KernelResult<Vec<u8>> {
    let mut out = Vec::new();
    src.take(cap + 1)
        .read_to_end(&mut out)
        .map_err(|e| KernelError::bad_request(format!("Couldn't read '{name}' from the zip ({e}).")))?;
    if out.len() as u64 > cap {
        return Err(KernelError::bad_request(format!(
            "'{name}' in the zip unpacks to more than {} MB.",
            (cap / (1024 * 1024)).max(1)
        )));
    }
    Ok(out)
}

fn op_npz_read(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
    out_buffers: &mut Buffers,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "data", buffers, blobs)?;
    // The kernel reads at most `MAX_NPZ_UNPACKED_BYTES`, whatever sizes the zip declares.
    let members: Option<Vec<String>> = args.get("json").map(|v| {
        serde_json::from_value(v.clone()).map_err(|_| KernelError::bad_request("'json' must list archive member names."))
    }).transpose()?;
    let (arrays, extra) = if let Some(ref members) = members {
        pk::npz_io::read_npz_with_members(&raw, members).map_err(KernelError::bad_request)?
    } else {
        (pk::npz_io::read_npz_bytes(&raw).map_err(KernelError::bad_request)?, HashMap::new())
    };
    let mut out = Map::new();
    for (name, bytes) in extra {
        let value = serde_json::from_slice(&bytes).map_err(|e| KernelError::bad_request(format!("parse {name}: {e}")))?;
        out.insert(name, value);
    }
    for (k, arr) in arrays {
        if args["only"].as_array().is_some_and(|names| !names.iter().any(|v| v.as_str() == Some(&k))) {
            continue;
        }
        if let Some(kind) = args["convert"][&k].as_str() {
            let bad = |message: String| KernelError::bad_request(format!("NPZ member '{k}': {message}"));
            let value = match kind {
                "string" => json!(arr.as_string().map_err(bad)?),
                "int32-scalar" => json!(arr.as_i32_scalar().map_err(bad)?),
                "indices" => json!(arr.as_indices().map_err(bad)?),
                "index32" => {
                    let values = arr.as_indices().map_err(bad)?;
                    let data = values.iter().flat_map(|&v| (v.clamp(0, i32::MAX as i64) as i32).to_le_bytes()).collect();
                    NdBuffer::new(NdDtype::Int32, vec![values.len()], data).map_err(KernelError::bad_request)?.into_wire_json(out_buffers)
                }
                "float32" => {
                    let data = arr.as_f32_vec().map_err(bad)?.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                    let shape = if args["flatten"][&k].as_bool() == Some(true) { vec![data.len() / 4] } else { arr.shape };
                    NdBuffer::new(NdDtype::Float32, shape, data).map_err(KernelError::bad_request)?.into_wire_json(out_buffers)
                }
                "float64" => {
                    let data = arr.as_f64_vec().map_err(bad)?.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                    let shape = if args["flatten"][&k].as_bool() == Some(true) { vec![data.len() / 8] } else { arr.shape };
                    NdBuffer::new(NdDtype::Float64, shape, data).map_err(KernelError::bad_request)?.into_wire_json(out_buffers)
                }
                other => return Err(bad(format!("Unsupported conversion '{other}'."))),
            };
            out.insert(k, value);
            continue;
        }
        if let Some(dtype) = npy_descr_to_nd_dtype(&arr.descr) {
            let bytes = arr.data.len();
            match NdBuffer::new(dtype, arr.shape.clone(), arr.data) {
                Ok(nd) => {
                    out.insert(k, nd.into_wire_json(out_buffers));
                }
                Err(_) => {
                    out.insert(k, json!({ "descr": arr.descr, "shape": arr.shape, "bytes": bytes }));
                }
            }
            continue;
        }
        out.insert(
            k,
            json!({
                "descr": arr.descr,
                "shape": arr.shape,
                "bytes": arr.data.len(),
            }),
        );
    }
    Ok(Value::Object(out))
}

struct Tensor<'a> {
    dtype: NdDtype,
    shape: Vec<usize>,
    data: Cow<'a, [u8]>,
}

fn tensor<'a>(value: &Value, buffers: &mut Buffers, tensors: &HashMap<u64, NdView<'a>>) -> KernelResult<Tensor<'a>> {
    if let Some(id) = value.get("$ndHandle").and_then(Value::as_u64) {
        let view = tensors.get(&id).ok_or_else(|| KernelError::bad_request("Unknown ctx.nd array."))?;
        return Ok(Tensor { dtype: view.dtype, shape: view.shape.to_vec(), data: Cow::Borrowed(view.data) });
    }
    let nd = NdBuffer::take_from_wire_json(value, buffers).map_err(KernelError::bad_request)?;
    Ok(Tensor { dtype: nd.dtype, shape: nd.shape, data: Cow::Owned(nd.data) })
}

fn op_npz_write(args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore, tensors: &HashMap<u64, NdView<'_>>) -> KernelResult<Value> {
    let arrays = args
        .get("arrays")
        .and_then(|v| v.as_object())
        .ok_or_else(|| KernelError::bad_request("npz_write requires an 'arrays' object."))?;
    let compressed = args
        .get("compressed")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let mut entries = Vec::with_capacity(arrays.len());
    if let Some(files) = args["json"].as_object() {
        for (name, value) in files {
            let mut value = value.clone();
            if let Some(fields) = args["json_floats"][name].as_array() {
                for field in fields {
                    let field = field.as_str().ok_or_else(|| KernelError::bad_request("Expected a JSON field name."))?;
                    let number = req_f64(&value, field)?;
                    value[field] = json!(number);
                }
            }
            entries.push((name.clone(), serde_json::to_vec(&value).map_err(|e| KernelError::bad_request(e.to_string()))?));
        }
    }
    for (k, val) in arrays {
        let npy = if let Some(text) = val.as_str() {
            pk::npz_io::npy_from_string(text)
        } else {
            let nd = tensor(val, buffers, tensors)?;
            if args["float16"][k].as_bool() == Some(true) {
                if nd.dtype != NdDtype::Float32 {
                    return Err(KernelError::bad_request("Only float32 arrays may be stored as float16."));
                }
                let values = nd.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
                pk::npz_io::npy_from_f16_from_f32(&values, &nd.shape)
            } else {
                pk::npz_io::encode_npy(nd_dtype_to_npy_descr(nd.dtype), &nd.shape, &nd.data)
            }
        };
        let name = if k.ends_with(".npy") { k.clone() } else { format!("{k}.npy") };
        entries.push((name, npy));
    }
    let bytes = pk::npz_io::write_zip_members(
        entries.iter().map(|(name, data)| (name.as_str(), data.as_slice())), compressed,
    ).map_err(KernelError::internal)?;
    let len = bytes.len();
    let blob = store_blob(blobs, bytes)?;
    Ok(json!({ "blob": blob, "bytes": len }))
}

fn npy_descr_to_nd_dtype(descr: &str) -> Option<NdDtype> {
    match descr {
        "|u1" | "<u1" => Some(NdDtype::Uint8),
        "|i1" | "<i1" => Some(NdDtype::Int8),
        "<u2" => Some(NdDtype::Uint16),
        "<i2" => Some(NdDtype::Int16),
        "<u4" => Some(NdDtype::Uint32),
        "<i4" => Some(NdDtype::Int32),
        "<i8" => Some(NdDtype::Int64),
        "<f2" => Some(NdDtype::Float16),
        "<f4" => Some(NdDtype::Float32),
        "<f8" => Some(NdDtype::Float64),
        "|b1" => Some(NdDtype::Bool),
        _ => None,
    }
}

fn nd_dtype_to_npy_descr(dt: NdDtype) -> &'static str {
    match dt {
        NdDtype::Uint8 => "|u1",
        NdDtype::Int8 => "|i1",
        NdDtype::Uint16 => "<u2",
        NdDtype::Int16 => "<i2",
        NdDtype::Uint32 => "<u4",
        NdDtype::Int32 => "<i4",
        NdDtype::Int64 => "<i8",
        NdDtype::Float16 => "<f2",
        NdDtype::Float32 => "<f4",
        NdDtype::Float64 => "<f8",
        NdDtype::Bool => "|b1",
    }
}

// -------------------------------------------------------------------------------------------------
// Image & pixel operations

fn op_image_probe(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let header = image::ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)
        .and_then(image::ImageReader::into_decoder)
        .map_err(|error| KernelError::bad_request(format!("Could not read image header: {error}")))?;
    let (width, height) = header.dimensions();
    Ok(json!({ "width": width, "height": height, "has_alpha": header.color_type().has_alpha() }))
}

fn op_image_info(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let img = decode_image(&raw)?;
    let (w, h) = img.dimensions();
    let has_alpha = pk::pixel_post::has_transparency(&img);
    let scale = if args["white_scale"].as_bool() == Some(true) {
        pk::guided_div4::detect_pixel_scale(&DynamicImage::ImageRgb8(pk::pixel_post::to_white_rgb(&img)))
    } else {
        pk::guided_div4::detect_pixel_scale(&img)
    };
    Ok(json!({
        "width": w,
        "height": h,
        "has_alpha": has_alpha,
        "pixel_scale": scale,
    }))
}

fn op_image_resize(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    if let Some(field) = args.as_object().and_then(|obj| obj.keys().find(|key| {
        !matches!(key.as_str(), "image" | "width" | "height" | "filter")
    })) {
        return Err(KernelError::bad_request(format!(
            "image.resize has no option '{field}' (it takes filter)."
        )).with_field(field));
    }
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let img = decode_image(&raw)?;
    let w = req_u64(args, "width")?;
    let h = req_u64(args, "height")?;
    check_output_size("The new size", w, h)?;
    let (w, h) = (w as u32, h as u32);
    let filter = args.get("filter").filter(|value| !value.is_null());
    if filter.is_some_and(|value| !value.is_string()) {
        return Err(KernelError::bad_request("The resize filter must be a string.").with_field("filter"));
    }
    let out = match filter.and_then(Value::as_str) {
        Some("box" | "nearest") if img.dimensions() == (w, h) => img,
        Some("box") => resize_box(img, w, h)?,
        Some("nearest") => resize_nearest(img, w, h)?,
        Some("bilinear" | "triangle") => img.resize_exact(w, h, FilterType::Triangle),
        Some("catmull") => img.resize_exact(w, h, FilterType::CatmullRom),
        None | Some("lanczos") => {
            let (src_w, src_h) = (img.width() as usize, img.height() as usize);
            let resize = |bytes: &[u8], channels| pk::mvpaint::pil_resize(
                bytes, src_w, src_h, channels, w as usize, h as usize, pk::mvpaint::PilFilter::Lanczos,
            );
            if img.color().has_alpha() {
                DynamicImage::ImageRgba8(RgbaImage::from_raw(w, h, resize(img.to_rgba8().as_raw(), 4))
                    .ok_or_else(|| KernelError::internal("Invalid resized RGBA image."))?)
            } else {
                DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, resize(img.to_rgb8().as_raw(), 3))
                    .ok_or_else(|| KernelError::internal("Invalid resized RGB image."))?)
            }
        }
        Some(filter) => return Err(KernelError::bad_request(format!(
            "Unknown resize filter '{filter}'. Choose box, nearest, bilinear, triangle, catmull or lanczos."
        )).with_field("filter")),
    };
    let png = encode_png_dynamic(&out)?;
    let blob = store_blob(blobs, png)?;
    Ok(json!({ "blob": blob, "width": w, "height": h }))
}

fn resize_nearest(img: DynamicImage, w: u32, h: u32) -> KernelResult<DynamicImage> {
    let (src_w, src_h) = (img.width() as usize, img.height() as usize);
    let resize = |pixels: &[u8], channels| {
        pk::mvpaint::pil_nearest(pixels, src_w, src_h, channels, w as usize, h as usize)
    };
    let out = match img {
        DynamicImage::ImageLuma8(src) => GrayImage::from_raw(w, h, resize(src.as_raw(), 1))
            .map(DynamicImage::ImageLuma8),
        DynamicImage::ImageRgb8(src) => RgbImage::from_raw(w, h, resize(src.as_raw(), 3))
            .map(DynamicImage::ImageRgb8),
        DynamicImage::ImageRgba8(src) => RgbaImage::from_raw(w, h, resize(src.as_raw(), 4))
            .map(DynamicImage::ImageRgba8),
        other => return Ok(other.resize_exact(w, h, FilterType::Nearest)),
    };
    out.ok_or_else(|| KernelError::internal("Resized picture dimensions do not match."))
}

fn resize_box(img: DynamicImage, w: u32, h: u32) -> KernelResult<DynamicImage> {
    let (src_w, src_h) = (img.width() as usize, img.height() as usize);
    let resize = |bytes: &[u8], channels| {
        pk::mvpaint::pil_box_resize(bytes, src_w, src_h, channels, w as usize, h as usize)
    };
    if img.color().has_alpha() {
        let mut rgba = img.to_rgba8().into_raw();
        for p in rgba.chunks_exact_mut(4) {
            let alpha = u16::from(p[3]);
            for c in &mut p[..3] { *c = ((u16::from(*c) * alpha + 127) / 255) as u8; }
        }
        let mut rgba = resize(&rgba, 4);
        for p in rgba.chunks_exact_mut(4) {
            let alpha = u16::from(p[3]);
            if alpha > 0 {
                for c in &mut p[..3] { *c = (u16::from(*c) * 255 / alpha).min(255) as u8; }
            }
        }
        let out = RgbaImage::from_raw(w, h, rgba)
            .ok_or_else(|| KernelError::internal("Resized picture dimensions do not match."))?;
        return Ok(DynamicImage::ImageRgba8(out));
    }
    if matches!(img.color(), image::ColorType::L8 | image::ColorType::L16) {
        let grey = resize(img.to_luma8().as_raw(), 1);
        let out = GrayImage::from_raw(w, h, grey)
            .ok_or_else(|| KernelError::internal("Resized picture dimensions do not match."))?;
        return Ok(DynamicImage::ImageLuma8(out));
    }
    let rgb = resize(img.to_rgb8().as_raw(), 3);
    let out = RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| KernelError::internal("Resized picture dimensions do not match."))?;
    Ok(DynamicImage::ImageRgb8(out))
}

fn op_image_crop(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let img = decode_image(&raw)?;
    let x = args.get("x").map_or(Ok(0), |_| req_u64(args, "x"))?;
    let y = args.get("y").map_or(Ok(0), |_| req_u64(args, "y"))?;
    let w = req_u64(args, "width")?;
    let h = req_u64(args, "height")?;
    check_output_size("Crop size", w, h)?;
    let image_width = u64::from(img.width());
    let image_height = u64::from(img.height());
    for (name, start, length, full) in [("width", x, w, image_width), ("height", y, h, image_height)] {
        if start >= full {
            return Err(KernelError::bad_request("Crop origin must be inside the image."));
        }
        if length > full - start {
            return Err(KernelError::bad_request(format!("Crop {name} must be a whole number from 1 to {}.", full - start))
                .with_field(name));
        }
    }
    let cropped = img.crop_imm(x as u32, y as u32, w as u32, h as u32);
    let png = encode_png_dynamic(&cropped)?;
    let blob = store_blob(blobs, png)?;
    Ok(json!({ "blob": blob, "width": cropped.width(), "height": cropped.height() }))
}

fn op_image_to_white_rgb(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let img = decode_image(&raw)?;
    let rgb = pk::pixel_post::to_white_rgb(&img);
    let png = encode_png_rgb(&rgb)?;
    let blob = store_blob(blobs, png)?;
    Ok(json!({ "blob": blob, "width": rgb.width(), "height": rgb.height() }))
}

fn op_image_composite(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let bg = decode_image(&read_bytes_field(args, "bg", buffers, blobs)?)?.to_rgba8();
    let fg = decode_image(&read_bytes_field(args, "fg", buffers, blobs)?)?.to_rgba8();
    let dx = args.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as isize;
    let dy = args.get("y").and_then(|v| v.as_i64()).unwrap_or(0) as isize;
    let out_raw = pk::pixel::composite_rgba_at(
        bg.width() as usize,
        bg.height() as usize,
        bg.as_raw(),
        fg.width() as usize,
        fg.height() as usize,
        fg.as_raw(),
        dx,
        dy,
    )
    .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let out_img = RgbaImage::from_raw(bg.width(), bg.height(), out_raw)
        .ok_or_else(|| KernelError::internal("Composite image dimension mismatch."))?;
    let blob = store_blob(blobs, encode_png_rgba(&out_img)?)?;
    Ok(json!({ "blob": blob, "width": bg.width(), "height": bg.height() }))
}

fn op_image_contact_sheet(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let arr = args
        .get("tiles")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("image_contact_sheet requires 'tiles'."))?;
    let title = args.get("title").and_then(|v| v.as_str()).unwrap_or("");
    let cols = args.get("cols").and_then(|v| v.as_u64()).unwrap_or(4).clamp(1, MAX_SHEET_TILES as u64) as usize;
    if arr.len() > MAX_SHEET_TILES {
        return Err(KernelError::bad_request(format!(
            "A contact sheet takes at most {MAX_SHEET_TILES} tiles; got {}.",
            arr.len()
        )));
    }
    let mut decoded: Vec<(String, RgbaImage)> = Vec::with_capacity(arr.len());
    for item in arr {
        let label = item
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let img_v = item
            .get("image")
            .ok_or_else(|| KernelError::bad_request("Contact sheet tile missing 'image'."))?;
        let rgba = decode_image(&read_bytes_value(img_v, buffers, blobs)?)?.to_rgba8();
        decoded.push((label, rgba));
    }
    let tiles: Vec<pk::pixel::RgbaTile<'_>> = decoded
        .iter()
        .map(|(label, img)| pk::pixel::RgbaTile {
            label: label.as_str(),
            width: img.width(),
            height: img.height(),
            rgba: img.as_raw(),
        })
        .collect();
    let cell_w = tiles.iter().map(|t| t.width as u64).max().unwrap_or_default();
    let cell_h = tiles.iter().map(|t| t.height as u64).max().unwrap_or_default();
    let used_cols = cols.min(tiles.len()).max(1) as u64;
    let rows = (tiles.len() as u64).div_ceil(used_cols);
    check_output_size("The contact sheet", cell_w * used_cols, cell_h * rows)?;
    let sheet = pk::pixel::contact_sheet(&tiles, title, cols)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let out_img = RgbaImage::from_raw(sheet.width, sheet.height, sheet.data)
        .ok_or_else(|| KernelError::internal("Contact sheet buffer mismatch."))?;
    let blob = store_blob(blobs, encode_png_rgba(&out_img)?)?;
    Ok(json!({ "blob": blob, "width": out_img.width(), "height": out_img.height() }))
}

fn op_image_remove_bg(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let img = decode_image(&raw)?;
    let punch_pockets = args
        .get("punch_pockets")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let decontaminate = args
        .get("decontaminate_edges")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let (rgba, stats) = pk::bg_remover::floodfill_remove_bg(&img, punch_pockets, decontaminate);
    let blob = store_blob(blobs, encode_png_rgba(&rgba)?)?;
    Ok(json!({ "blob": blob, "width": rgba.width(), "height": rgba.height(), "stats": stats }))
}

fn op_image_decontaminate(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let cutoff = args.get("alpha_cutoff").and_then(|v| v.as_u64()).unwrap_or(128).min(255) as u8;
    let strip_shadows = args
        .get("strip_cast_shadows")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rgba = pk::pixel_post::decontaminate_rgba_ext(&img, cutoff, strip_shadows);
    let blob = store_blob(blobs, encode_png_rgba(&rgba)?)?;
    Ok(json!({ "blob": blob, "width": rgba.width(), "height": rgba.height() }))
}

fn op_image_rgba_pixels(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let transparent = pk::pixel_post::has_transparency(&img);
    let threshold = |key: &str| -> KernelResult<Option<u8>> {
        if args.get(key).is_none_or(Value::is_null) {
            return Ok(None);
        }
        u8::try_from(req_u64(args, key)?).map(Some)
            .map_err(|_| KernelError::bad_request(format!("'{key}' must be at most 255.")))
    };
    let rgba = match threshold("decontaminate_alpha")? {
        Some(cutoff) if transparent => pk::pixel_post::decontaminate_rgba(&img, cutoff),
        _ => img.into_rgba8(),
    };
    let bounds = threshold("bounds_alpha")?.and_then(|cutoff| pk::pixel_post::alpha_bounds(&rgba, cutoff));
    let (width, height) = rgba.dimensions();
    let blob = store_blob(blobs, rgba.into_raw())?;
    Ok(json!({ "blob": blob, "width": width, "height": height, "transparent": transparent, "bounds": bounds }))
}

fn op_image_render_white_rgb(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let source_w = req_u64(args, "source_width")?;
    let source_h = req_u64(args, "source_height")?;
    if !(1..=MAX_IMAGE_SIDE as u64).contains(&source_w) || !(1..=MAX_IMAGE_SIDE as u64).contains(&source_h) {
        return Err(KernelError::bad_request("Invalid RGBA source dimensions."));
    }
    let data = need(args, "rgba")?;
    let raw = match BlobHandle::from_value(data) {
        Some(handle) => Cow::Borrowed(blobs.get_handle(&handle)?),
        None => Cow::Owned(read_bytes_value(data, buffers, blobs)?),
    };
    if raw.len() as u64 != source_w * source_h * 4 {
        return Err(KernelError::bad_request("Invalid RGBA source byte count."));
    }
    let width = req_u64(args, "width")?;
    let height = req_u64(args, "height")?;
    let scale = req_u64(args, "scale")?;
    let x = req_u64(args, "x")?;
    let y = req_u64(args, "y")?;
    let crop: [u32; 4] = serde_json::from_value(need(args, "crop")?.clone())
        .map_err(|_| KernelError::bad_request("'crop' must be [x, y, width, height] with nonnegative integers."))?;
    let [sx, sy, sw, sh] = crop.map(u64::from);
    if sx + sw > source_w || sy + sh > source_h || x > width || y > height {
        return Err(KernelError::bad_request("Crop or placement is outside its image."));
    }
    if (width, height, x, y, scale, sx, sy, sw, sh) !=
        (source_w, source_h, 0, 0, 1, 0, 0, source_w, source_h)
    {
        check_output_size("Canvas size", width.saturating_mul(scale), height.saturating_mul(scale))?;
    }
    let img = image::ImageBuffer::from_raw(source_w as u32, source_h as u32, raw.as_ref())
        .ok_or_else(|| KernelError::bad_request("Invalid RGBA source."))?;
    let out = pk::pixel_post::render_white_rgb(
        &img, crop, [x as u32, y as u32], [width as u32, height as u32], scale as u32,
    );
    let (width, height) = out.dimensions();
    let blob = store_blob(blobs, encode_png_dynamic(&DynamicImage::ImageRgb8(out))?)?;
    Ok(json!({ "blob": blob, "width": width, "height": height }))
}

fn op_image_mode_downscale(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let rgb = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8();
    let out_size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(64).max(1);
    if out_size > rgb.width() as u64 {
        return Err(KernelError::bad_request(format!(
            "size {out_size} is bigger than the picture ({} pixels wide).",
            rgb.width()
        )));
    }
    let out_size = out_size as usize;
    let raw = pk::pixel::mode_downscale(
        rgb.height() as usize,
        rgb.width() as usize,
        out_size,
        rgb.as_raw(),
    )
    .map_err(KernelError::bad_request)?;
    let out = RgbImage::from_raw(out_size as u32, out_size as u32, raw)
        .ok_or_else(|| KernelError::internal("mode_downscale dimension mismatch."))?;
    let blob = store_blob(blobs, encode_png_rgb(&out)?)?;
    Ok(json!({ "blob": blob, "width": out.width(), "height": out.height() }))
}

fn op_image_apply_outline(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let mut rgba = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgba8();
    let outline = req_str(args, "outline")?;
    if !matches!(outline, "inner" | "outer" | "none") {
        return Err(KernelError::bad_request(
            "outline must be 'inner', 'outer', or 'none'.",
        ));
    }
    let line_color = args.get("line_color").and_then(|v| v.as_str()).unwrap_or("darker");
    let darken = args.get("darken").and_then(|v| v.as_f64()).unwrap_or(0.55) as f32;
    let solid_hex = args.get("solid_hex").and_then(|v| v.as_str()).unwrap_or("#141013");
    pk::pixel_post::apply_outline(&mut rgba, outline, line_color, darken, solid_hex);
    let blob = store_blob(blobs, encode_png_rgba(&rgba)?)?;
    Ok(json!({ "blob": blob, "width": rgba.width(), "height": rgba.height() }))
}

fn op_image_pixel_grid(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let cutout = match args.get("cutout") {
        Some(v) if !v.is_null() && !v.is_boolean() => {
            Some(decode_image(&read_bytes_value(v, buffers, blobs)?)?.to_rgba8())
        }
        _ => None,
    };
    let cfg = req_arg(args, "settings")?;
    let manual_cutout = req_bool(args, "manual_cutout")?;
    let strip_cast_shadows = req_bool(args, "strip_cast_shadows")?;
    let palette = match args.get("palette") {
        Some(v) if !v.is_null() => Some(parse_palette_arg(v)?),
        _ => None,
    };
    let anchors = opt_arg(args, "anchors").map(parse_palette_arg).transpose()?;
    let grid = opt_arg(args, "grid").map(|value| {
        let width = req_u64(value, "width")?;
        let height = req_u64(value, "height")?;
        if !(1..=MAX_IMAGE_SIDE as u64).contains(&width) || !(1..=MAX_IMAGE_SIDE as u64).contains(&height) {
            return Err(KernelError::bad_request("Grid dimensions are out of range."));
        }
        Ok(pk::pixel_post::PixelGridTarget {
            width: width as u32, height: height as u32,
            divide_by_four: req_bool(value, "divide_by_four")?,
        })
    }).transpose()?;
    let out = pk::pixel_post::process_concept_with_grid(
        &raw,
        cutout.as_ref(),
        cfg,
        manual_cutout,
        false,
        palette.as_deref(),
        anchors.as_deref(),
        strip_cast_shadows,
        grid,
    );
    let blob = store_blob(blobs, encode_png_dynamic(&out)?)?;
    Ok(json!({ "blob": blob, "width": out.width(), "height": out.height() }))
}

fn op_image_count_figures(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    Ok(pk::tpose_utils::count_figures(&img))
}

fn op_image_tone_match(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let views_arr = args
        .get("views")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("image_tone_match requires 'views'."))?;
    let ref_img = decode_image(&read_bytes_field(args, "reference", buffers, blobs)?)?.to_rgba8();
    let strength = req_f64(args, "strength")?;
    if !(0.0..=1.0).contains(&strength) {
        return Err(KernelError::bad_request(format!("strength must be 0 to 1; got {strength}.")));
    }
    let strength = strength as f32;
    let mut decoded_views = Vec::with_capacity(views_arr.len());
    for v in views_arr {
        decoded_views.push(decode_image(&read_bytes_value(v, buffers, blobs)?)?.to_rgba8());
    }
    let depths: Option<Vec<GrayImage>> = match opt_arg(args, "depths") {
        Some(_) => {
            let imgs = read_image_list(args, "depths", buffers, blobs)?;
            if imgs.len() != decoded_views.len() {
                return Err(KernelError::bad_request(format!(
                    "depths needs one picture per view: {} views, {} depths.",
                    decoded_views.len(),
                    imgs.len()
                )));
            }
            Some(imgs.iter().map(to_grey).collect())
        }
        None => None,
    };
    let slices: Vec<(&[u8], u32, u32)> = decoded_views
        .iter()
        .map(|im| (im.as_raw().as_slice(), im.width(), im.height()))
        .collect();
    let depth_slices: Option<Vec<(&[u8], u32, u32)>> = depths.as_ref().map(|ds| {
        ds.iter()
            .map(|d| (d.as_raw().as_slice(), d.width(), d.height()))
            .collect()
    });
    let matched = pk::tone_match::match_views_to_ref_rgba(
        &slices,
        depth_slices.as_deref(),
        ref_img.as_raw(),
        ref_img.width(),
        ref_img.height(),
        strength,
    )
    .map_err(|e| KernelError::bad_request(e.to_string()))?;

    let mut out_blobs = Vec::with_capacity(matched.len());
    for (i, raw) in matched.into_iter().enumerate() {
        let (w, h) = (decoded_views[i].width(), decoded_views[i].height());
        let im = RgbaImage::from_raw(w, h, raw)
            .ok_or_else(|| KernelError::internal("Tone-matched view buffer mismatch."))?;
        out_blobs.push(store_blob(blobs, encode_png_rgba(&im)?)?);
    }
    Ok(json!({ "blobs": out_blobs }))
}

fn op_image_decode_rgba_nd(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
    out_buffers: &mut Buffers,
) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let nd = NdBuffer::new(NdDtype::Uint8, vec![h, w, 4], img.into_raw())
        .map_err(KernelError::internal)?;
    Ok(nd.into_wire_json(out_buffers))
}

fn op_image_encode_rgba_nd(
    args: &Value,
    buffers: &mut Buffers,
    blobs: &mut BlobStore,
    tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let value = args
        .get("tensor")
        .ok_or_else(|| KernelError::bad_request("image_encode_rgba_nd requires 'tensor'."))?;
    let nd = tensor(value, buffers, tensors)?;
    if nd.dtype != NdDtype::Uint8 || nd.shape.len() != 3 || nd.shape[2] != 4 {
        return Err(KernelError::bad_request(
            "Expected uint8 [H, W, 4] RGBA tensor.",
        ));
    }
    let [h,w,_] = nd.shape[..] else { unreachable!() };
    let blob = store_blob(blobs, encode_nd_pixels(nd.dtype, &nd.shape, &nd.data, "png", 90)?)?;
    Ok(json!({ "blob": blob, "width": w, "height": h }))
}

pub(super) fn nd_decode_image(bytes: &[u8], max_bytes: u64, out: &mut Buffers) -> KernelResult<Value> {
    let (w,h) = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()
        .and_then(|reader| reader.into_dimensions().map_err(std::io::Error::other))
        .map_err(|e| KernelError::bad_request(format!("Could not read image size: {e}")))?;
    check_output_size("Image", w as u64, h as u64)?;
    if w as u64 * h as u64 * 4 > max_bytes {
        return Err(KernelError::out_of_memory("ctx.nd image exceeds the available array memory or element limit."));
    }
    let img = decode_image(bytes)?.into_rgba8();
    let shape = vec![img.height() as usize, img.width() as usize, 4];
    Ok(NdBuffer::new(NdDtype::Uint8, shape, img.into_raw()).map_err(KernelError::internal)?.into_wire_json(out))
}

pub(super) fn encode_nd_pixels(dtype: NdDtype, shape: &[usize], data: &[u8], format: &str, quality: u8) -> KernelResult<Vec<u8>> {
    let (h,w,channels) = match shape {
        &[h,w] | &[h,w,1] => (h,w,1),
        &[h,w,c @ (3 | 4)] => (h,w,c),
        _ => return Err(KernelError::bad_request("Expected uint8 pixels with shape [H, W] or [H, W, 1/3/4].")),
    };
    if dtype != NdDtype::Uint8 { return Err(KernelError::bad_request("Image pixels must have dtype uint8.")); }
    check_output_size("Image", w as u64, h as u64)?;
    let mut out = Vec::new();
    let color = match channels { 1 => image::ExtendedColorType::L8, 3 => image::ExtendedColorType::Rgb8, _ => image::ExtendedColorType::Rgba8 };
    match format {
        "png" => image::codecs::png::PngEncoder::new(&mut out).write_image(data, w as u32, h as u32, color),
        "jpg" | "jpeg" => {
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
            if channels == 4 {
                let rgb = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(w as u32, h as u32, data)
                    .ok_or_else(|| KernelError::bad_request("Invalid image data length."))?;
                encoder.encode_image(&rgb)
            } else {
                encoder.encode(data, w as u32, h as u32, color)
            }
        }
        _ => return Err(KernelError::bad_request("Image format must be png or jpeg.")),
    }.map_err(|e| KernelError::bad_request(format!("Could not encode image: {e}")))?;
    Ok(out)
}

// -------------------------------------------------------------------------------------------------
// Palette & texture post operations

fn op_image_quantize_median_cut(
    args: &Value,
    buffers: &mut Buffers,
    out_buffers: &mut Buffers,
    tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let nd = tensor(
        args.get("tensor").ok_or_else(|| KernelError::bad_request("Missing 'tensor'."))?,
        buffers,
        tensors,
    )?;
    let [1, pixels, 3] = nd.shape.as_slice() else {
        return Err(KernelError::bad_request("Expected a uint8 RGB tensor of shape [1, pixels, 3]."));
    };
    if nd.dtype != NdDtype::Uint8 || *pixels == 0 || *pixels as u64 > MAX_IMAGE_PIXELS {
        return Err(KernelError::bad_request("Expected a nonempty uint8 RGB tensor within the image size limit."));
    }
    let colors = need_usize(args, "colors")?;
    if !(1..=256).contains(&colors) {
        return Err(KernelError::bad_request("Choose 1 to 256 colors."));
    }
    let (palette, indices) = pk::median_cut::quantize(&nd.data, colors)
        .map_err(KernelError::bad_request)?;
    let indices = NdBuffer::new(NdDtype::Uint8, vec![1, *pixels], indices)
        .map_err(KernelError::internal)?;
    let entries = palette.len();
    let palette = NdBuffer::new(NdDtype::Uint8, vec![entries, 3], palette.into_iter().flatten().collect())
        .map_err(KernelError::internal)?;
    Ok(json!({
        "indices": indices.into_wire_json(out_buffers),
        "palette": palette.into_wire_json(out_buffers),
    }))
}

fn op_palette_extract(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let k = args.get("colors").and_then(|v| v.as_u64()).unwrap_or(16).clamp(2, 256) as usize;
    let opaque_only = args.get("opaque_only").and_then(|v| v.as_bool()).unwrap_or(true);
    let cols = pk::pixel_post::extract_palette_kmeans(&img, k, opaque_only);
    let hexes: Vec<String> = cols.iter().map(|&c| pk::palette_tuner::rgb_to_hex(c)).collect();
    Ok(json!({ "colors": cols, "hex": hexes }))
}

fn op_palette_remap(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let rgb = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8();
    let pal = parse_palette_arg(
        args.get("palette")
            .ok_or_else(|| KernelError::bad_request("palette_remap requires 'palette'."))?,
    )?;
    let out_pal = match args.get("out_palette") {
        Some(v) if !v.is_null() => parse_palette_arg(v)?,
        _ => pal.clone(),
    };
    let flat_in: Vec<u8> = pal.iter().flat_map(|c| c.iter().copied()).collect();
    let flat_out: Vec<u8> = out_pal.iter().flat_map(|c| c.iter().copied()).collect();
    let perceptual = args.get("perceptual").and_then(|v| v.as_bool()).unwrap_or(true);
    let dither = args.get("dither").and_then(|v| v.as_str()).unwrap_or("none");
    let bayer = pk::palette_ops::parse_bayer_order(dither);
    let amount = args.get("dither_amount").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let mapped = pk::pixel::remap_palette(
        rgb.height() as usize,
        rgb.width() as usize,
        rgb.as_raw(),
        &flat_in,
        &flat_out,
        perceptual,
        bayer,
        amount,
        1,
    )
    .map_err(KernelError::bad_request)?;
    let out = RgbImage::from_raw(rgb.width(), rgb.height(), mapped)
        .ok_or_else(|| KernelError::internal("Remapped image buffer mismatch."))?;
    let blob = store_blob(blobs, encode_png_rgb(&out)?)?;
    Ok(json!({ "blob": blob, "width": out.width(), "height": out.height() }))
}

fn op_palette_read_strip(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let cols = pk::pixel_post::read_palette_strip_bytes(&raw)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let meta = pk::pixel_post::read_palette_meta_bytes(&raw);
    let hexes: Vec<String> = cols.iter().map(|&c| pk::palette_tuner::rgb_to_hex(c)).collect();
    Ok(json!({ "colors": cols, "hex": hexes, "meta": meta }))
}

fn op_palette_encode_strip(args: &Value, blobs: &mut BlobStore) -> KernelResult<Value> {
    let cols = parse_palette_arg(
        args.get("colors")
            .ok_or_else(|| KernelError::bad_request("palette_encode_strip requires 'colors'."))?,
    )?;
    let meta: HashMap<String, String> = args
        .get("meta")
        .and_then(|v| v.as_object())
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    let png = pk::pixel_post::encode_palette_strip_bytes(&cols, &meta)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let blob = store_blob(blobs, png)?;
    Ok(json!({ "blob": blob, "count": cols.len() }))
}

fn op_palette_ramps(args: &Value) -> KernelResult<Value> {
    let cols = parse_palette_arg(
        args.get("colors")
            .ok_or_else(|| KernelError::bad_request("palette_ramps requires 'colors'."))?,
    )?;
    let meta = opt_arg(args, "ramps_meta").map(|value| {
        value.as_str().ok_or_else(|| KernelError::bad_request("'ramps_meta' must be a string."))
    }).transpose()?;
    let anchors = opt_arg(args, "anchors").map(parse_palette_arg).transpose()?;
    Ok(pk::palette_ops::ramps_payload(&cols, meta, anchors.as_deref()))
}

fn op_palette_tune(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let atlas = decode_image(&read_bytes_field(args, "atlas", buffers, blobs)?)?.to_rgb8();
    let seeds = parse_palette_arg(
        args.get("seeds")
            .ok_or_else(|| KernelError::bad_request("palette_tune requires 'seeds'."))?,
    )?;
    let default_rec = pk::palette_tuner::default_recipe();
    let recipe = args.get("recipe").unwrap_or(&default_rec);
    let preset = match args.get("preset") {
        Some(v) if !v.is_null() => Some(parse_palette_arg(v)?),
        _ => None,
    };
    let dither = args.get("dither").and_then(|v| v.as_str()).unwrap_or("none");
    let amount = args.get("dither_amount").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let res = pk::palette_tuner::tune_atlas(
        &atlas,
        &seeds,
        recipe,
        preset.as_deref(),
        dither,
        amount,
        1,
        "",
        false,
        None,
        None,
    )
    .map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, encode_png_rgb(&res.image)?)?;
    Ok(json!({ "blob": blob, "info": res.info }))
}

fn op_image_sample_rgb_alpha(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let image = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let size = req_u64(args, "size")?;
    if size != 0 {
        check_output_size("Texture size", size, size)?;
    }
    let use_mode = req_bool(args, "use_mode")?;
    let (rgb, alpha) = pk::palette_ops::sample_rgb_and_alpha(&image, size as u32, use_mode)
        .map_err(KernelError::bad_request)?;
    let (w, h) = rgb.dimensions();
    let mask = match alpha {
        Some(a) => {
            let img = GrayImage::from_raw(w, h, a)
                .ok_or_else(|| KernelError::internal("Atlas mask buffer mismatch."))?;
            store_blob(blobs, encode_png_grey(&img)?)?
        }
        None => Value::Null,
    };
    let atlas = store_blob(blobs, encode_png_rgb(&rgb)?)?;
    Ok(json!({ "atlas": atlas, "mask": mask, "width": w, "height": h }))
}

fn patch_sampled_texture(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore,
    mesh: &[u8], texture: &[u8], sampler: &str,
) -> KernelResult<Vec<u8>> {
    let atlas = decode_image(texture)?.to_rgb8();
    let nearest = match sampler {
        "nearest" => true,
        "linear" => false,
        _ => return Err(KernelError::bad_request("'texture_sampler' must be nearest or linear.")),
    };
    let alpha: Option<Vec<u8>> = match opt_arg(args, "texture_mask") {
        Some(v) => {
            let m = to_grey(&decode_image(&read_bytes_value(v, buffers, blobs)?)?);
            if m.dimensions() != atlas.dimensions() {
                return Err(KernelError::bad_request(format!(
                    "mask must have the atlas's size {}x{}; got {}x{}.",
                    atlas.width(),
                    atlas.height(),
                    m.width(),
                    m.height()
                )));
            }
            Some(m.into_raw())
        }
        None => None,
    };
    let mut doc = pk::glb_patch::ModelDoc::from_bytes(mesh).map_err(KernelError::bad_request)?;
    pk::palette_ops::write_model_atlas(&mut doc, &atlas, alpha.as_deref(), nearest)
        .map_err(KernelError::bad_request)?;
    doc.into_bytes().map_err(KernelError::internal)
}

/// Remap an atlas through ramps (`palette_tuner::tune_atlas`), every setting passed by the caller.
fn op_texture_atlas_tune(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let atlas = decode_image(&read_bytes_field(args, "atlas", buffers, blobs)?)?.to_rgb8();
    let seeds = parse_palette_arg(req_arg(args, "seeds")?)?;
    let recipe = req_arg(args, "recipe")?;
    if !recipe.is_object() {
        return Err(KernelError::bad_request("'recipe' must be an object."));
    }
    let preset = parse_palette_arg(req_arg(args, "preset")?)?;
    if preset.is_empty() {
        return Err(KernelError::bad_request("'preset' needs at least one colour."));
    }
    let preset_ramps: Option<Vec<Vec<usize>>> = match opt_arg(args, "preset_ramps") {
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|_| {
            KernelError::bad_request("'preset_ramps' must be an array of arrays of colour indices.")
        })?),
        None => None,
    };
    let preset_anchors = opt_arg(args, "preset_anchors").map(parse_palette_arg).transpose()?;
    let preset_name = req_str(args, "preset_name")?;
    let dither = req_str(args, "dither")?;
    let amount = req_f64(args, "dither_amount")? as f32;
    let band = req_u64(args, "dither_band")?;
    if band > 64 {
        return Err(KernelError::bad_request(format!("dither_band must be 0 to 64; got {band}.")));
    }
    let want_labels = req_bool(args, "want_labels")?;
    let res = pk::palette_tuner::tune_atlas(
        &atlas,
        &seeds,
        recipe,
        Some(&preset),
        dither,
        amount,
        band as usize,
        preset_name,
        want_labels,
        preset_ramps.as_deref(),
        preset_anchors.as_deref(),
    )
    .map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, encode_png_rgb(&res.image)?)?;
    if opt_arg(args, "labels_png").and_then(Value::as_bool) == Some(true) {
        let labels_png = res.labels.as_deref().map(|labels| {
            let image = pk::palette_tuner::label_png_rgba(res.image.width(), res.image.height(), labels);
            store_blob(blobs, encode_png_rgba(&image)?)
        }).transpose()?;
        return Ok(json!({ "blob": blob, "info": res.info, "labels_png": labels_png }));
    }
    Ok(json!({ "blob": blob, "info": res.info, "labels": res.labels }))
}

fn op_tex_post(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw_mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let cfg = args.get("cfg").cloned().unwrap_or_else(|| json!({}));
    let (tex_size, nearest) = pk::tex_post::atlas_settings(&cfg);
    let use_mode = cfg
        .get("use_mode_downscale")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let preset_colors = match args.get("preset_colors") {
        Some(v) if !v.is_null() => Some(parse_palette_arg(v)?),
        _ => None,
    };
    let preset = preset_colors.map(|colors| pk::tex_post::ResolvedPresetPalette {
        name: String::new(),
        colors,
        anchors: None,
        ramps: None,
        ramp_names: Vec::new(),
    });
    let plan = pk::tex_post::PureAtlasPlan {
        tuner: None,
        palette_mode: cfg
            .get("palette_mode")
            .and_then(|v| v.as_str())
            .unwrap_or(if preset.is_some() { "preset" } else { "auto" })
            .to_string(),
        palette_name: cfg
            .get("palette_name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        auto_colors: cfg
            .get("auto_colors")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize,
        dither: cfg
            .get("dither")
            .and_then(|v| v.as_str())
            .unwrap_or("none")
            .to_string(),
        dither_amount: cfg
            .get("dither_amount")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32,
        view_palette: None,
        ref_image: None,
        preset_palette: preset,
    };
    let out_bytes = pk::palette_ops::patch_glb_atlas_bytes(
        &raw_mesh,
        tex_size,
        nearest,
        use_mode,
        |atlas| pk::tex_post::post_atlas_pure(atlas, &plan).map_err(|e| e.to_string()),
    )
    .map_err(KernelError::bad_request)?;
    let len = out_bytes.len();
    let blob = store_blob(blobs, out_bytes)?;
    Ok(json!({ "blob": blob, "bytes": len }))
}

// -------------------------------------------------------------------------------------------------
// 3D Mesh, UV, Bake, Preview, Rig, Animation, Sculpt, Knife, Parts, Expressions

fn op_mesh_info(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let atlas = pk::pixel_post::inspect_glb_atlas_bytes(&raw);
    Ok(json!({
        "vertices": mesh.positions.len(),
        "triangles": mesh.indices.len() / 3,
        "has_normals": !mesh.normals.is_empty(),
        "has_uvs": !mesh.uvs.is_empty(),
        "has_texture": mesh.texture_png.is_some(),
        "alpha_cutout": mesh.alpha_cutout,
        "atlas": atlas,
    }))
}

fn op_mesh_base_texture(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let tex = if args["raw"].as_bool() == Some(true) {
        pk::glb_patch::ModelDoc::from_bytes(&raw).map_err(KernelError::bad_request)?.base_color_png()
    } else {
        pk::glb_patch::read_base_texture_png(&raw).map_err(KernelError::bad_request)?
    };
    match tex {
        Some(png) => {
            let blob = store_blob(blobs, png)?;
            Ok(json!({ "blob": blob }))
        }
        None => Ok(json!({ "blob": null })),
    }
}

fn op_mesh_clean(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let cleaned = pk::mesh_ops::clean_highpoly_mesh(&mesh);
    let out = pk::glb_io::write_glb_bytes(&cleaned).map_err(KernelError::internal)?;
    let tris = cleaned.indices.len() / 3;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "vertices": cleaned.positions.len(), "triangles": tris }))
}

fn op_mesh_decimate(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let target_faces = args
        .get("target_faces")
        .and_then(|v| v.as_u64())
        .unwrap_or(2000)
        .max(4) as usize;
    let planar_weight = args
        .get("planar_weight")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let dec = pk::mesh_ops::decimate_qem(&mesh, target_faces, None, planar_weight);
    let out = pk::glb_io::write_glb_bytes(&dec).map_err(KernelError::internal)?;
    let tris = dec.indices.len() / 3;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "vertices": dec.positions.len(), "triangles": tris }))
}

fn op_mesh_retopo(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let (target_faces, opts) = retopo_args(args)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let weights = parse_weights(args, "vertex_weights", mesh.positions.len(), "vertex")?;
    let dec = pk::retopo::decimate_lowpoly(&mesh, target_faces, weights.as_deref(), opts);
    let out = pk::glb_io::write_glb_bytes(&dec).map_err(KernelError::internal)?;
    let tris = dec.indices.len() / 3;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "vertices": dec.positions.len(), "triangles": tris }))
}

fn op_mesh_unwrap_uv(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mode = uv_mode_arg(args, "mode")?;
    let charts = parse_charts(args, "charts")?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let weights = parse_weights(args, "face_weights", mesh.indices.len() / 3, "triangle")?;
    let (unwrapped, rects) =
        pk::uv_unwrap::unwrap_mesh_uvs_weighted(&mesh, mode, weights.as_deref(), &charts)
            .map_err(KernelError::bad_request)?;
    let out = pk::glb_io::write_glb_bytes(&unwrapped).map_err(KernelError::internal)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({
        "blob": blob,
        "vertices": unwrapped.positions.len(),
        "uvs": unwrapped.uvs.len(),
        "charts": pk::detail_texel::chart_rects_json(&rects),
    }))
}

/// Weld, decimate and unwrap a dense model in one pass: detail stamps weight the decimation, texel
/// stamps the UV density, and reserved charts get UV rects of their own.
fn op_mesh_build_low_poly(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let (target_faces, opts) = retopo_args(args)?;
    let layout = uv_mode_arg(args, "layout")?;
    let detail = parse_stamps(args, "detail_stamps")?;
    let texel = parse_stamps(args, "texel_stamps")?;
    let charts = parse_charts(args, "charts")?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let welded = pk::mesh_ops::weld_and_drop_degenerate(&mesh);
    if welded.indices.len() < 3 {
        return Err(KernelError::bad_request("The base mesh has no triangles to rebuild from."));
    }
    let detail_weights = if detail.is_empty() {
        None
    } else {
        pk::detail_texel::detail_stamps_to_weights(&welded.positions, &detail)
    };
    let dec = pk::retopo::decimate_lowpoly(&welded, target_faces, detail_weights.as_deref(), opts);
    let face_weights = if texel.is_empty() {
        None
    } else {
        pk::detail_texel::texel_face_weights(&dec.positions, &faces_of(&dec.indices), &texel)
    };
    let (low, rects) =
        pk::uv_unwrap::unwrap_mesh_uvs_weighted(&dec, layout, face_weights.as_deref(), &charts)
            .map_err(KernelError::bad_request)?;
    let out = pk::glb_io::write_glb_bytes(&low).map_err(KernelError::internal)?;
    let tris = low.indices.len() / 3;
    let blob = store_blob(blobs, out)?;
    Ok(json!({
        "blob": blob,
        "vertices": low.positions.len(),
        "triangles": tris,
        "charts": pk::detail_texel::chart_rects_json(&rects),
    }))
}

fn op_mesh_compact(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let (out, stats) = pk::outfit_ops::compact_glb_mesh(&raw).map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "stats": stats }))
}

fn op_mesh_merge(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let arr = args
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("mesh_merge requires 'meshes' array."))?;
    let mut owned = Vec::with_capacity(arr.len());
    for item in arr {
        owned.push(read_bytes_value(item, buffers, blobs)?);
    }
    let names: Vec<&str> = args["names"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).collect();
    if names.len() != owned.len() {
        return Err(KernelError::bad_request("mesh_merge requires a name in 'names' for each mesh."));
    }
    let named: Vec<(&str, &[u8])> = names.into_iter().zip(owned.iter().map(|v| v.as_slice())).collect();
    let out = pk::outfit_ops::merge_character_glbs(&named).map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}

fn op_mesh_double_sided(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let enabled = args.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
    let out = pk::outfit_ops::set_glb_double_sided(&raw, enabled).map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}

fn op_mesh_transform(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mat = parse_mat16(
        args.get("matrix")
            .ok_or_else(|| KernelError::bad_request("mesh_transform requires 'matrix'."))?,
    )?;
    let out = pk::glb_patch::transform_glb_bytes(&raw, &mat).map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}

fn op_mesh_split_uv_rect(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let png = read_bytes_field(args, "texture", buffers, blobs)?;
    let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("panel");
    let r = args
        .get("rect")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("mesh_split_uv_rect requires 'rect' [u0,v0,u1,v1]."))?;
    if r.len() != 4 {
        return Err(KernelError::bad_request("rect must have 4 floats."));
    }
    let rect = [
        r[0].as_f64().unwrap_or(0.0) as f32,
        r[1].as_f64().unwrap_or(0.0) as f32,
        r[2].as_f64().unwrap_or(1.0) as f32,
        r[3].as_f64().unwrap_or(1.0) as f32,
    ];
    let out = pk::glb_patch::split_uv_rect(&raw, rect, &png, name).map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}

fn op_mesh_outline_hull(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("darker");
    let width = args
        .get("width")
        .and_then(|v| v.as_f64())
        .unwrap_or(pk::outline::DEFAULT_WIDTH as f64) as f32;
    let color = args
        .get("color")
        .and_then(|v| v.as_str())
        .unwrap_or(pk::outline::DEFAULT_COLOR);
    let out = pk::outline::outline_hull(&raw, mode, width, color)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}

fn op_mesh_render_views(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let views_owned: Vec<String> = args
        .get("views")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    x.as_str()
                        .or_else(|| x.get("label").and_then(|l| l.as_str()))
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_else(|| vec!["front".into(), "side".into(), "back".into()]);
    if views_owned.len() > MAX_RENDER_VIEWS {
        return Err(KernelError::bad_request(format!(
            "Render at most {MAX_RENDER_VIEWS} views at once; got {}.",
            views_owned.len()
        )));
    }
    let views: Vec<&str> = views_owned.iter().map(String::as_str).collect();
    let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(256).clamp(32, 2048) as u32;
    let shading_raw = args.get("shading").and_then(|v| v.as_str()).unwrap_or("texture");
    let shading = match shading_raw {
        "" | "lit" | "textured" => "texture",
        other => other,
    };
    let wireframe = args.get("wireframe").and_then(|v| v.as_bool()).unwrap_or(false);
    let clip = args.get("clip").and_then(|v| v.as_str());
    let clip_frac = args.get("clip_frac").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
    let pitch_deg = args.get("pitch_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let supersample = args.get("supersample").and_then(|v| v.as_u64()).unwrap_or(1).clamp(1, 4) as u32;
    let texture_override: Option<RgbImage> = match args.get("texture_override") {
        Some(v) if !v.is_null() => {
            let tex_bytes = read_bytes_value(v, buffers, blobs)?;
            Some(decode_image(&tex_bytes)?.to_rgb8())
        }
        _ => None,
    };
    let res = pk::preview3d::render_views_opts(
        &raw,
        &views,
        size,
        pitch_deg,
        None,
        shading,
        wireframe,
        clip,
        clip_frac,
        supersample,
        texture_override.as_ref(),
        None,
    )
    .map_err(|e| KernelError::bad_request(e.message))?;
    let mut out = Vec::with_capacity(res.tiles.len());
    for (label, img) in res.tiles {
        let blob = store_blob(blobs, encode_png_rgb(&img)?)?;
        out.push(json!({ "label": label, "blob": blob }));
    }
    Ok(json!({ "views": out, "faces": res.faces, "textured": res.textured,
        "clip": res.clip, "clips": res.clips }))
}


fn op_mesh_ray_pick(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let width = args.get("width").and_then(|v| v.as_u64()).unwrap_or(512).clamp(1, MAX_PICK_SIDE) as u32;
    let height = args.get("height").and_then(|v| v.as_u64()).unwrap_or(512).clamp(1, MAX_PICK_SIDE) as u32;
    let x = args.get("x").or_else(|| args.get("u")).and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
    let y = args.get("y").or_else(|| args.get("v")).and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
    let yaw = args.get("yaw_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let pitch = args.get("pitch_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let hit = pk::preview3d::ray_pick(&raw, width, height, yaw, pitch, x, y, None, None, 0.5, None)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    match hit {
        Some(h) => Ok(json!({
            "hit": true,
            "position": h.position,
            "normal": h.normal,
            "face_index": h.face_index,
            "uv": h.uv,
        })),
        None => Ok(json!({ "hit": false })),
    }
}

fn op_mesh_align_canonical(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let target_h = args.get("target_height").and_then(|v| v.as_f64()).unwrap_or(1.8) as f32;
    let (mat, info) = pk::align3d::character_canonical_matrix(
        &mesh.positions,
        &mesh.indices,
        target_h,
    );
    Ok(json!({ "matrix": pk::align3d::matrix_to_json(&mat), "info": info }))
}

/// The matrix that fits `mesh` onto `base`, at the base's own height.
fn op_mesh_align_to_base(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let mesh = pk::glb_io::read_glb_bytes(&read_bytes_field(args, "mesh", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    let base = pk::glb_io::read_glb_bytes(&read_bytes_field(args, "base", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    for (name, m) in [("mesh", &mesh), ("base", &base)] {
        if m.indices.len() < 3 {
            return Err(KernelError::bad_request(format!("'{name}' has no triangles.")));
        }
    }
    let (mat, info) = pk::align3d::fit_to_base_matrix(
        &mesh.positions,
        &mesh.indices,
        &base.positions,
        &base.indices,
        None,
    );
    Ok(json!({ "matrix": pk::align3d::matrix_to_json(&mat), "info": info }))
}

fn op_mesh_align_object(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let size_dim = args.get("size_dim").and_then(|v| v.as_str()).unwrap_or("max");
    let target = args.get("target_size").and_then(|v| v.as_f64()).map(|f| f as f32);
    let quarter_turns = args.get("quarter_turns").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    let flip = args.get("flip").and_then(|v| v.as_bool()).unwrap_or(false);
    let auto_forward = args.get("auto_forward").and_then(|v| v.as_bool()).unwrap_or(true);
    let long_axis = args.get("long_axis").and_then(|v| v.as_str()).unwrap_or("x");
    let tip_forward = args.get("tip_forward").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mat, info) = pk::align3d::prop_canonical_matrix(
        &mesh.positions,
        size_dim,
        target,
        quarter_turns,
        flip,
        auto_forward,
        long_axis,
        tip_forward,
    );
    Ok(json!({ "matrix": pk::align3d::matrix_to_json(&mat), "info": info }))
}

fn op_mesh_suggest_cuts(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let category = need_str(args, "category")?;
    let mesh = pk::rig_api::parts_mesh(&raw, need_f64(args, "band_frac")?, need_f64(args, "tiny_frac")?)
        .map_err(KernelError::bad_request)?;
    let mut result = pk::cutsuggest::suggest_cuts(&mesh.wverts, &mesh.wfaces, category);
    result["pieces_now"] = json!(mesh.ncomp);
    Ok(result)
}

fn parse_vec3_f64(val: Option<&Value>, field: &str) -> KernelResult<[f64; 3]> {
    let arr = val
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request(format!("'{field}' must be a 3-element array.")))?;
    if arr.len() != 3 {
        return Err(KernelError::bad_request(format!(
            "'{field}' must have exactly 3 numbers."
        )));
    }
    let mut out = [0.0f64; 3];
    for (i, item) in arr.iter().enumerate() {
        let f = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| KernelError::bad_request(format!("'{field}' must contain finite numbers.")))?;
        out[i] = f;
    }
    Ok(out)
}

fn parse_cut_op(val: Option<&Value>, default_op: pk::knife3d::CutOp) -> KernelResult<pk::knife3d::CutOp> {
    let Some(raw) = val.and_then(|v| v.as_str()) else {
        return Ok(default_op);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => Ok(default_op),
        "carve" | "subtract" => Ok(pk::knife3d::CutOp::Carve),
        "separate" | "shell" => Ok(pk::knife3d::CutOp::Separate),
        other => Err(KernelError::bad_request(format!(
            "Unsupported cut mode '{other}': expected 'carve', 'subtract', or 'separate'."
        ))),
    }
}

fn euler_xyz_axes(rot: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (sx, cx) = rot[0].sin_cos();
    let (sy, cy) = rot[1].sin_cos();
    let (sz, cz) = rot[2].sin_cos();
    // Columns of Rz * Ry * Rx
    let u = [cz * cy, sz * cy, -sy];
    let v = [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx];
    let w = [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx];
    (u, v, w)
}

fn normalize_vec3(v: [f64; 3], field: &str) -> KernelResult<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len < 1e-9 {
        return Err(KernelError::bad_request(format!(
            "'{field}' must be a non-zero vector."
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

fn parse_knife_cut(raw_item: &Value, span: f64) -> KernelResult<Option<pk::knife3d::KnifeCut>> {
    let item = raw_item
        .as_object()
        .and_then(|m| m.get("cut"))
        .filter(|v| v.is_object())
        .unwrap_or(raw_item);
    let obj = item
        .as_object()
        .ok_or_else(|| KernelError::bad_request("Each entry in 'cuts' must be a JSON object."))?;
    if obj.get("enabled").and_then(|v| v.as_bool()) == Some(false) {
        return Ok(None);
    }

    let tag = obj
        .get("kind")
        .or_else(|| obj.get("shape"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase());
    let is_shape_shorthand = obj.contains_key("shape") && !obj.contains_key("kind");
    let default_op = if is_shape_shorthand {
        pk::knife3d::CutOp::Carve
    } else {
        pk::knife3d::CutOp::Separate
    };

    match tag.as_deref() {
        Some("box") => {
            let center = parse_vec3_f64(obj.get("center"), "cut.center")?;
            let half = if obj.contains_key("half") {
                parse_vec3_f64(obj.get("half"), "cut.half")?
            } else if obj.contains_key("size") {
                let sz = parse_vec3_f64(obj.get("size"), "cut.size")?;
                [sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5]
            } else {
                return Err(KernelError::bad_request(
                    "Box cut requires 'half' or 'size' [x, y, z].",
                ));
            };
            if half.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(KernelError::bad_request("Box cut extents must be positive."));
            }
            let (axis_u, axis_v, axis_w) =
                if obj.contains_key("axis_u") || obj.contains_key("axis_v") || obj.contains_key("axis_w") {
                    let u = if obj.contains_key("axis_u") {
                        parse_vec3_f64(obj.get("axis_u"), "cut.axis_u")?
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let v = if obj.contains_key("axis_v") {
                        parse_vec3_f64(obj.get("axis_v"), "cut.axis_v")?
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let w = if obj.contains_key("axis_w") {
                        parse_vec3_f64(obj.get("axis_w"), "cut.axis_w")?
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    (u, v, w)
                } else if obj.contains_key("rotation") {
                    euler_xyz_axes(parse_vec3_f64(obj.get("rotation"), "cut.rotation")?)
                } else {
                    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
                };
            let mode = parse_cut_op(obj.get("mode"), default_op)?;
            let gap = obj
                .get("gap")
                .and_then(|v| v.as_f64())
                .filter(|g| g.is_finite() && *g > 0.0)
                .unwrap_or(0.012);
            let mirror_x = obj.get("mirror_x").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(Some(pk::knife3d::KnifeCut::Box(pk::knife3d::BoxCut {
                kind: pk::knife3d::BoxTag::Box,
                mode,
                center,
                half,
                axis_u,
                axis_v,
                axis_w,
                gap,
                mirror_x,
                enabled: true,
            })))
        }
        Some("cylinder") => {
            let center = parse_vec3_f64(obj.get("center"), "cut.center")?;
            let axis = if obj.contains_key("axis") {
                normalize_vec3(parse_vec3_f64(obj.get("axis"), "cut.axis")?, "cut.axis")?
            } else {
                [0.0, 1.0, 0.0]
            };
            let radius = obj
                .get("radius")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| KernelError::bad_request("Cylinder cut requires positive 'radius'."))?;
            let half_height = obj
                .get("half_height")
                .and_then(|v| v.as_f64())
                .or_else(|| obj.get("height").and_then(|v| v.as_f64()).map(|h| h * 0.5))
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    KernelError::bad_request(
                        "Cylinder cut requires positive 'half_height' or 'height'.",
                    )
                })?;
            let mode = parse_cut_op(obj.get("mode"), default_op)?;
            let gap = obj
                .get("gap")
                .and_then(|v| v.as_f64())
                .filter(|g| g.is_finite() && *g > 0.0)
                .unwrap_or(0.012);
            let mirror_x = obj.get("mirror_x").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(Some(pk::knife3d::KnifeCut::Cylinder(
                pk::knife3d::CylinderCut {
                    kind: pk::knife3d::CylinderTag::Cylinder,
                    mode,
                    center,
                    axis,
                    radius,
                    half_height,
                    gap,
                    mirror_x,
                    enabled: true,
                },
            )))
        }
        _ if obj.contains_key("eye") && obj.contains_key("r0") && obj.contains_key("r1") => {
            let eye = parse_vec3_f64(obj.get("eye"), "cut.eye")?;
            let r0 = parse_vec3_f64(obj.get("r0"), "cut.r0")?;
            let r1 = parse_vec3_f64(obj.get("r1"), "cut.r1")?;
            let dmin = obj
                .get("dmin")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .ok_or_else(|| KernelError::bad_request("Plane cut requires finite 'dmin'."))?;
            let dmax = obj
                .get("dmax")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > dmin)
                .ok_or_else(|| {
                    KernelError::bad_request("Plane cut requires finite 'dmax' > 'dmin'.")
                })?;
            let gap = obj
                .get("gap")
                .and_then(|v| v.as_f64())
                .filter(|g| g.is_finite() && *g > 0.0)
                .unwrap_or(0.012);
            Ok(Some(pk::knife3d::KnifeCut::Plane(pk::knife3d::PlaneCut {
                eye,
                r0,
                r1,
                dmin,
                dmax,
                gap,
                enabled: true,
            })))
        }
        Some("plane") => {
            let center = parse_vec3_f64(obj.get("center"), "cut.center")?;
            let n = normalize_vec3(
                if obj.contains_key("normal") {
                    parse_vec3_f64(obj.get("normal"), "cut.normal")?
                } else {
                    [0.0, 1.0, 0.0]
                },
                "cut.normal",
            )?;
            // Build orthonormal tangent basis (t1, t2) with t1 x t2 = n.
            let ref_v = if n[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t1 = normalize_vec3(
                [
                    ref_v[1] * n[2] - ref_v[2] * n[1],
                    ref_v[2] * n[0] - ref_v[0] * n[2],
                    ref_v[0] * n[1] - ref_v[1] * n[0],
                ],
                "cut.normal",
            )?;
            let t2 = [
                n[1] * t1[2] - n[2] * t1[1],
                n[2] * t1[0] - n[0] * t1[2],
                n[0] * t1[1] - n[1] * t1[0],
            ];
            let d = (4.0 * span).max(2.0);
            let gap = obj
                .get("gap")
                .and_then(|v| v.as_f64())
                .filter(|g| g.is_finite() && *g > 0.0)
                .unwrap_or((0.02 * span).max(0.012));
            let eye = [
                center[0] - t1[0] * d,
                center[1] - t1[1] * d,
                center[2] - t1[2] * d,
            ];
            let r0 = normalize_vec3([t1[0] - t2[0], t1[1] - t2[1], t1[2] - t2[2]], "cut.r0")?;
            let r1 = normalize_vec3([t1[0] + t2[0], t1[1] + t2[1], t1[2] + t2[2]], "cut.r1")?;
            Ok(Some(pk::knife3d::KnifeCut::Plane(pk::knife3d::PlaneCut {
                eye,
                r0,
                r1,
                dmin: 0.1 * d,
                dmax: 2.0 * d,
                gap,
                enabled: true,
            })))
        }
        _ => Err(KernelError::bad_request(
            "Invalid cut specification: expected 'box', 'cylinder', or 'plane' fields.",
        )),
    }
}

fn knife_cut_to_raw_direct(cut: pk::knife3d::KnifeCut) -> pk::knife3d::KnifeCutRaw {
    match cut {
        pk::knife3d::KnifeCut::Box(b) => pk::knife3d::KnifeCutRaw::Box(pk::knife3d::BoxCutRaw {
            kind: b.kind,
            mode: b.mode,
            center: b.center,
            half: b.half,
            axis_u: b.axis_u,
            axis_v: b.axis_v,
            axis_w: b.axis_w,
            gap: b.gap,
        }),
        pk::knife3d::KnifeCut::Cylinder(c) => {
            pk::knife3d::KnifeCutRaw::Cylinder(pk::knife3d::CylinderCutRaw {
                kind: c.kind,
                mode: c.mode,
                center: c.center,
                axis: c.axis,
                radius: c.radius,
                half_height: c.half_height,
                gap: c.gap,
            })
        }
        pk::knife3d::KnifeCut::Plane(p) => {
            pk::knife3d::KnifeCutRaw::Plane(pk::knife3d::PlaneCutRaw {
                eye: p.eye,
                r0: p.r0,
                r1: p.r1,
                dmin: p.dmin,
                dmax: p.dmax,
                gap: p.gap,
            })
        }
    }
}

fn op_mesh_sdf_carve(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let res = args.get("res").and_then(|v| v.as_u64()).unwrap_or(64).clamp(16, 256) as usize;
    let pad = args.get("pad").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32;
    let (grid, bounds, to_aligned, _meta) =
        pk::outfit_ops::mesh_to_sdf_grid(&mesh.positions, &mesh.indices, res, pad)
            .map_err(KernelError::bad_request)?;

    let raw_space = args.get("raw").and_then(|v| v.as_bool()).unwrap_or(false)
        || args.get("space").and_then(|v| v.as_str()) == Some("raw");
    let span = if raw_space {
        (bounds as f64) * 2.0
    } else {
        (to_aligned.first().copied().unwrap_or(1.0).abs() * 2.0).max(1e-3)
    };

    let mut parsed_cuts: Vec<pk::knife3d::KnifeCut> = Vec::new();
    if let Some(cuts_val) = args.get("cuts").filter(|v| !v.is_null()) {
        let arr = cuts_val
            .as_array()
            .ok_or_else(|| KernelError::bad_request("mesh_sdf_carve 'cuts' must be an array."))?;
        for item in arr {
            if let Some(cut) = parse_knife_cut(item, span)? {
                parsed_cuts.push(cut);
            }
        }
    }

    let mut mat = [0.0f64; 16];
    let has_mat = to_aligned.len() == 16;
    if has_mat {
        mat.copy_from_slice(&to_aligned);
    }

    let cuts_raw: Vec<pk::knife3d::KnifeCutRaw> = if parsed_cuts.is_empty() {
        Vec::new()
    } else if raw_space || !has_mat {
        parsed_cuts.into_iter().map(knife_cut_to_raw_direct).collect()
    } else {
        pk::knife3d::cuts_to_raw(&parsed_cuts, &mat).map_err(KernelError::bad_request)?
    };

    let (raw_out, carved) =
        pk::outfit_ops::carve_sdf_grid_and_extract(&grid, res, bounds, &cuts_raw)
            .map_err(KernelError::bad_request)?;
    let out = if !raw_space && has_mat {
        pk::glb_patch::transform_glb_bytes(&raw_out, &mat).map_err(KernelError::bad_request)?
    } else {
        raw_out
    };
    let blob = store_blob(blobs, out)?;
    Ok(json!({
        "blob": blob.clone(),
        "mesh": blob,
        "carved": carved,
        "bounds": bounds,
        "to_aligned": to_aligned,
    }))
}

fn op_mesh_marching_cubes(
    args: &Value,
    buffers: &mut Buffers,
    blobs: &mut BlobStore,
    tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let value = args
        .get("grid")
        .ok_or_else(|| KernelError::bad_request("mesh_marching_cubes requires float32 'grid'."))?;
    let nd = tensor(value, buffers, tensors)?;
    if nd.dtype != NdDtype::Float32 {
        return Err(KernelError::bad_request("SDF grid must be float32."));
    }
    let res = args.get("res").and_then(|v| v.as_u64()).unwrap_or(32);
    let cells = res.checked_mul(res).and_then(|n| n.checked_mul(res));
    if !(2..=MAX_SDF_RES).contains(&res) || cells != Some((nd.data.len() / 4) as u64) {
        return Err(KernelError::bad_request(format!(
            "The SDF grid must hold res x res x res floats with res from 2 to {MAX_SDF_RES}; res {res} doesn't match its {} values.",
            nd.data.len() / 4
        )));
    }
    let res = res as usize;
    let bounds = args.get("bounds").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let floats: Vec<f32> = nd
        .data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let soup = pk::isosurface::marching_cubes_soup(&floats, res, bounds);
    let tris = soup.len() / 3;
    let indices: Vec<u32> = (0..soup.len() as u32).collect();
    let mesh = pk::glb_io::MeshData {
        positions: soup,
        indices,
        ..Default::default()
    };
    let out = pk::glb_io::write_glb_bytes(&mesh).map_err(KernelError::internal)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "triangles": tris }))
}

/// The bake settings: `BakeConfig::for_kind(object_kind)` with `cfg`'s keys laid over it (unknown keys refused).
fn bake_config_arg(args: &Value) -> KernelResult<pk::bake3d::BakeConfig> {
    let object_kind = req_bool(args, "object_kind")?;
    let over = req_arg(args, "cfg")?
        .as_object()
        .ok_or_else(|| KernelError::bad_request("'cfg' must be an object of bake settings."))?;
    let base = pk::bake3d::BakeConfig::for_kind(object_kind);
    let mut v = serde_json::to_value(&base).map_err(|e| KernelError::internal(e.to_string()))?;
    let obj = v
        .as_object_mut()
        .ok_or_else(|| KernelError::internal("Bake settings are not an object."))?;
    let mut unknown: Vec<&String> = over.keys().filter(|k| !obj.contains_key(k.as_str())).collect();
    if !unknown.is_empty() {
        unknown.sort();
        let mut known: Vec<&String> = obj.keys().collect();
        known.sort();
        return Err(KernelError::bad_request(format!(
            "mesh_bake_views: unknown cfg key{} {}; known keys: {}",
            if unknown.len() == 1 { "" } else { "s" },
            unknown.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "),
            known.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", ")
        )));
    }
    for (k, x) in over {
        obj.insert(k.clone(), x.clone());
    }
    let cfg: pk::bake3d::BakeConfig = serde_json::from_value(v)
        .map_err(|e| KernelError::bad_request(format!("mesh_bake_views: cfg: {e}")))?;
    for (name, px) in [("tex_res", cfg.tex_res), ("bake_size", cfg.bake_size)] {
        if px as u64 > MAX_ATLAS_PX {
            return Err(KernelError::bad_request(format!(
                "cfg.{name} must be at most {MAX_ATLAS_PX}; got {px}."
            )));
        }
    }
    Ok(cfg)
}

fn op_mesh_bake_views(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let views: Vec<RgbImage> = read_image_list(args, "views", buffers, blobs)?
        .iter()
        .map(|im| im.to_rgb8())
        .collect();
    let cams = parse_cameras(args, "cameras")?;
    let weights: Option<Vec<f32>> = req_array(args, "weights")?
        .iter()
        .map(|x| x.as_f64().filter(|f| f.is_finite()).map(|f| f as f32))
        .collect();
    let weights = weights.ok_or_else(|| KernelError::bad_request("'weights' must be an array of finite numbers."))?;
    if weights.len() < cams.len().min(views.len()) {
        return Err(KernelError::bad_request("mesh_bake_views: weights needs one number per camera."));
    }
    let orig: Option<Vec<RgbImage>> = match opt_arg(args, "painted_orig") {
        Some(_) => Some(
            read_image_list(args, "painted_orig", buffers, blobs)?
                .iter()
                .map(|im| im.to_rgb8())
                .collect(),
        ),
        None => None,
    };
    let depths: Option<Vec<GrayImage>> = match opt_arg(args, "depths") {
        Some(_) => Some(read_image_list(args, "depths", buffers, blobs)?.iter().map(to_grey).collect()),
        None => None,
    };
    let cfg = bake_config_arg(args)?;
    let (out, baked) = pk::bake3d::bake_views_mesh(
        mesh,
        &views,
        orig.as_deref(),
        depths.as_deref(),
        &cams,
        &weights,
        &cfg,
    )
    .map_err(KernelError::bad_request)?;
    let (sw, sh) = (out.bake_seen.width() as usize, out.bake_seen.height() as usize);
    let seen_png = pk::hidden_fill::encode_mask_png(out.bake_seen.as_raw(), sw, sh, "bake")
        .map_err(KernelError::internal)?;
    let blob = store_blob(blobs, baked)?;
    let bake_seen = store_blob(blobs, seen_png)?;
    Ok(json!({
        "blob": blob,
        "bake_seen": bake_seen,
        "tex_width": out.atlas.width(),
        "tex_height": out.atlas.height(),
        "view_palette": out.view_palette,
    }))
}

fn op_mesh_render_mv_layouts(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
    include_texture: bool,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let cams = parse_cameras(args, "cameras")?;
    if cams.len() > MAX_RENDER_VIEWS {
        return Err(KernelError::bad_request(format!(
            "'cameras' holds at most {MAX_RENDER_VIEWS} views; got {}.",
            cams.len()
        )));
    }
    let res = req_u64(args, "res")?;
    if !(1..=2048).contains(&res) {
        return Err(KernelError::bad_request(format!("res must be 1 to 2048; got {res}.")));
    }
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let rendered = pk::bake3d::render_mv_layouts_full(&mesh, &cams, res as usize)
        .map_err(KernelError::bad_request)?;
    let mut pos_blobs = Vec::with_capacity(rendered.positions.len());
    for im in &rendered.positions {
        pos_blobs.push(store_blob(blobs, encode_png_rgb(im)?)?);
    }
    let mut nrm_blobs = Vec::with_capacity(rendered.normals.len());
    for im in &rendered.normals {
        nrm_blobs.push(store_blob(blobs, encode_png_rgb(im)?)?);
    }
    let mut depth_blobs = Vec::with_capacity(rendered.depths.len());
    for im in &rendered.depths {
        depth_blobs.push(store_blob(blobs, encode_png_grey(im)?)?);
    }
    let mut textured = Vec::new();
    if include_texture {
        let (views, _) = pk::bake3d::render_mv_textured(&raw, &cams, res as usize)
            .map_err(KernelError::bad_request)?;
        for view in &views {
            textured.push(store_blob(blobs, encode_png_rgb(view)?)?);
        }
    }
    Ok(json!({
        "pos_blobs": pos_blobs,
        "nrm_blobs": nrm_blobs,
        "depth_blobs": depth_blobs,
        "frame": { "center": rendered.frame.center, "scale": rendered.frame.scale },
        "camera_info": rendered.camera_info,
        "views": cams.len(),
        "textured_blobs": textured,
    }))
}

fn op_mesh_active_views() -> KernelResult<Value> {
    let (cams, weights) = pk::bake3d::build_active_views();
    let cameras: Vec<[f32; 2]> = cams.iter().map(|&(e, a)| [e, a]).collect();
    Ok(json!({ "cameras": cameras, "weights": weights }))
}

fn op_mesh_camera_info(args: &Value) -> KernelResult<Value> {
    let cams = parse_cameras(args, "cameras")?;
    let info: Vec<i32> = cams
        .iter()
        .map(|&(e, a)| pk::bake3d::camera_info_for(e.round() as i32, a.round() as i32))
        .collect();
    Ok(json!({ "camera_info": info }))
}

fn op_image_silhouette_rgb(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let img = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?;
    let size = req_u64(args, "size")?;
    check_output_size("Picture size", size, size)?;
    let rim = req_u64(args, "rim")?.min(size) as usize;
    let threshold = req_f64(args, "luma_threshold")? as f32;
    let out = pk::bake3d::silhouette_rgb(&img, size as u32, rim, threshold);
    Ok(json!({ "blob": store_blob(blobs, encode_png_rgb(&out)?)? }))
}

fn op_image_transfer_slice_colors(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let views: Vec<RgbImage> = read_image_list(args, "views", buffers, blobs)?
        .iter()
        .map(|im| im.to_rgb8())
        .collect();
    let positions: Vec<RgbImage> = read_image_list(args, "positions", buffers, blobs)?
        .iter()
        .map(|im| im.to_rgb8())
        .collect();
    let depths: Vec<GrayImage> = read_image_list(args, "depths", buffers, blobs)?.iter().map(to_grey).collect();
    let indices = |field| -> KernelResult<Vec<usize>> {
        let rows: Vec<usize> = serde_json::from_value(req_arg(args, field)?.clone())
            .map_err(|_| KernelError::bad_request(format!("'{field}' must be a list of view indices.")))?;
        if rows.len() > views.len() || rows.iter().any(|&index| index >= views.len()) {
            return Err(KernelError::bad_request(format!("'{field}' contains out-of-range view indices.")));
        }
        Ok(rows)
    };
    let reference = indices("reference")?;
    let targets = indices("targets")?;
    let slices = req_u64(args, "slices")?;
    if !(1..=256).contains(&slices) {
        return Err(KernelError::bad_request("'slices' must be 1 to 256."));
    }
    let options = pk::bake3d::SliceColorOptions {
        slices: slices as usize,
        erode: req_f64(args, "erode")? as f32,
        soft_erode: req_f64(args, "soft_erode")? as f32,
        distance: req_f64(args, "distance")? as f32,
        blend: req_f64(args, "blend")? as f32,
    };
    let out = pk::bake3d::transfer_slice_colors(&views, &positions, &depths, &reference, &targets, options);
    let mut out_blobs = Vec::with_capacity(out.len());
    for im in &out {
        out_blobs.push(store_blob(blobs, encode_png_rgb(im)?)?);
    }
    Ok(json!({ "blobs": out_blobs }))
}

/// Refuse a picture whose header claims more pixels than the caps, before an uncapped decode.
fn check_image_header(bytes: &[u8], what: &str) -> KernelResult<()> {
    let dims = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()
        .and_then(|r| r.into_dimensions().ok());
    match dims {
        Some((w, h)) => check_output_size(what, w as u64, h as u64),
        None => Ok(()),
    }
}

fn op_image_luma_levels(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    check_image_header(&raw, "The mask")?;
    let Ok(image) = decode_image(&raw) else { return Ok(json!({ "mask": null })); };
    let levels: Vec<(u8, u8)> = serde_json::from_value(req_arg(args, "levels")?.clone())
        .map_err(|_| KernelError::bad_request("'levels' must contain [minimum, value] byte pairs."))?;
    if levels.is_empty() || levels[0].0 != 0 || levels.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(KernelError::bad_request("'levels' must start at zero and use increasing minimums."));
    }
    let mut lookup = [0; 256];
    for (i, &(start, value)) in levels.iter().enumerate() {
        let end = levels.get(i + 1).map_or(256, |pair| pair.0 as usize);
        lookup[start as usize..end].fill(value);
    }
    let mut gray = image.to_luma8();
    gray.as_mut().iter_mut().for_each(|v| *v = lookup[*v as usize]);
    let tag = pk::hidden_fill::read_png_text(&raw, req_str(args, "tag")?);
    let mask = store_blob(blobs, encode_png_grey(&gray)?)?;
    Ok(json!({ "mask": mask, "width": gray.width(), "height": gray.height(), "tag": tag }))
}

fn op_geometry_uv_sample_mask(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let surface = pk::glb_patch::read_surface(&raw).map_err(KernelError::bad_request)?;
    let width = req_u64(args, "width")?;
    let height = req_u64(args, "height")?;
    for size in [width, height] {
        if !(1..=8192).contains(&size) {
            return Err(KernelError::bad_request("A mask side must be 1 to 8192."));
        }
    }
    let (map, w, h, tag) = if let Some(value) = opt_arg(args, "mask") {
        let raw = read_bytes_value(value, buffers, blobs)?;
        check_image_header(&raw, "The mask")?;
        let Some((map, w, h)) = pk::hidden_fill::decode_mask_levels(&raw) else {
            return Ok(json!({"problem": "invalid"}));
        };
        let tolerance = req_f64(args, "fit_tolerance")?;
        if !pk::hidden_fill::mask_fits(&map, w, h, &surface, tolerance) {
            return Ok(json!({"problem": "stale"}));
        }
        (map, w, h, pk::hidden_fill::read_png_text(&raw, req_str(args, "tag")?))
    } else {
        let side = req_u64(args, "estimate_side")?;
        if !(1..=8192).contains(&side) {
            return Err(KernelError::bad_request("A mask side must be 1 to 8192."));
        }
        let side = side as usize;
        (pk::hidden_fill::estimate_seen(&surface, side), side, side, None)
    };
    let mirrored = req_bool(args, "mirrored")?;
    let unseen = pk::hidden_fill::resample_unseen(&map, w, h, width as usize, height as usize, mirrored);
    let img = GrayImage::from_raw(width as u32, height as u32, unseen.into_iter().map(|v| if v { 255 } else { 0 }).collect())
        .ok_or_else(|| KernelError::internal("Mask buffer mismatch."))?;
    let blob = store_blob(blobs, encode_png_grey(&img)?)?;
    Ok(json!({ "blob": blob, "tag": tag }))
}

fn op_geometry_uv_transfer_mask(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mask", buffers, blobs)?;
    check_image_header(&raw, "The mask")?;
    let (enc, w, h) = pk::hidden_fill::decode_mask_levels(&raw)
        .ok_or_else(|| KernelError::bad_request("'mask' is not a mask picture."))?;
    let old_s = pk::glb_patch::read_surface(&read_bytes_field(args, "old_mesh", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    let new_s = pk::glb_patch::read_surface(&read_bytes_field(args, "new_mesh", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    let out = pk::detail_texel::remap_bake_seen(&enc, w, h, &old_s, &new_s);
    let key = req_str(args, "tag")?;
    let source = pk::hidden_fill::read_png_text(&raw, key);
    let source = source.as_deref().unwrap_or(req_str(args, "default_tag")?);
    let png = pk::hidden_fill::encode_tagged_mask_png(&out, w, h, key, source)
        .map_err(KernelError::internal)?;
    Ok(json!({ "blob": store_blob(blobs, png)? }))
}

fn op_mesh_relayout_uv(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let uv_layout = args.get("uv_layout").and_then(|v| v.as_str()).unwrap_or("xatlas");
    let atlas_px = args.get("atlas_px").and_then(|v| v.as_u64()).unwrap_or(256);
    if !(1..=MAX_ATLAS_PX).contains(&atlas_px) {
        return Err(KernelError::bad_request(format!(
            "atlas_px must be 1 to {MAX_ATLAS_PX}; got {atlas_px}."
        )));
    }
    let atlas_px = atlas_px as usize;
    let stamps = parse_stamps(args, "texel_stamps")?;
    let charts = parse_charts(args, "charts")?;
    let old = opt_arg(args, "old_bake")
        .map(|value| {
            let bytes = read_bytes_value(value, buffers, blobs)?;
            pk::glb_patch::read_surface(&bytes).map_err(KernelError::bad_request)
        })
        .transpose()?;
    let (out, stats) =
        pk::detail_texel::relayout_with_stats(&raw, &stamps, uv_layout, atlas_px, old.as_ref(), &charts)
            .map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob, "stats": stats }))
}

fn op_geometry_surface_vectors(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore, out: &mut Buffers,
) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let surface = match pk::glb_patch::read_surface_vectors(&mesh, req_str(args, "attribute")?) {
        Ok(surface) => surface,
        Err(_) if args["skip_invalid"].as_bool() == Some(true) => return Ok(Value::Null),
        Err(error) => return Err(KernelError::bad_request(error)),
    };
    Ok(json!({
        "positions": position_rows_to_wire(&surface.positions, out)?,
        "vectors": surface.wiggle.as_deref().map(|rows| position_rows_to_wire(rows, out)).transpose()?,
    }))
}

fn position_rows_to_wire(rows: &[[f32; 3]], out: &mut Buffers) -> KernelResult<Value> {
    let bytes = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    NdBuffer::new(NdDtype::Float32, vec![rows.len(), 3], bytes)
        .map(|a| a.into_wire_json(out)).map_err(KernelError::internal)
}

fn tensor_position_rows(
    args: &Value, field: &str, buffers: &mut Buffers, tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Vec<[f32; 3]>> {
    let array = tensor(req_arg(args, field)?, buffers, tensors)?;
    if array.dtype != NdDtype::Float32 || !matches!(array.shape.as_slice(), [_, 3]) {
        return Err(KernelError::bad_request(format!("'{field}' must be float32[N,3].")));
    }
    Ok(array.data.chunks_exact(12).map(|row| {
        std::array::from_fn(|i| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()))
    }).collect())
}

fn op_geometry_nearest_rows(
    args: &Value, buffers: &mut Buffers, tensors: &HashMap<u64, NdView<'_>>, out: &mut Buffers,
) -> KernelResult<Value> {
    let source = tensor_position_rows(args, "source", buffers, tensors)?;
    let samples = tensor_position_rows(args, "samples", buffers, tensors)?;
    if source.is_empty() && !samples.is_empty() {
        return Err(KernelError::bad_request("The nearest-row search needs a source row."));
    }
    let indices = pk::paint_layer::nearest_vertex_indices(&source, &samples);
    let data = indices.iter().flat_map(|&i| (i as i32).to_le_bytes()).collect();
    let array = NdBuffer::new(NdDtype::Int32, vec![indices.len()], data).map_err(KernelError::internal)?;
    Ok(array.into_wire_json(out))
}

fn op_geometry_write_vectors(
    args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore, tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let values = tensor_position_rows(args, "vectors", buffers, tensors)?;
    let out = pk::glb_patch::write_surface_vectors(
        &mesh, req_str(args, "attribute")?, &values, req_bool(args, "unit_interval")?,
    ).map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)? }))
}

fn op_geometry_prune_components(
    args: &Value,
    buffers: &mut Buffers,
    blobs: &mut BlobStore,
    tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let points = tensor_position_rows(args, "points", buffers, tensors)?;
    let radius_fraction = req_f64(args, "radius_fraction")?;
    let weld_fraction = req_f64(args, "weld_fraction")?;
    let coverage = req_f64(args, "coverage")?;
    let scale_floor = req_f64(args, "scale_floor")?;
    let patch_weld = req_f64(args, "patch_weld")?;
    if radius_fraction <= 0.0 || weld_fraction <= 0.0 || scale_floor <= 0.0
        || patch_weld <= 0.0 || !(0.0..=1.0).contains(&coverage)
    {
        return Err(KernelError::bad_request("Distances must be positive and coverage from 0 to 1."));
    }
    let (out, dropped) = pk::sculpt_layer::prune_components_near_points(
        &mesh, &points, radius_fraction, weld_fraction, coverage, scale_floor, patch_weld,
    ).map_err(|error| KernelError::bad_request(error.message))?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "dropped": dropped }))
}

fn op_geometry_prune_triangles(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mask: Vec<_> = read_bytes_field(args, "vertices", buffers, blobs)?.into_iter().map(|value| value != 0).collect();
    let weld = req_f64(args, "weld")?;
    if weld <= 0.0 {
        return Err(KernelError::bad_request("Weld distance must be positive."));
    }
    let (out, dropped) = pk::glb_patch::remove_model_triangles(&mesh, Some(&mask), None, weld)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "dropped": dropped }))
}

fn op_mesh_clear_body(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let base = read_bytes_field(args, "base", buffers, blobs)?;
    let clearance = req_f64(args, "clearance_m")?;
    let smooth = req_u64(args, "smooth_iters")?;
    if !(0.0..=0.1).contains(&clearance) || smooth > 10 {
        return Err(KernelError::bad_request("Clearance must be 0 to 0.1 m and smoothing 0 to 10."));
    }
    let mask: Option<Vec<bool>> = opt_arg(args, "mask").map(|value| {
        serde_json::from_value(value.clone())
            .map_err(|_| KernelError::bad_request("'mask' must contain booleans."))
    }).transpose()?;
    if let Some(mask) = &mask {
        let surface = pk::glb_patch::read_surface(&mesh).map_err(KernelError::bad_request)?;
        if mask.len() != surface.positions.len() {
            return Err(KernelError::bad_request("The selection mask doesn't match this mesh.").with_field("mask"));
        }
    }
    let (out, report) = pk::outfit_ops::clear_base_body_clipping(&mesh, &base, mask.as_deref(), clearance as f32, smooth as usize)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "report": report }))
}

fn window_filter(args: &Value) -> KernelResult<FilterType> {
    match req_str(args, "filter")? {
        "triangle" => Ok(FilterType::Triangle),
        "lanczos3" => Ok(FilterType::Lanczos3),
        _ => Err(KernelError::bad_request("'filter' must be triangle or lanczos3.")),
    }
}

fn op_image_sample_window(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let image = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8();
    let target = req_u64(args, "target")?;
    let res = req_u64(args, "res")?;
    check_output_size("View size", target, target)?;
    check_output_size("Refinement size", res, res)?;
    let (target, res) = (target as u32, res as u32);
    let filter = window_filter(args)?;
    let window = opt_arg(args, "window");
    let control = opt_arg(args, "control");
    let depth = opt_arg(args, "depth").map(|value| {
        let image = decode_image(&read_bytes_value(value, buffers, blobs)?)?;
        Ok::<_, KernelError>(image::imageops::resize(&image.to_luma8(), target, target, FilterType::Nearest))
    }).transpose()?;
    let base = pk::bake3d::upscale_view(&image, target);
    let crop = match (&depth, window) {
        (Some(depth), Some(window)) => {
            let margin = req_u64(window, "margin")?;
            if margin > u64::from(target) {
                return Err(KernelError::bad_request("Crop margin exceeds the view size."));
            }
            pk::bake3d::refine_crop_box(depth, margin as i32)
        }
        _ => None,
    };
    let init = match crop {
        Some(crop) => pk::bake3d::crop_square_rgb_filter(&base, crop, res, res, filter),
        None => image::imageops::resize(&base, res, res, filter),
    };
    let depth_crop = depth.as_ref().map(|depth| match crop {
        Some(crop) => pk::bake3d::crop_square_luma(depth, crop, res, res),
        None => image::imageops::resize(depth, res, res, FilterType::Nearest),
    });
    let noise = match (&depth_crop, window) {
        (Some(depth), Some(window)) => {
            let band = req_f64(window, "hold_band")? as f32;
            let feather = req_f64(window, "hold_feather")? as f32;
            let strength = req_f64(window, "hold_strength")? as f32;
            pk::bake3d::refine_hold_mask(depth, band, feather, strength).map(|mask| {
                gray_mask(res, &mask)
            }).transpose()?
        }
        _ => None,
    };
    let control = if let Some(control) = control {
        let kind = req_str(control, "kind")?;
        let use_depth = req_bool(control, "use_depth_plane")?;
        let read_layout = |key| -> KernelResult<RgbImage> {
            let Some(value) = opt_arg(control, key) else { return Ok(base.clone()); };
            let image = decode_image(&read_bytes_value(value, buffers, blobs)?)?.to_rgb8();
            Ok(image::imageops::resize(&image, target, target, FilterType::Triangle))
        };
        let control = if let Some(depth) = depth_crop.filter(|_| use_depth) {
            DynamicImage::ImageLuma8(depth).to_rgb8()
        } else {
            let position = read_layout("position")?;
            let normal = if req_bool(control, "position_only")? { position.clone() } else { read_layout("normal")? };
            let map = pk::bake3d::generate_cn_map(kind, &normal, &position, depth.as_ref());
            match crop {
                Some(crop) => pk::bake3d::crop_square_rgb_filter(&map, crop, res, res, FilterType::Triangle),
                None => image::imageops::resize(&map, res, res, FilterType::Triangle),
            }
        };
        Some(store_blob(blobs, encode_png_rgb(&control)?)?)
    } else {
        None
    };
    let noise = noise.map(|mask| store_blob(blobs, encode_png_grey(&mask)?)).transpose()?;
    let depth = depth.map(|mask| store_blob(blobs, encode_png_grey(&mask)?)).transpose()?;
    Ok(json!({ "base": store_blob(blobs, encode_png_rgb(&base)?)?, "init": store_blob(blobs, encode_png_rgb(&init)?)?,
        "crop": crop, "noise": noise, "control": control, "depth": depth }))
}

fn gray_mask(res: u32, mask: &[f32]) -> KernelResult<GrayImage> {
    GrayImage::from_raw(res, res, mask.iter().map(|v| (v * 255.0).round() as u8).collect())
        .ok_or_else(|| KernelError::internal("Noise mask dimensions do not match."))
}

fn op_image_composite_window(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let base = decode_image(&read_bytes_field(args, "base", buffers, blobs)?)?.to_rgb8();
    let generated = decode_image(&read_bytes_field(args, "generated", buffers, blobs)?)?.to_rgb8();
    let filter = window_filter(args)?;
    let mut out = if let Some(value) = opt_arg(args, "crop") {
        let crop: (i32, i32, u32) = serde_json::from_value(value.clone())
            .map_err(|_| KernelError::bad_request("'crop' must be [x, y, side]."))?;
        check_output_size("Crop size", u64::from(crop.2), u64::from(crop.2))?;
        if crop.0.unsigned_abs() > base.width() || crop.1.unsigned_abs() > base.height() {
            return Err(KernelError::bad_request("Crop origin is out of range."));
        }
        pk::bake3d::paste_square(&base, &generated, crop)
    } else if generated.dimensions() != base.dimensions() {
        image::imageops::resize(&generated, base.width(), base.height(), filter)
    } else {
        generated
    };
    if let Some(value) = opt_arg(args, "restore_mask") {
        let depth = decode_image(&read_bytes_value(value, buffers, blobs)?)?.to_luma8();
        if depth.dimensions() == base.dimensions() {
            for ((p, old), mask) in out.pixels_mut().zip(base.pixels()).zip(depth.pixels()) {
                if mask[0] == 0 { *p = *old; }
            }
        }
    }
    Ok(json!({ "blob": store_blob(blobs, encode_png_rgb(&out)?)? }))
}

fn op_geometry_sample_scalar_field(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore, out: &mut Buffers,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let resolution = req_u64(args, "resolution")?;
    let padding = req_f64(args, "padding")?;
    if !(32..=256).contains(&resolution) || !(0.0..=0.2).contains(&padding) {
        return Err(KernelError::bad_request("Grid size must be 32 to 256 and shell thickness 0 to 0.2 m."));
    }
    let res = resolution as usize;
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let (grid, bounds, matrix, info) = pk::outfit_ops::mesh_to_sdf_grid(&mesh.positions, &mesh.indices, res, padding as f32)
        .map_err(KernelError::bad_request)?;
    let bytes = grid.iter().flat_map(|v| v.to_le_bytes()).collect();
    let grid = NdBuffer::new(NdDtype::Float32, vec![res, res, res], bytes)
        .map_err(KernelError::internal)?.into_wire_json(out);
    Ok(json!({ "grid": grid, "bounds": bounds, "matrix": matrix, "info": info }))
}

fn op_geometry_extract_scalar_field(
    args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore, tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let res = req_u64(args, "resolution")?;
    if !(32..=256).contains(&res) {
        return Err(KernelError::bad_request("Grid size must be 32 to 256."));
    }
    let res = res as usize;
    let field = tensor(req_arg(args, "field")?, buffers, tensors)?;
    if field.dtype != NdDtype::Float32 || field.data.len() != 4 * res.pow(3) {
        return Err(KernelError::bad_request("Invalid float32 scalar field size."));
    }
    let field = field.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    let regions: Vec<pk::knife3d::KnifeCutRaw> = serde_json::from_value(req_arg(args, "regions")?.clone())
        .map_err(|e| KernelError::bad_request(format!("Invalid region: {e}")))?;
    let (mesh, carved) = pk::outfit_ops::carve_sdf_grid_and_extract(
        &field, res, req_f64(args, "bounds")? as f32, &regions,
    ).map_err(KernelError::bad_request)?;
    Ok(json!({ "mesh": store_blob(blobs, mesh)?, "carved": carved }))
}

fn read_regions(args: &Value) -> KernelResult<Vec<pk::knife3d::KnifeCut>> {
    serde_json::from_value(req_arg(args, "regions")?.clone())
        .map_err(|e| KernelError::bad_request(format!("Invalid knife cut: {e}")))
}

fn op_geometry_prepare_regions(args: &Value) -> KernelResult<Value> {
    let regions = read_regions(args)?;
    let regions = match opt_arg(args, "transform") {
        Some(value) => pk::knife3d::transform_cuts(&regions, &parse_mat16(value)?),
        None => regions,
    };
    let text = serde_json::to_string(&regions).map_err(|e| KernelError::internal(e.to_string()))?;
    Ok(json!({ "items": regions, "text": text }))
}

fn op_geometry_regions_to_local(args: &Value) -> KernelResult<Value> {
    let regions = read_regions(args)?;
    let raw = pk::knife3d::cuts_to_raw(&regions, &parse_mat16(req_arg(args, "matrix")?)?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "regions": raw }))
}

fn op_geometry_region_components(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let surface = pk::glb_patch::read_surface(&mesh).map_err(KernelError::bad_request)?;
    let separated = read_regions(args)?.iter().map(|region| {
        pk::knife3d::cut_is_separated(&surface.positions, &surface.faces, region)
    }).collect::<Vec<_>>();
    Ok(json!({ "separated": separated }))
}

fn op_mesh_surface_matches(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let old = pk::glb_patch::read_surface(&read_bytes_field(args, "source", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    let new = pk::glb_patch::read_surface(&read_bytes_field(args, "target", buffers, blobs)?)
        .map_err(KernelError::bad_request)?;
    let fraction = need_f64(args, "fraction")?;
    if !(0.0..=1.0).contains(&fraction) {
        return Err(KernelError::bad_request("The matching fraction must be between 0 and 1."));
    }
    let matches = !new.faces.is_empty() && old.faces.len() == new.faces.len()
        && (pk::detail_texel::match_faces(&old, &new).iter().filter(|face| face[0] >= 0).count() as f64
            / new.faces.len() as f64) >= fraction;
    Ok(json!({ "matches": matches }))
}

fn op_mesh_remap_bake(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let old_bake = read_bytes_field(args, "old_bake", buffers, blobs)?;
    let new_mesh = read_bytes_field(args, "new_mesh", buffers, blobs)?;
    let (out, _) = pk::detail_texel::remap_raw_bake_glb(&old_bake, &new_mesh)
        .map_err(KernelError::bad_request)?;
    let blob = store_blob(blobs, out)?;
    Ok(json!({ "blob": blob }))
}









fn op_geometry_capture_displacement(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore, out: &mut Buffers,
) -> KernelResult<Value> {
    let before = read_bytes_field(args, "before", buffers, blobs)?;
    let after = read_bytes_field(args, "after", buffers, blobs)?;
    let old_npz = nullable_bytes(args, "reference", buffers, blobs)?;
    let updated = pk::glb_io::read_glb_bytes(&after).map_err(KernelError::bad_request)?;
    let source = pk::glb_patch::read_surface(&before).map_err(KernelError::bad_request)?;
    if source.positions.len() != updated.positions.len() {
        return Ok(json!({ "mismatch": true }));
    }
    let previous = old_npz.as_deref().and_then(pk::sculpt_layer::decode_sculpt);
    let base = pk::sculpt_layer::base_for(previous.as_ref(), &source.positions);
    let result = pk::sculpt_layer::make_layer(&base, &updated.positions, Some(&source.faces))
        .map_err(KernelError::bad_request)?;
    let Some(layer) = result else { return Ok(json!({})); };
    Ok(json!({
        "pos": position_rows_to_wire(&layer.pos, out)?,
        "disp": position_rows_to_wire(&layer.disp, out)?,
        "nrm": position_rows_to_wire(&layer.nrm, out)?,
    }))
}

fn edit_vectors(raw: &[u8], field: &str, clamp: bool) -> KernelResult<Vec<[f32; 3]>> {
    if raw.is_empty() || raw.len() % 12 != 0 {
        return Err(KernelError::bad_request(format!(
            "Invalid {field}: expected float32[N,3] (a multiple of 12 bytes)."
        )).with_field(field));
    }
    raw.chunks_exact(12).map(|chunk| {
        let row = std::array::from_fn(|i| f32::from_le_bytes(chunk[4*i..4*i+4].try_into().unwrap()));
        if row.iter().any(|v| !v.is_finite()) {
            return Err(KernelError::bad_request(format!("Invalid {field}: values must be finite.")).with_field(field));
        }
        Ok(if clamp { row.map(|v| v.clamp(0.0, 1.0)) } else { row })
    }).collect()
}

fn op_mesh_edit(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let read = |field| opt_arg(args, field).map(|v| read_bytes_value(v, buffers, blobs)).transpose();
    let png = read("texture")?;
    let positions = read("positions")?.map(|raw| edit_vectors(&raw, "positions_b64", false)).transpose()?;
    let wiggle = read("wiggle")?.map(|raw| edit_vectors(&raw, "wiggle_b64", true)).transpose()?;
    if let Some(source) = read("match_surface")? {
        let source = pk::glb_patch::read_surface(&source).map_err(KernelError::bad_request)?;
        let target = pk::glb_patch::read_surface(&mesh).map_err(KernelError::bad_request)?;
        if source.positions.len() != target.positions.len() || source.faces != target.faces {
            return Ok(json!({ "blob": null }));
        }
    }
    let result = if let Some(sampler) = opt_arg(args, "texture_sampler") {
        let sampler = sampler.as_str().ok_or_else(|| KernelError::bad_request("'texture_sampler' must be a string."))?;
        let png = png.as_deref().ok_or_else(|| KernelError::bad_request("'texture_sampler' requires a texture."))?;
        if positions.is_some() || wiggle.is_some() {
            return Err(KernelError::bad_request("Sampler edits require a texture-only edit."));
        }
        patch_sampled_texture(args, buffers, blobs, &mesh, png, sampler)?
    } else {
        pk::glb_patch::apply_model_edits(&mesh, png.as_deref(), positions.as_deref(), wiggle.as_deref())
            .map_err(KernelError::bad_request)?
    };
    Ok(json!({ "blob": store_blob(blobs, result)? }))
}

fn op_image_prepare_alpha(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let data = read_bytes_field(args, "image", buffers, blobs)?;
    let mut image = decode_image(&data).map_err(|e| e.with_field("texture_png_b64"))?.to_rgba8();
    let cutoff = u8::try_from(req_u64(args, "alpha_cutoff")?)
        .map_err(|_| KernelError::bad_request("'alpha_cutoff' must be a byte."))?;
    let transparent = image.pixels().any(|p| p[3] < cutoff);
    let strict = req_bool(args, "strict_fill")?;
    let fill = if let Some(value) = opt_arg(args, "fill").filter(|_| transparent || strict) {
        let raw = read_bytes_value(value, buffers, blobs)?;
        match decode_image(&raw) {
            Ok(fill) => Some(fill),
            Err(error) if strict => return Err(error),
            Err(_) => None,
        }
    } else {
        None
    };
    let dims = fill.as_ref().map(GenericImageView::dimensions);
    let fill = fill.filter(|_| transparent)
        .map(|im| im.resize_exact(image.width(), image.height(), FilterType::Triangle).to_rgb8());
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        if transparent {
            if pixel[3] < cutoff {
                if let Some(fill) = &fill {
                    pixel.0[..3].copy_from_slice(&fill.get_pixel(x, y).0);
                }
                pixel[3] = 0;
            } else { pixel[3] = 255; }
        } else {
            let a = pixel[3] as u32;
            for c in &mut pixel.0[..3] {
                *c = ((*c as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
            }
            pixel[3] = 255;
        }
    }
    let image = if transparent { DynamicImage::ImageRgba8(image) } else {
        DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(image).to_rgb8())
    };
    Ok(json!({
        "blob": store_blob(blobs, encode_png_dynamic(&image)?)?, "width": image.width(), "height": image.height(),
        "fill_width": dims.map(|(w, _)| w), "fill_height": dims.map(|(_, h)| h),
    }))
}

fn op_geometry_compare_texture(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let image = decode_image(&read_bytes_field(args, "texture", buffers, blobs)?)?;
    let base = decode_image(&read_bytes_field(args, "base", buffers, blobs)?)?.to_rgb8();
    if base.dimensions() != image.dimensions() {
        return Err(KernelError::bad_request("The two textures must be the same size."));
    }
    let previous = opt_arg(args, "previous").map(|v| read_bytes_value(v, buffers, blobs)).transpose()?;
    let previous = previous.as_deref().and_then(pk::paint_layer::layer_from_npz_bytes);
    let surface = pk::glb_patch::read_surface(&mesh).map_err(KernelError::bad_request)?;
    let samples = pk::paint_layer::extract_layer(&image, &base, &surface, previous.as_ref());
    let bytes = pk::paint_layer::layer_to_npz_bytes(&samples).map_err(|e| KernelError::internal(e.message))?;
    Ok(json!({ "blob": store_blob(blobs, bytes)? }))
}

fn op_mesh_layers_follow(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let before = read_bytes_field(args, "before", buffers, blobs)?;
    let after = read_bytes_field(args, "after", buffers, blobs)?;
    let old = pk::glb_patch::read_surface(&before).map_err(KernelError::bad_request)?;
    let new = pk::glb_patch::read_surface(&after).map_err(KernelError::bad_request)?;
    if old.positions.len() != new.positions.len() || old.faces != new.faces {
        return Err(KernelError::bad_request("The edit must keep the original vertex and triangle layout."));
    }
    let layers: Vec<_> = ["paint", "parts", "fixes"].iter().map(|key| {
        opt_arg(args, key).map(|v| read_bytes_value(v, buffers, blobs).map(|bytes| (*key, bytes))).transpose()
    }).collect::<KernelResult<Vec<_>>>()?;
    let mut out = Map::new();
    for (key, bytes) in layers.into_iter().flatten() {
        let moved = match key {
            "paint" => {
                let paint = pk::paint_layer::layer_from_npz_bytes(&bytes)
                    .ok_or_else(|| KernelError::bad_request("The saved paint layer is damaged."))?;
                let paint = pk::paint_layer::follow_positions(&paint, &old, &new.positions).map_err(KernelError::bad_request)?;
                Some(pk::paint_layer::layer_to_npz_bytes(&paint).map_err(|e| KernelError::internal(e.message))?)
            }
            "parts" => pk::parts3d::follow_mesh_edit_bytes(&bytes, &before, &new.positions)
                .map_err(|e| KernelError::bad_request(e.message))?,
            _ => {
                let positions: Vec<_> = new.positions.iter().map(|row| row.map(f64::from)).collect();
                ra::fixes_follow(&bytes, &positions).map_err(KernelError::bad_request)?
            }
        };
        if let Some(bytes) = moved { out.insert(key.into(), store_blob(blobs, bytes)?); }
    }
    Ok(Value::Object(out))
}

fn visibility_estimate_blob(vis: &pk::hidden_fill::VisibilityMask, blobs: &mut BlobStore) -> KernelResult<Value> {
    if !vis.estimated {
        return Ok(Value::Null);
    }
    let png = pk::hidden_fill::encode_mask_png(&vis.mask, vis.width, vis.height, &vis.source)
        .map_err(KernelError::internal)?;
    store_blob(blobs, png)
}

fn op_mesh_sort_json_keys(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let bytes = read_bytes_field(args, "mesh", buffers, blobs)?;
    let mut mesh = pk::glb_patch::ModelDoc::from_bytes(&bytes).map_err(KernelError::bad_request)?;
    mesh.gltf.sort_all_objects();
    let output = mesh.into_bytes().map_err(KernelError::internal)?;
    Ok(json!({ "blob": store_blob(blobs, output)? }))
}

fn op_palette_normalize_recipe(args: &Value) -> KernelResult<Value> {
    Ok(pk::palette_tuner::normalize_recipe(Some(req_arg(args, "recipe")?)))
}

fn op_mesh_hidden_mask(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let w = req_u64(args, "w")?;
    let h = req_u64(args, "h")?;
    let (w, h) = if w > 0 && h > 0 {
        (w.min(8192) as usize, h.min(8192) as usize)
    } else {
        let texture = pk::glb_patch::read_base_texture_png(&mesh)
            .ok().flatten().ok_or_else(|| KernelError::not_found("This mesh has no texture yet."))?;
        let image = decode_image(&texture).map_err(|_| KernelError::not_found("This mesh has no texture yet."))?;
        (image.width().clamp(1, 8192) as usize, image.height().clamp(1, 8192) as usize)
    };
    let surface = pk::glb_patch::read_surface(&mesh).map_err(KernelError::not_found)?;
    if !pk::hidden_fill::has_atlas(&surface) {
        return Err(KernelError::not_found("This mesh has no UV atlas."));
    }
    let saved = opt_arg(args, "seen").map(|v| read_bytes_value(v, buffers, blobs)).transpose()?;
    let vis = pk::hidden_fill::resolve_mask(&surface, saved.as_deref(), req_bool(args, "estimate")?)
        .map_err(KernelError::not_found)?;
    let estimate = visibility_estimate_blob(&vis, blobs)?;
    let hidden = pk::hidden_fill::resample_unseen(&vis.mask, vis.width, vis.height, w, h, req_bool(args, "mirrored")?);
    let count = hidden.iter().filter(|&&pixel| pixel).count();
    let gray = GrayImage::from_raw(w as u32, h as u32, hidden.into_iter().map(|pixel| if pixel { 255 } else { 0 }).collect())
        .ok_or_else(|| KernelError::internal("Invalid hidden-area mask dimensions."))?;
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageLuma8(gray).write_to(&mut png, ImageFormat::Png)
        .map_err(|e| KernelError::internal(e.to_string()))?;
    Ok(json!({ "mask": store_blob(blobs, png.into_inner())?, "estimate": estimate, "count": count, "source": vis.source }))
}

fn op_mesh_fill_knife_caps(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let seen = read_bytes_field(args, "seen", buffers, blobs)?;
    let cuts = req_array(args, "cuts")?;
    match pk::knife_caps::fill_knife_caps(&mesh, &seen, cuts).map_err(KernelError::bad_request)? {
        Some(bytes) => Ok(json!({ "blob": store_blob(blobs, bytes)? })),
        None => Ok(json!({ "blob": null })),
    }
}

fn op_mesh_hidden_texture(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let surface = pk::glb_patch::read_surface(&mesh).map_err(KernelError::bad_request)?;
    if !pk::hidden_fill::has_atlas(&surface) {
        return Err(KernelError::not_found("This mesh has no UV atlas."));
    }
    let texture = pk::glb_patch::read_base_texture_png(&mesh).map_err(KernelError::bad_request)?
        .ok_or_else(|| KernelError::not_found("This mesh has no texture yet."))?;
    let mut texture = decode_image(&texture)?.to_rgba8();
    let saved = opt_arg(args, "seen").map(|v| read_bytes_value(v, buffers, blobs)).transpose()?;
    let vis = pk::hidden_fill::resolve_mask(&surface, saved.as_deref(), true).map_err(KernelError::not_found)?;
    let estimate = visibility_estimate_blob(&vis, blobs)?;
    let (w, h) = (texture.width() as usize, texture.height() as usize);
    let hidden = pk::hidden_fill::resample_unseen(&vis.mask, vis.width, vis.height, w, h, req_bool(args, "mirrored")?);
    let color = parse_palette_arg(&json!([req_arg(args, "color")?]))?[0];
    let mut count = 0;
    for (pixel, hidden) in texture.pixels_mut().zip(hidden) {
        if hidden {
            pixel.0 = [color[0], color[1], color[2], 255];
            count += 1;
        }
    }
    Ok(json!({ "texture": store_blob(blobs, encode_png_rgba(&texture)?)?,
        "estimate": estimate, "count": count, "source": vis.source }))
}

fn op_geometry_sample_displacement(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore, out: &mut Buffers,
) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let layer_npz = read_bytes_field(args, "reference", buffers, blobs)?;
    let Some(mut layer) = pk::sculpt_layer::decode_sculpt(&layer_npz) else { return Ok(json!({})); };
    let surface = pk::glb_patch::read_surface(&raw).map_err(KernelError::bad_request)?;
    if surface.positions.is_empty() {
        return Ok(json!({}));
    }
    layer.cur_disp = pk::sculpt_layer::transfer(&layer, &surface.positions, Some(&surface.faces));
    layer.cur_base = surface.positions;
    Ok(json!({
        "changed": pk::sculpt_layer::has_sculpt(Some(&layer), true),
        "pos": position_rows_to_wire(&layer.pos, out)?,
        "disp": position_rows_to_wire(&layer.disp, out)?,
        "nrm": position_rows_to_wire(&layer.nrm, out)?,
        "cur_base": position_rows_to_wire(&layer.cur_base, out)?,
        "cur_disp": position_rows_to_wire(&layer.cur_disp, out)?,
    }))
}

fn op_geometry_project_texture(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let image = DynamicImage::ImageRgb8(decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8());
    let samples = opt_arg(args, "samples").map(|value| read_bytes_value(value, buffers, blobs)).transpose()?;
    let layer = samples.as_deref().and_then(pk::paint_layer::layer_from_npz_bytes);
    let surface = pk::glb_patch::read_surface(&raw).map_err(KernelError::bad_request)?;
    let Some(layer) = layer.filter(|layer| pk::paint_layer::paint_count(Some(layer)) > 0) else {
        return Ok(json!({ "blob": null }));
    };
    let (output, _) = pk::paint_layer::apply_layer(&image, &surface, &layer);
    Ok(json!({ "blob": store_blob(blobs, encode_png_dynamic(&output)?)? }))
}

fn op_geometry_project_selection(
    args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore, tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let res = req_u64(args, "resolution")?;
    if !(1..=2048).contains(&res) {
        return Err(KernelError::bad_request("The view must be square and at most 2048 pixels wide."));
    }
    let res = res as usize;
    let cams = expression_cameras(args, buffers, blobs)?;
    let mask = tensor(req_arg(args, "atlas")?, buffers, tensors)?;
    let [height, width] = mask.shape.as_slice() else {
        return Err(KernelError::bad_request("'mask_atlas' must be a two-dimensional float32 array."));
    };
    if mask.dtype != NdDtype::Float32 {
        return Err(KernelError::bad_request("'mask_atlas' must contain float32 values."));
    }
    check_output_size("Atlas mask size", *width as u64, *height as u64)?;
    let values = mask.data.chunks_exact(4).map(|row| f32::from_le_bytes(row.try_into().unwrap())).collect::<Vec<_>>();
    let mesh = pk::glb_io::read_glb_bytes(&mesh).map_err(KernelError::bad_request)?;
    let frame = pk::expressions::expression_frame(&mesh.positions, cams.as_ref());
    let front = pk::expressions::expression_front(&mesh, frame, res).map_err(KernelError::bad_request)?;
    let values = pk::expressions::atlas_to_view(&values, *width, *height, &front.uv, &front.vis, res);
    let (mut x0, mut y0, mut x1, mut y1) = (res, res, 0, 0);
    for (p, &v) in values.iter().enumerate() {
        if v > 0.5 {
            let (x, y) = (p % res, p / res);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    if x0 == res {
        return Ok(json!({ "bounds": null }));
    }
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(json!({ "bounds": [x0,y0,x1,y1], "mask": store_blob(blobs, data)? }))
}

fn op_image_render_selection(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let image = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8();
    let res = expression_size(&image)?;
    let [x0,y0,x1,y1]: [usize;4] = serde_json::from_value(req_arg(args, "box")?.clone())
        .map_err(|_| KernelError::bad_request("'box' must be a square within the view."))?;
    if !(x0 < x1 && y0 < y1 && x1 <= res && y1 <= res && x1-x0 == y1-y0) {
        return Err(KernelError::bad_request("'box' must be a square within the view."));
    }
    let g = req_u64(args, "output_side")?;
    if !(1..=2048).contains(&g) {
        return Err(KernelError::bad_request("The resulting view must be at most 2048 pixels wide."));
    }
    let g = g as usize;
    let mask = read_bytes_field(args, "mask", buffers, blobs)?;
    if mask.len() != res * res * 4 {
        return Err(KernelError::bad_request("The mask doesn't match the view."));
    }
    let mut crop = Vec::with_capacity((x1-x0)*(y1-y0));
    for y in y0..y1 {
        crop.extend(mask[4*(y*res+x0)..4*(y*res+x1)].chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap())));
    }
    let noise = pk::expressions::noise_mask_for(&crop, x1-x0, g);
    let grey = pk::expressions::noise_mask_gray(&noise, g);
    let init = pk::expressions::expression_init(&pk::expressions::crop_rgb(&image,[x0,y0,x1,y1]), g);
    Ok(json!({ "init": store_blob(blobs, encode_png_rgb(&init)?)?,
        "noise_mask_png": store_blob(blobs, encode_png_grey(&grey)?)?,
        "noise_mask": store_blob(blobs, noise.iter().flat_map(|v| v.to_le_bytes()).collect())? }))
}

fn expression_size(image: &RgbImage) -> KernelResult<usize> {
    let (w, h) = image.dimensions();
    if w != h || !(1..=2048).contains(&w) {
        return Err(KernelError::bad_request("The view must be square and at most 2048 pixels wide."));
    }
    Ok(w as usize)
}

fn expression_cameras(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Option<pk::bake3d::SavedCameras>> {
    let Some(value) = opt_arg(args, "cameras") else { return Ok(None); };
    let json = read_bytes_value(value, buffers, blobs)?;
    Ok(serde_json::from_slice(&json).ok())
}

fn op_mesh_expr_project(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let cams = expression_cameras(args, buffers, blobs)?;
    let views: Vec<_> = read_image_list(args, "views", buffers, blobs)?
        .into_iter().map(|view| view.to_rgb8()).collect();
    let front_view = views.first().ok_or_else(|| KernelError::bad_request("views is empty: the front view comes first"))?;
    let res = expression_size(front_view)?;
    if views.iter().any(|view| view.dimensions() != front_view.dimensions()) {
        return Err(KernelError::bad_request("All views must have the same dimensions."));
    }
    let bx: [usize; 4] = serde_json::from_value(req_arg(args, "box")?.clone())
        .map_err(|_| KernelError::bad_request("'box' must be a square within the view."))?;
    let [x0, y0, x1, y1] = bx;
    if !(x0 < x1 && y0 < y1 && x1 <= res && y1 <= res && x1 - x0 == y1 - y0) {
        return Err(KernelError::bad_request(format!("box {bx:?} isn't a square inside the {res}x{res} front view")));
    }
    let g = pk::expressions::gen_size_for(x1 - x0);
    let noise = read_bytes_field(args, "noise_mask", buffers, blobs)?;
    if noise.len() != g * g * 4 {
        return Err(KernelError::bad_request("The noise mask doesn't match the generated view."));
    }
    let mask: Vec<f32> = noise.chunks_exact(4)
        .map(|row| f32::from_le_bytes(row.try_into().unwrap())).collect();
    if mask.iter().any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) {
        return Err(KernelError::bad_request("Noise mask values must be between 0 and 1."));
    }
    let generated = decode_image(&read_bytes_field(args, "generated", buffers, blobs)?)?.to_rgb8();
    if generated.dimensions() != (g as u32, g as u32) {
        return Err(KernelError::bad_request(format!(
            "generated must be {g}x{g} (the noise mask's size), got {}x{}", generated.width(), generated.height()
        )));
    }
    let size = req_u64(args, "raw_size")?;
    if !(1..=MAX_ATLAS_PX).contains(&size) {
        return Err(KernelError::bad_request("The atlas size is out of range."));
    }
    let mesh = pk::glb_io::read_glb_bytes(&raw).map_err(KernelError::bad_request)?;
    let frame = pk::expressions::expression_frame(&mesh.positions, cams.as_ref());
    let front = pk::expressions::expression_front(&mesh, frame, res).map_err(KernelError::bad_request)?;
    let init = pk::expressions::expression_init(&pk::expressions::crop_rgb(front_view, bx), g);
    let result = pk::expressions::expression_project(&front, &mesh, &views,
        &pk::expressions::expression_angles(cams.as_ref()), req_bool(args, "object_kind")?,
        size as usize, &init, &generated, &mask, g, bx).map_err(KernelError::bad_request)?;
    let (delta, _) = pk::expressions::delta_npz_bytes(size as usize, &result.delta, &result.region)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "delta_npz": store_blob(blobs, delta)? }))
}

fn op_image_apply_offsets(
    args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore, tensors: &HashMap<u64, NdView<'_>>,
) -> KernelResult<Value> {
    let mut image = decode_image(&read_bytes_field(args, "image", buffers, blobs)?)?.to_rgb8();
    let size = req_u64(args, "size")?;
    let (w, h) = image.dimensions();
    if (u64::from(w), u64::from(h)) != (size, size) {
        return Err(KernelError::bad_request(format!("raw atlas is {w}x{h}, the variant was made on {size}x{size}")));
    }
    let indices = tensor(req_arg(args, "indices")?, buffers, tensors)?;
    let offsets = tensor(req_arg(args, "offsets")?, buffers, tensors)?;
    if indices.dtype != NdDtype::Int32 {
        return Err(KernelError::bad_request("Color offset indices must be int32."));
    }
    let item_size = match offsets.dtype {
        NdDtype::Int16 => 2,
        NdDtype::Int32 => 4,
        _ => return Err(KernelError::bad_request("Color offsets must be signed 16- or 32-bit integers.")),
    };
    let indices = indices.data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()));
    let offsets = offsets.data.chunks_exact(3 * item_size).map(|row| {
        std::array::from_fn(|i| {
            let c = &row[i * item_size..(i + 1) * item_size];
            if item_size == 4 { i32::from_le_bytes(c.try_into().unwrap()) as i16 } else { i16::from_le_bytes(c.try_into().unwrap()) }
        })
    });
    pk::expressions::offset_rgb_rows(&mut image, indices, offsets);
    Ok(json!({ "blob": store_blob(blobs, encode_png_rgb(&image)?)? }))
}

fn op_image_changed_pixels(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let base = decode_image(&read_bytes_field(args, "base", buffers, blobs)?)?.to_rgb8();
    let edited = decode_image(&read_bytes_field(args, "edited", buffers, blobs)?)?.to_rgb8();
    let size = req_u64(args, "size")?;
    if !(1..=MAX_ATLAS_PX).contains(&size) {
        return Err(KernelError::bad_request("The atlas size is out of range."));
    }
    let out = pk::expressions::changed_pixels(&base, &edited, size as usize,
        req_str(args, "downscale")?, req_f64(args, "threshold")? as f32);
    Ok(json!({ "blob": store_blob(blobs, encode_png_rgba(&out)?)? }))
}

fn op_mesh_mv_guides(
    args: &Value,
    buffers: &[Vec<u8>],
    blobs: &mut BlobStore,
) -> KernelResult<Value> {
    let pos_arr = args
        .get("pos_images")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("mesh_mv_guides requires 'pos_images'."))?;
    let nrm_arr = args
        .get("nrm_images")
        .and_then(|v| v.as_array())
        .ok_or_else(|| KernelError::bad_request("mesh_mv_guides requires 'nrm_images'."))?;
    let res = args.get("res").and_then(|v| v.as_u64()).unwrap_or(512).clamp(64, 1024) as usize;
    let mut pos_owned = Vec::with_capacity(pos_arr.len());
    for v in pos_arr {
        pos_owned.push(read_bytes_value(v, buffers, blobs)?);
    }
    let mut nrm_owned = Vec::with_capacity(nrm_arr.len());
    for v in nrm_arr {
        nrm_owned.push(read_bytes_value(v, buffers, blobs)?);
    }
    let pos_slices: Vec<&[u8]> = pos_owned.iter().map(Vec::as_slice).collect();
    let nrm_slices: Vec<&[u8]> = nrm_owned.iter().map(Vec::as_slice).collect();
    let layouts = pk::mvpaint::load_layouts_bytes(&pos_slices, &nrm_slices)
        .map_err(|e| KernelError::bad_request(e.to_string()))?;
    let m25 = pk::mvpaint::m25_prepare(&layouts);
    let geom = pk::mvpaint::m25_resample(&m25, res);
    let guides = pk::mvpaint::render_guides_v9(&geom);
    let mut out_blobs = Vec::with_capacity(guides.len());
    for raw_rgb in guides {
        let im = RgbImage::from_raw(res as u32, res as u32, raw_rgb)
            .ok_or_else(|| KernelError::internal("Guide image buffer mismatch."))?;
        out_blobs.push(store_blob(blobs, encode_png_rgb(&im)?)?);
    }
    Ok(json!({ "guides": out_blobs }))
}

// -------------------------------------------------------------------------------------------------
// Rigs, weight fixes, clips, parts and icons (`polysprite_kernels::rig_api`). Every argument is
// required: the calling plugin passes its values (`null` where an argument may be absent).

use pk::rig_api as ra;

fn need<'a>(args: &'a Value, key: &str) -> KernelResult<&'a Value> {
    args.get(key)
        .ok_or_else(|| KernelError::bad_request(format!("Missing required field '{key}'.")))
}

fn need_str<'a>(args: &'a Value, key: &str) -> KernelResult<&'a str> {
    need(args, key)?
        .as_str()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a string.")))
}

fn need_f64(args: &Value, key: &str) -> KernelResult<f64> {
    need(args, key)?
        .as_f64()
        .filter(|f| f.is_finite())
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a finite number.")))
}

fn need_bool(args: &Value, key: &str) -> KernelResult<bool> {
    need(args, key)?
        .as_bool()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be true or false.")))
}

fn need_usize(args: &Value, key: &str) -> KernelResult<usize> {
    need(args, key)?
        .as_u64()
        .map(|u| u as usize)
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a whole number.")))
}

/// A required argument that may be `null`.
fn nullable<'a>(args: &'a Value, key: &str) -> KernelResult<Option<&'a Value>> {
    Ok(Some(need(args, key)?).filter(|v| !v.is_null()))
}

fn nullable_bytes(args: &Value, key: &str, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Option<Vec<u8>>> {
    nullable(args, key)?.map(|v| read_bytes_value(v, buffers, blobs)).transpose()
}

fn str_list(v: &Value, key: &str) -> KernelResult<Vec<String>> {
    v.as_array()
        .and_then(|a| a.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<Vec<_>>>())
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a list of strings.")))
}

fn nullable_str_list(args: &Value, key: &str) -> KernelResult<Option<Vec<String>>> {
    nullable(args, key)?.map(|v| str_list(v, key)).transpose()
}

fn nullable_bool(args: &Value, key: &str) -> KernelResult<Option<bool>> {
    nullable(args, key)?
        .map(|v| v.as_bool().ok_or_else(|| KernelError::bad_request(format!("'{key}' must be true, false or null."))))
        .transpose()
}

/// A 4x4 matrix as four rows of four finite numbers.
/// Named files [{id, data}] as (id, bytes).
fn named_files(v: &Value, key: &str, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Vec<(String, Vec<u8>)>> {
    let arr = v
        .as_array()
        .ok_or_else(|| KernelError::bad_request(format!("'{key}' must be a list of {{id, data}}.")))?;
    arr.iter()
        .map(|item| {
            let id = need_str(item, "id")?.to_string();
            Ok((id, read_bytes_field(item, "data", buffers, blobs)?))
        })
        .collect()
}

fn refused((status, message): ra::Refusal) -> KernelError {
    match status {
        404 => KernelError::not_found(message),
        409 => KernelError::stale(message),
        500 => KernelError::internal(message),
        _ => KernelError::bad_request(message),
    }
}

fn op_mesh_render_icons(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let asked: Vec<u64> = need(args, "sizes")?
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    if asked.is_empty() || asked.len() > MAX_ICON_SIZES || asked.iter().any(|&u| u == 0 || u > MAX_ICON_SIDE) {
        return Err(KernelError::bad_request(format!(
            "Icon sizes must be 1 to {MAX_ICON_SIZES} sizes of 1 to {MAX_ICON_SIDE} pixels."
        )));
    }
    let sizes: Vec<u32> = asked.into_iter().map(|u| u as u32).collect();
    let palette = nullable(args, "palette")?.map(parse_palette_arg).transpose()?;
    let rendered = ra::icons(
        &raw,
        &sizes,
        need_f64(args, "yaw_deg")?,
        need_f64(args, "pitch_deg")?,
        need_str(args, "shading")?,
        palette.as_deref(),
        need_str(args, "outline")?,
        need_str(args, "outline_color")?,
        need_f64(args, "outline_darken")? as f32,
        need_str(args, "outline_hex")?,
        args["frame_turn"].as_bool().unwrap_or(false),
    )
    .map_err(KernelError::bad_request)?;
    let mut map = Map::new();
    for (sz, img) in rendered {
        let png = encode_png_rgba(&img)?;
        map.insert(sz.to_string(), store_blob(blobs, png)?);
    }
    Ok(json!({ "icons": map }))
}

fn op_mesh_rig_prepare(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let out = ra::prepare(&raw).map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)? }))
}

fn op_geometry_scene_arrays(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    if args["count_only"].as_bool() == Some(true) {
        let vertex_count = ra::vertex_count(&raw).map_err(KernelError::bad_request)?;
        return Ok(json!({ "vertex_count": vertex_count }));
    }
    let scene = pk::rig3d::scene_geometry(&raw).map_err(KernelError::bad_request)?;
    let positions = store_blob(blobs, scene.positions.iter().flatten().flat_map(|f| f.to_le_bytes()).collect())?;
    let vertex_count = scene.positions.len();
    if args["positions_only"].as_bool() == Some(true) {
        return Ok(json!({ "positions": positions, "vertex_count": vertex_count }));
    }
    let triangles = store_blob(blobs, scene.triangles.iter().flatten().flat_map(|i| (*i as u32).to_le_bytes()).collect())?;
    let mut layout = Vec::with_capacity(scene.primitive_layout.len() * (std::mem::size_of::<usize>() + 8));
    for (count, mode) in scene.primitive_layout {
        layout.extend_from_slice(&count.to_le_bytes());
        layout.extend_from_slice(&mode.to_le_bytes());
    }
    Ok(json!({
        "positions": positions, "vertex_count": vertex_count, "triangles": triangles,
        "triangle_count": scene.triangles.len(), "primitive_layout": store_blob(blobs, layout)?,
    }))
}

fn op_mesh_rig_read(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    ra::skeleton(&raw, need_bool(args, "weights")?).map_err(KernelError::bad_request)
}

fn op_geometry_read_binding(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let binding = ra::read_binding(&mesh).map_err(KernelError::bad_request)?;
    let indices = store_blob(blobs, binding.joints.iter().flatten().flat_map(|i| i.to_le_bytes()).collect())?;
    let weights = store_blob(blobs, binding.weights.iter().flatten().flat_map(|w| w.to_le_bytes()).collect())?;
    Ok(json!({ "bones": binding.bones, "parents": binding.parents, "joint_positions": binding.joint_positions,
               "indices": indices, "weights": weights }))
}

fn op_geometry_bind_skeleton(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let indices = read_bytes_field(args, "indices", buffers, blobs)?;
    let weights = read_bytes_field(args, "weights", buffers, blobs)?;
    if indices.len() % 8 != 0 || weights.len() % 16 != 0 || indices.len() / 8 != weights.len() / 16 {
        return Err(KernelError::bad_request("Invalid binding row lengths."));
    }
    let binding = pk::rig3d::RigBinding {
        bones: str_list(need(args, "bones")?, "bones")?,
        parents: serde_json::from_value(need(args, "parents")?.clone())
            .map_err(|e| KernelError::bad_request(format!("parents: {e}")))?,
        joint_positions: serde_json::from_value(need(args, "joint_positions")?.clone())
            .map_err(|e| KernelError::bad_request(format!("joint_positions: {e}")))?,
        joints: indices.chunks_exact(8).map(|row| std::array::from_fn(|i| {
            u16::from_le_bytes(row[2*i..2*i+2].try_into().unwrap())
        })).collect(),
        weights: weights.chunks_exact(16).map(|row| std::array::from_fn(|i| {
            f32::from_le_bytes(row[4*i..4*i+4].try_into().unwrap())
        })).collect(),
    };
    let imported = named_files(need(args, "imported")?, "imported", buffers, blobs)?;
    let selected = nullable_str_list(args, "selected_clips")?;
    let (out, info) = ra::bind(
        &mesh, &binding, need_str(args, "preset")?, need_bool(args, "include_test_anims")?,
        nullable(args, "joint_overrides")?, selected.as_deref(), &imported, need_bool(args, "auto_seed_wiggle")?,
    ).map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "info": info }))
}

fn op_mesh_rig_transfer(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let base = read_bytes_field(args, "base", buffers, blobs)?;
    let out = ra::transfer(
        &mesh,
        &base,
        need_bool(args, "rigid_loose_parts")?,
        need_usize(args, "smooth_iters")?,
        need_str(args, "preset")?,
        need_bool(args, "auto_seed_wiggle")?,
    )
    .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)? }))
}

fn op_geometry_apply_weight_edits(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let mesh = read_bytes_field(args, "mesh", buffers, blobs)?;
    let edits = read_bytes_field(args, "edits", buffers, blobs)?;
    let edits = match pk::weight_paint::load_fixes_bytes(Some(&edits)) {
        Ok(Some(edits)) => edits,
        Ok(None) => return Ok(Value::Null),
        Err(error) => return Ok(json!({ "count": 0, "error": error })),
    };
    match pk::weight_paint::apply_fixes(&mesh, Some(&edits)) {
        Ok((out, report)) => Ok(json!({ "blob": store_blob(blobs, out)?, "report": report })),
        Err(error) => Ok(json!({ "count": edits.count(), "error": error })),
    }
}

fn op_mesh_rig_wiggle(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let (out, info) = ra::wiggle(&raw, need_f64(args, "intensity")? as f32, nullable(args, "joint_overrides")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "info": info }))
}

fn op_geometry_weight_structure(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let fixes = nullable_bytes(args, "fixes", buffers, blobs)?;
    let (skin, saved) = ra::weight_structure(&raw, fixes.as_deref()).map_err(KernelError::bad_request)?;
    Ok(json!({ "names": skin.bones, "parents": skin.parents, "vertex_count": skin.vcount, "fixes": saved }))
}

fn store_weight_edits(blobs: &mut BlobStore, edits: &pk::weight_paint::WeightFixes) -> KernelResult<Value> {
    let bytes = pk::weight_paint::encode_fixes(edits).map_err(KernelError::internal)?;
    store_blob(blobs, bytes)
}

fn weight_plan(blobs: &mut BlobStore, mesh: &[u8], edits: &pk::weight_paint::WeightFixes) -> KernelResult<Value> {
    let archive = store_weight_edits(blobs, edits)?;
    let lossy_names = edits.bones.iter().chain(&edits.ring_bones)
        .any(|name| name.contains('\0') || name.chars().count() > 128);
    if lossy_names {
        let (model, report) = pk::weight_paint::apply_fixes(mesh, Some(edits)).map_err(KernelError::internal)?;
        return Ok(json!({ "edits": archive, "blob": store_blob(blobs, model)?, "report": report }));
    }
    Ok(json!({ "edits": archive }))
}

fn op_geometry_weight_positions(
    args: &Value, buffers: &mut Buffers, blobs: &mut BlobStore,
    tensors: &HashMap<u64, NdView<'_>>, out: &mut Buffers,
) -> KernelResult<Value> {
    let bytes = read_bytes_field(args, "edits", buffers, blobs)?;
    let Ok(Some(mut edits)) = pk::weight_paint::load_fixes_bytes(Some(&bytes)) else {
        return Ok(Value::Null);
    };
    if edits.count() == 0 {
        return Ok(Value::Null);
    }
    if opt_arg(args, "positions").is_some() {
        let rows = tensor_position_rows(args, "positions", buffers, tensors)?;
        if rows.len() != edits.pos.len() {
            return Err(KernelError::bad_request("Position count does not match the weight edits."));
        }
        edits.pos = rows;
        return Ok(json!({ "blob": store_weight_edits(blobs, &edits)? }));
    }
    let data = edits.pos.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let positions = NdBuffer::new(NdDtype::Float32, vec![edits.pos.len(), 3], data)
        .map_err(KernelError::internal)?.into_wire_json(out);
    Ok(json!({ "positions": positions }))
}

fn op_geometry_relocate_weight_rows(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let fixes = nullable_bytes(args, "fixes", buffers, blobs)?;
    let (edits, before) = ra::relocate_weight_rows(&raw, fixes.as_deref()).map_err(refused)?;
    let mut result = weight_plan(blobs, &raw, &edits)?;
    result["before"] = json!(before);
    Ok(result)
}

fn op_geometry_prepare_weight_rows(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let fixes = nullable_bytes(args, "fixes", buffers, blobs)?;
    let bones = str_list(need(args, "bones")?, "bones")?;
    let v = read_bytes_field(args, "vidx", buffers, blobs)?;
    let j = read_bytes_field(args, "joints", buffers, blobs)?;
    let w = read_bytes_field(args, "weights", buffers, blobs)?;
    let n = v.len() / 4;
    if v.len() % 4 != 0 || j.len() != n * 8 || w.len() != n * 16 {
        return Err(KernelError::bad_request("Invalid weight rows: misaligned binary buffers."));
    }
    let vidx: Vec<i32> = v.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let joints: Vec<[u16; 4]> = j
        .chunks_exact(8)
        .map(|c| std::array::from_fn(|k| u16::from_le_bytes([c[2 * k], c[2 * k + 1]])))
        .collect();
    let weights: Vec<[f32; 4]> = w
        .chunks_exact(16)
        .map(|c| std::array::from_fn(|k| f32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]])))
        .collect();
    let (edits, carried) = ra::prepare_weight_rows(
        &raw,
        fixes.as_deref(),
        need_usize(args, "vertex_count")?,
        &bones,
        &vidx,
        &joints,
        &weights,
    )
    .map_err(refused)?;
    let mut result = weight_plan(blobs, &raw, &edits)?;
    result["carried"] = json!(carried);
    Ok(result)
}

fn op_geometry_edit_weight_rows(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let fixes = nullable_bytes(args, "fixes", buffers, blobs)?;
    let center = nullable(args, "center")?
        .map(|v| {
            v.as_array()
                .and_then(|a| a.iter().map(|x| x.as_f64()).collect::<Option<Vec<f64>>>())
                .ok_or_else(|| KernelError::bad_request("'center' must be [x, y, z]."))
        })
        .transpose()?;
    let req: pk::weight_paint::WeightEditReq = serde_json::from_value(json!({
        "op": need_str(args, "op")?,
        "bone": nullable(args, "bone")?.and_then(|v| v.as_str()),
        "center": center,
        "radius": nullable(args, "radius")?.and_then(|v| v.as_f64()),
        "whole_parts": need_bool(args, "whole_parts")?,
        "iterations": need_usize(args, "iterations")?,
        "strength": need_f64(args, "strength")?,
    }))
    .map_err(|e| KernelError::bad_request(format!("Invalid weight edit: {e}")))?;
    match ra::edit_weight_rows(&raw, fixes.as_deref(), &req).map_err(refused)? {
        None => Ok(json!({ "changed": 0, "carried": 0, "edits": null })),
        Some((edits, changed, carried)) => {
            let mut result = weight_plan(blobs, &raw, &edits)?;
            result["changed"] = json!(changed);
            result["carried"] = json!(carried);
            Ok(result)
        }
    }
}

fn op_mesh_anim_retarget(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "data", buffers, blobs)?;
    let clips = ra::retarget(&raw, need_str(args, "filename")?, need_f64(args, "hips_y")? as f32)
        .map_err(KernelError::bad_request)?;
    let mut out = Vec::with_capacity(clips.len());
    for (mut meta, npz) in clips {
        meta["blob"] = store_blob(blobs, npz)?;
        out.push(meta);
    }
    Ok(json!({ "clips": out }))
}

fn op_mesh_anim_meta(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let files = named_files(need(args, "clips")?, "clips", buffers, blobs)?;
    Ok(json!({ "clips": ra::imported_meta(&files) }))
}

fn op_mesh_anim_embed(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let (out, names) = ra::clips_embed(&raw, need(args, "clips")?.clone(), need_bool(args, "replace")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "clips": names }))
}

fn op_skeleton_preset_tracks(args: &Value) -> KernelResult<Value> {
    let joints: Vec<[f32; 3]> = serde_json::from_value(need(args, "joints")?.clone())
        .map_err(|e| KernelError::bad_request(format!("joints: {e}")))?;
    let origin: [f32; 3] = serde_json::from_value(need(args, "origin")?.clone())
        .map_err(|e| KernelError::bad_request(format!("origin: {e}")))?;
    let id = need_str(args, "id")?;
    let clip = ra::preset_tracks(id, origin, &joints).map_err(KernelError::bad_request)?;
    Ok(json!({ "clip": clip }))
}

/// The parts context of `mesh` (its loose pieces, contacts) with the given contact band and tiny-piece fractions.
fn parts_ctx(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<pk::parts3d::MeshContext> {
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    ra::parts_mesh(&raw, need_f64(args, "band_frac")?, need_f64(args, "tiny_frac")?).map_err(KernelError::bad_request)
}

fn doc_arg(args: &Value) -> KernelResult<Value> {
    Ok(need(args, "doc")?.clone())
}

fn op_mesh_parts_detect(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let prev = nullable(args, "prev")?.cloned();
    let doc = ra::parts_detect(&ctx, need_str(args, "name")?, prev, nullable_bool(args, "guess_roles")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "doc": doc }))
}

fn op_mesh_parts_reconcile(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let (doc, changed) = ra::parts_reconcile(doc_arg(args)?, &ctx, need_str(args, "name")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "doc": doc, "changed": changed }))
}

fn op_mesh_parts_recompute(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = ra::parts_recompute(doc_arg(args)?, &ctx, need_str(args, "id")?, need_bool(args, "only_pivot_axis")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "doc": doc }))
}

fn op_mesh_parts_merge(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let ids = str_list(need(args, "ids")?, "ids")?;
    let into = nullable(args, "into")?.and_then(|v| v.as_str()).map(str::to_string);
    let (doc, kept) = ra::parts_merge(doc_arg(args)?, &ctx, &ids, into.as_deref()).map_err(KernelError::bad_request)?;
    Ok(json!({ "doc": doc, "kept": kept }))
}

fn op_mesh_parts_split(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let (doc, ids) = ra::parts_split(doc_arg(args)?, &ctx, need_str(args, "id")?, need_str(args, "name")?)
        .map_err(KernelError::bad_request)?;
    Ok(json!({ "doc": doc, "ids": ids }))
}

fn op_geometry_component_document(args: &Value, blobs: &mut BlobStore) -> KernelResult<Value> {
    let doc = args["doc"].clone();
    if args["serialize"].as_bool() == Some(true) {
        let bytes = ra::parts_save(doc).map_err(KernelError::bad_request)?;
        return Ok(json!({ "blob": store_blob(blobs, bytes)? }));
    }
    let doc = ra::parts_doc(doc).ok().filter(|doc| !doc.parts.is_empty());
    Ok(json!({ "doc": doc }))
}

fn op_geometry_component_layout(args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore) -> KernelResult<Value> {
    use pk::parts3d::{build_bones, mat3_close_id, part_groups, round3, round_n};
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = ra::parts_doc(doc_arg(args)?).map_err(KernelError::bad_request)?;
    let groups = part_groups(&doc, &ctx).ok()
        .or_else(|| (args["ungrouped"].as_bool() == Some(true)).then(Vec::new));
    let mut components = Map::new();
    if let Some(groups) = groups {
        let bones = build_bones(&doc, &ctx, &groups);
        for part in &doc.parts {
            if let Some(&i) = bones.main.get(&part.id) {
                let names = bones.chains[&part.id].iter().map(|&i| &bones.names[i]).collect::<Vec<_>>();
                components.insert(part.id.clone(), json!({
                    "bones": names, "axis": bones.local_axes[i], "rest_identity": mat3_close_id(bones.rots[i], 1e-9),
                    "tip": bones.tips.get(&part.id).map(|p| round3(*p, 5)),
                }));
            }
        }
    }
    Ok(json!({
        "components": components,
        "model": { "bbox": [round3(ctx.lo, 4), round3(ctx.hi, 4)], "diag": round_n(ctx.diag, 5),
                   "height": round_n(ctx.height, 5) }
    }))
}

fn op_geometry_component_membership(
    args: &Value, buffers: &[Vec<u8>], blobs: &BlobStore, out: &mut Buffers,
) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = ra::parts_doc(doc_arg(args)?).map_err(KernelError::bad_request)?;
    let groups = pk::parts3d::part_groups(&doc, &ctx).map_err(KernelError::bad_request)?;
    let values = ctx.vmap.iter().flat_map(|&v| ctx.wvcomp[v].to_le_bytes()).collect();
    let indices = NdBuffer::new(NdDtype::Int32, vec![ctx.vmap.len()], values)
        .map_err(KernelError::internal)?.into_wire_json(out);
    Ok(json!({ "indices": indices, "groups": groups, "count": ctx.ncomp.max(1) }))
}

fn op_mesh_parts_bake(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let clips = nullable_str_list(args, "clips")?;
    let (out, info) = ra::parts_bake(
        &ctx,
        doc_arg(args)?,
        need_str(args, "mode")?,
        clips.as_deref(),
        nullable_bool(args, "toon")?,
        need_str(args, "name")?,
    )
    .map_err(KernelError::bad_request)?;
    Ok(json!({ "blob": store_blob(blobs, out)?, "info": info }))
}

fn op_geometry_component_bounds(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = ra::parts_doc(doc_arg(args)?).map_err(KernelError::bad_request)?;
    let (min, max, parts) = pk::parts3d::component_name_bounds(&doc, &ctx).map_err(KernelError::bad_request)?;
    Ok(json!({ "min": min, "max": max, "parts": parts }))
}

fn op_geometry_component_motion_tracks(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = ra::parts_doc(doc_arg(args)?).map_err(KernelError::bad_request)?;
    let tracks = pk::parts3d::component_motion_tracks(&doc, &ctx, need_str(args, "preset")?)
        .map_err(KernelError::bad_request)?;
    serde_json::to_value(tracks).map_err(|error| KernelError::internal(error.to_string()))
}

fn op_mesh_parts_icon_pixels(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let ctx = parts_ctx(args, buffers, blobs)?;
    let doc = doc_arg(args)?;
    let n_parts = doc.get("parts").and_then(|p| p.as_array()).map_or(0, |a| a.len());
    let vmap = ra::parts_vertex_map(doc, &ctx).map_err(KernelError::bad_request)?;
    let size = need_usize(args, "size")? as u64;
    if size == 0 || size > MAX_ICON_SIDE {
        return Err(KernelError::bad_request(format!("Icon size must be 1 to {MAX_ICON_SIDE} pixels.")));
    }
    let raw = read_bytes_field(args, "mesh", buffers, blobs)?;
    let px = ra::icon_part_pixels(&raw, &vmap, n_parts, size as u32, need_f64(args, "yaw_deg")?, need_f64(args, "pitch_deg")?);
    Ok(json!({ "pixels": px }))
}

/// `image_optimize_png {image, level}` -> `{blob}`: the same PNG in fewer bytes (oxipng), never larger
/// than the input. `level` (0 fastest .. 6 smallest) is required: the caller's setting.
fn op_image_optimize_png(args: &Value, buffers: &[Vec<u8>], blobs: &mut BlobStore) -> KernelResult<Value> {
    let raw = read_bytes_field(args, "image", buffers, blobs)?;
    let level = args
        .get("level")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| KernelError::bad_request("image_optimize_png needs `level`, 0 to 6.").with_field("level"))?;
    let level = u8::try_from(level)
        .map_err(|_| KernelError::bad_request(format!("optimize_png(): level must be 0 to 6, got {level}")))?;
    let out = pk::png_optimize::optimize_png(&raw, level).map_err(|e| KernelError::bad_request(e.message))?;
    Ok(json!({ "blob": store_blob(blobs, out)? }))
}

#[cfg(test)]
mod image_optimize_png_tests {
    use super::*;

    #[test]
    fn optimizes_losslessly_and_requires_a_level() {
        let img = RgbaImage::from_fn(40, 30, |x, y| image::Rgba([(x * 6) as u8, (y / 10 * 80) as u8, 7, 255]));
        let png = encode_png_rgba(&img).unwrap();
        let mut blobs = BlobStore::new();
        let mut out = Vec::new();
        let input = blobs.insert(png.clone()).unwrap().to_value();
        let res = dispatch_kernel("image_optimize_png", &json!({ "image": input, "level": 4 }), &mut Vec::new(),
            &mut blobs, &mut out).unwrap();
        let handle = BlobHandle::from_value(&res["blob"]).unwrap();
        let small = blobs.get(&handle.id).unwrap().to_vec();
        assert!(small.len() <= png.len());
        assert_eq!(image::load_from_memory(&small).unwrap().to_rgba8(), img);

        let input = blobs.insert(png).unwrap().to_value();
        let err = dispatch_kernel("image_optimize_png", &json!({ "image": input }), &mut Vec::new(), &mut blobs,
            &mut out).unwrap_err();
        assert!(err.message.contains("needs `level`"), "{}", err.message);
        let input = blobs.insert(b"nope".to_vec()).unwrap().to_value();
        let err = dispatch_kernel("image_optimize_png", &json!({ "image": input, "level": 2 }), &mut Vec::new(),
            &mut blobs, &mut out).unwrap_err();
        assert_eq!(err.code.as_str(), "bad_request");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn kernel_ops_lists_exactly_the_dispatched_operations() {
        let mut seen = std::collections::HashSet::new();
        for operation in pk::plugin_ops::OPERATIONS {
            assert!(seen.insert(operation.name), "Duplicate kernel operation '{}'", operation.name);
            assert!(!operation.arguments.is_empty() && !operation.result.is_empty(), "Missing schema for '{}'", operation.name);
        }
        let mut blobs = BlobStore::new();
        let mut out = Vec::new();
        let unknown = dispatch_kernel("no_such_op", &json!({}), &mut Vec::new(), &mut blobs, &mut out).unwrap_err();
        assert!(unknown.message.contains("Unknown kernel operation"));
    }

    #[test]
    fn mesh_render_views_applies_optional_texture_override() {
        let red_tex = encode_png_rgb(&RgbImage::from_pixel(4, 4, Rgb([220, 20, 20]))).unwrap();
        let blue_tex = encode_png_rgb(&RgbImage::from_pixel(4, 4, Rgb([20, 40, 230]))).unwrap();

        let mesh = pk::glb_io::MeshData {
            positions: vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            texture_png: Some(red_tex),
            alpha_cutout: false,
            ..Default::default()
        };
        let mesh_bytes = pk::glb_io::write_glb_bytes(&mesh).unwrap();

        let mut blobs = BlobStore::new();
        let mesh_blob = blobs.insert(mesh_bytes).unwrap().to_value();
        let blue_blob = blobs.insert(blue_tex.clone()).unwrap().to_value();
        let mut out_bufs = Vec::new();

        // Render with base red texture.
        let base_res = dispatch_kernel(
            "mesh_render_views",
            &json!({ "mesh": mesh_blob.clone(), "views": ["front"], "size": 32 }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        let base_handle = BlobHandle::from_value(&base_res["views"][0]["blob"]).unwrap();
        let base_img = decode_image(blobs.get_handle(&base_handle).unwrap()).unwrap().to_rgb8();
        let base_px = base_img.get_pixel(16, 16);
        assert!(base_px[0] > base_px[2] + 80, "expected red center pixel, got {:?}", base_px);

        // Render with blue texture_override as blob handle.
        let ov_res = dispatch_kernel(
            "mesh_render_views",
            &json!({
                "mesh": mesh_blob.clone(),
                "views": ["front"],
                "size": 32,
                "texture_override": blue_blob,
            }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        let ov_handle = BlobHandle::from_value(&ov_res["views"][0]["blob"]).unwrap();
        let ov_img = decode_image(blobs.get_handle(&ov_handle).unwrap()).unwrap().to_rgb8();
        let ov_px = ov_img.get_pixel(16, 16);
        assert!(ov_px[2] > ov_px[0] + 80, "expected blue center pixel via blob override, got {:?}", ov_px);

        // Render with blue texture_override as base64 string.
        let b64_res = dispatch_kernel(
            "mesh_render_views",
            &json!({
                "mesh": mesh_blob,
                "views": ["front"],
                "size": 32,
                "texture_override": B64.encode(&blue_tex),
            }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        let b64_handle = BlobHandle::from_value(&b64_res["views"][0]["blob"]).unwrap();
        let b64_img = decode_image(blobs.get_handle(&b64_handle).unwrap()).unwrap().to_rgb8();
        assert_eq!(b64_img.get_pixel(16, 16), ov_px);
    }

    fn make_unit_cube_bytes() -> Vec<u8> {
        let positions = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let indices = vec![
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 1, 5, 0, 5, 4, // -Y
            3, 7, 6, 3, 6, 2, // +Y
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
        ];
        let mesh = pk::glb_io::MeshData {
            positions,
            indices,
            ..Default::default()
        };
        pk::glb_io::write_glb_bytes(&mesh).unwrap()
    }

    #[test]
    fn mesh_sdf_carve_parses_cuts_and_carves_voxels() {
        let mut blobs = BlobStore::new();
        let mesh_blob = blobs.insert(make_unit_cube_bytes()).unwrap().to_value();
        let mut out_bufs = Vec::new();

        // 1. Box carve cut (plugin shorthand shape/size/subtract).
        let res_box = dispatch_kernel(
            "mesh_sdf_carve",
            &json!({
                "mesh": mesh_blob.clone(),
                "res": 32,
                "pad": 0.0,
                "cuts": [{
                    "shape": "box",
                    "mode": "subtract",
                    "center": [0.0, 0.0, 0.0],
                    "size": [0.5, 0.5, 0.5],
                }],
            }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        assert!(res_box["carved"].as_u64().unwrap() > 0, "box cut should carve voxels");
        assert!(BlobHandle::from_value(&res_box["blob"]).is_some());
        assert_eq!(res_box["blob"], res_box["mesh"]);

        // 2. Plane cut separates cube into 2 components.
        let res_plane = dispatch_kernel(
            "mesh_sdf_carve",
            &json!({
                "mesh": mesh_blob,
                "res": 40,
                "pad": 0.0,
                "cuts": [{
                    "shape": "plane",
                    "center": [0.0, 0.0, 0.0],
                    "normal": [0.0, 1.0, 0.0],
                    "gap": 0.14,
                }],
            }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        assert!(res_plane["carved"].as_u64().unwrap() > 0, "plane cut should carve voxels");
        let carved_h = BlobHandle::from_value(&res_plane["mesh"]).unwrap();
        let ctx = pk::parts3d::MeshContext::from_glb_bytes(
            blobs.get_handle(&carved_h).unwrap(),
            0.02,
            0.04,
        )
        .unwrap();
        assert_eq!(ctx.ncomp, 2, "expected plane cut to split cube into 2 pieces");
    }

    #[test]
    fn image_probe_reads_alpha_and_dimensions_before_decoding_pixels() {
        let mut blobs = BlobStore::new();
        let rgb = RgbImage::from_pixel(8, 4, Rgb([100, 150, 200]));
        let plain = encode_png_rgb(&rgb).unwrap();
        let mut jpeg = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(rgb).write_to(&mut jpeg, ImageFormat::Jpeg).unwrap();
        let rgba = encode_png_rgba(&RgbaImage::from_pixel(8, 4, image::Rgba([100, 150, 200, 255]))).unwrap();
        // A PNG tRNS chunk marking the RGB sample (255, 0, 0) as transparent.
        let trns = [0, 0, 0, 6, b't', b'R', b'N', b'S', 0, 255, 0, 0, 0, 0, 0xa4, 0xc2, 0xc0, 0x1d];
        let mut keyed = plain.clone();
        keyed.splice(33..33, trns);
        for (bytes, alpha) in [(plain.clone(), false), (jpeg.into_inner(), false), (rgba, true), (keyed, true)] {
            let image = blobs.insert(bytes).unwrap().to_value();
            let info = run("image_probe", json!({"image": image}), &mut blobs).unwrap();
            assert_eq!(info, json!({"width": 8, "height": 4, "has_alpha": alpha}));
        }

        let mut damaged = plain;
        let idat = damaged.windows(4).position(|tag| tag == b"IDAT").unwrap();
        damaged[idat + 4] = 0;
        let image = blobs.insert(damaged).unwrap().to_value();
        assert_eq!(run("image_probe", json!({"image": image}), &mut blobs).unwrap()["width"], 8);
        assert!(run("image_info", json!({"image": image}), &mut blobs).is_err());
        let invalid = blobs.insert(b"invalid image header".to_vec()).unwrap().to_value();
        assert!(run("image_probe", json!({"image": invalid}), &mut blobs).is_err());
    }

    #[test]
    fn image_pixel_grid_ignores_boolean_cutout_flag() {
        let png = encode_png_rgb(&RgbImage::from_pixel(8, 8, Rgb([100, 150, 200]))).unwrap();
        let mut blobs = BlobStore::new();
        let img_blob = blobs.insert(png).unwrap().to_value();
        let mut out_bufs = Vec::new();

        let res = dispatch_kernel(
            "image_pixel_grid",
            &json!({
                "image": img_blob,
                "cutout": false,
                "settings": { "remove_bg": false },
                "manual_cutout": false,
                "strip_cast_shadows": false,
            }),
            &mut Vec::new(),
            &mut blobs,
            &mut out_bufs,
        )
        .unwrap();
        assert!(BlobHandle::from_value(&res["blob"]).is_some());
        assert!(res["width"].as_u64().unwrap() > 0);
    }

    fn run(op: &str, args: Value, blobs: &mut BlobStore) -> KernelResult<Value> {
        let mut out_bufs = Vec::new();
        dispatch_kernel(op, &args, &mut Vec::new(), blobs, &mut out_bufs)
    }

    #[test]
    fn oversized_inputs_get_plain_errors_not_panics_or_huge_allocations() {
        let mut blobs = BlobStore::new();
        let png = encode_png_rgb(&RgbImage::from_pixel(8, 8, Rgb([1, 2, 3]))).unwrap();
        let img = blobs.insert(png).unwrap().to_value();

        // Image outputs.
        for (w, h) in [(0u64, 8u64), (16385, 8), (u32::MAX as u64 + 9, 8), (16384, 16384)] {
            let err = run("image_resize", json!({"image": img.clone(), "width": w, "height": h}), &mut blobs).unwrap_err();
            assert!(err.message.contains("pixels a side"), "{w}x{h}: {}", err.message);
        }
        run("image_resize", json!({"image": img.clone(), "width": 16, "height": 16}), &mut blobs).unwrap();
        let err = run("image_mode_downscale", json!({"image": img.clone(), "size": 1u64 << 40}), &mut blobs).unwrap_err();
        assert!(err.message.contains("bigger than the picture"), "{}", err.message);
        let tiles: Vec<Value> = (0..MAX_SHEET_TILES + 1).map(|_| json!({"image": img.clone()})).collect();
        let err = run("image_contact_sheet", json!({"tiles": tiles}), &mut blobs).unwrap_err();
        assert!(err.message.contains("at most"), "{}", err.message);

        // A picture whose header claims a huge size is refused before decoding.
        let mut huge = encode_png_rgb(&RgbImage::from_pixel(1, 1, Rgb([0, 0, 0]))).unwrap();
        huge[16..20].copy_from_slice(&100_000u32.to_be_bytes());
        huge[20..24].copy_from_slice(&100_000u32.to_be_bytes());
        assert!(decode_image(&huge).is_err());

        // Mesh renders.
        let mesh = pk::glb_io::MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let mesh = blobs.insert(pk::glb_io::write_glb_bytes(&mesh).unwrap()).unwrap().to_value();
        let views: Vec<&str> = vec!["front"; MAX_RENDER_VIEWS + 1];
        assert!(run("mesh_render_views", json!({"mesh": mesh.clone(), "views": views, "size": 32}), &mut blobs).is_err());
        for sizes in [json!([1u64 << 33]), json!([0]), json!(vec![16; MAX_ICON_SIZES + 1])] {
            let err = run("mesh_render_icons", json!({"mesh": mesh.clone(), "sizes": sizes}), &mut blobs).unwrap_err();
            assert!(err.message.contains("Icon sizes"), "{}", err.message);
        }
        let err = run("mesh_relayout_uv", json!({"mesh": mesh.clone(), "atlas_px": 1u64 << 40}), &mut blobs).unwrap_err();
        assert!(err.message.contains("atlas_px"), "{}", err.message);

        // Marching cubes: res must match the grid, without overflowing.
        let mut out_bufs = Vec::new();
        let mut sdf: Vec<u8> = Vec::new();
        for i in 0..8 {
            sdf.extend_from_slice(&(if i == 0 { -1.0f32 } else { 1.0f32 }).to_le_bytes());
        }
        let grid = NdBuffer::new(NdDtype::Float32, vec![8], sdf).unwrap().into_wire_json(&mut out_bufs);
        let bufs: Vec<Vec<u8>> = out_bufs.iter().map(|b| b.to_vec()).collect();
        for res in [2u64, 3, 2_642_246, u64::MAX] {
            let mut ob = Vec::new();
            let r = dispatch_kernel("mesh_marching_cubes", &json!({"grid": grid.clone(), "res": res}), &mut bufs.clone(), &mut blobs, &mut ob);
            if res == 2 {
                r.unwrap();
            } else {
                assert!(r.unwrap_err().message.contains("res x res x res"));
            }
        }
    }

    #[test]
    fn zip_entries_unpack_through_a_cap() {
        let mut blobs = BlobStore::new();
        let mut zw = ZipWriter::new(Cursor::new(Vec::new()));
        zw.start_file("a.txt", SimpleFileOptions::default().compression_method(CompressionMethod::Deflated)).unwrap();
        zw.write_all(b"hello").unwrap();
        let bytes = zw.finish().unwrap().into_inner();
        let zip = blobs.insert(bytes).unwrap().to_value();
        let res = run("zip_read", json!({"data": zip, "name": "a.txt"}), &mut blobs).unwrap();
        assert_eq!(res["bytes"], 5);
        // A tiny cap shows the read stops there: the real cap is too big to build in a unit test.
        let bomb = vec![0u8; 4096];
        let err = read_capped(&bomb[..], 1024, "bomb.bin").unwrap_err();
        assert!(err.message.contains("unpacks to more than"), "{}", err.message);
        assert_eq!(read_capped(&bomb[..], 4096, "fits.bin").unwrap().len(), 4096);
        assert!(MAX_ARCHIVE_ENTRY_BYTES <= 512 * 1024 * 1024);
    }

    fn make_sphere_bytes(rings: usize, segs: usize) -> Vec<u8> {
        let mut positions = vec![[0.0f32, 1.0, 0.0]];
        for r in 1..rings {
            let phi = std::f32::consts::PI * r as f32 / rings as f32;
            for s in 0..segs {
                let th = 2.0 * std::f32::consts::PI * s as f32 / segs as f32;
                positions.push([phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin()]);
            }
        }
        positions.push([0.0, -1.0, 0.0]);
        let bottom = (positions.len() - 1) as u32;
        let ring = |r: usize, s: usize| (1 + (r - 1) * segs + s % segs) as u32;
        let mut indices = Vec::new();
        for s in 0..segs {
            indices.extend([0, ring(1, s + 1), ring(1, s)]);
            indices.extend([bottom, ring(rings - 1, s), ring(rings - 1, s + 1)]);
        }
        for r in 1..rings - 1 {
            for s in 0..segs {
                let (a, b, c, d) = (ring(r, s), ring(r, s + 1), ring(r + 1, s), ring(r + 1, s + 1));
                indices.extend([a, b, d, a, d, c]);
            }
        }
        let mesh = pk::glb_io::MeshData { positions, indices, ..Default::default() };
        pk::glb_io::write_glb_bytes(&mesh).unwrap()
    }

    fn make_textured_quad_bytes(tex: Rgb<u8>) -> Vec<u8> {
        let png = encode_png_rgb(&RgbImage::from_pixel(4, 4, tex)).unwrap();
        let mesh = pk::glb_io::MeshData {
            positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            texture_png: Some(png),
            alpha_cutout: false,
            ..Default::default()
        };
        pk::glb_io::write_glb_bytes(&mesh).unwrap()
    }

    fn retopo_json(target: u64) -> Value {
        json!({
            "target_faces": target, "planar_weight": 0.002, "rgf_sigma_frac": 0.0,
            "visibility_min_weight": 1.0, "visibility_gamma": 1.5, "auto_symmetry": false,
            "flip_slivers": false,
        })
    }

    fn with(mut base: Value, extra: Value) -> Value {
        for (k, v) in extra.as_object().unwrap() {
            base[k] = v.clone();
        }
        base
    }

    fn without(mut base: Value, key: &str) -> Value {
        base.as_object_mut().unwrap().remove(key);
        base
    }

    #[test]
    fn changed_ops_refuse_missing_required_arguments() {
        let mut blobs = BlobStore::new();
        let mesh = blobs.insert(make_sphere_bytes(8, 12)).unwrap().to_value();
        let img = blobs.insert(encode_png_rgb(&RgbImage::from_pixel(8, 8, Rgb([9, 9, 9]))).unwrap()).unwrap().to_value();
        let build = with(retopo_json(64), json!({"mesh": mesh.clone(), "layout": "axis"}));
        let bake = json!({
            "mesh": mesh.clone(), "views": [img.clone()], "cameras": [[0, 0]], "weights": [1.0],
            "object_kind": false, "cfg": {},
        });
        let layouts = json!({"mesh": mesh.clone(), "cameras": [[0, 0]], "res": 16});
        let cases = [
            ("mesh_build_low_poly", without(build.clone(), "target_faces"), "'target_faces'"),
            ("mesh_build_low_poly", without(build.clone(), "visibility_gamma"), "'visibility_gamma'"),
            ("mesh_build_low_poly", without(build.clone(), "layout"), "'layout'"),
            ("mesh_retopo", without(with(retopo_json(64), json!({"mesh": mesh.clone()})), "flip_slivers"), "'flip_slivers'"),
            ("mesh_unwrap_uv", json!({"mesh": mesh.clone()}), "'mode'"),
            ("image_tone_match", json!({"views": [img.clone()], "reference": img.clone()}), "'strength'"),
            ("mesh_render_mv_layouts", without(layouts.clone(), "res"), "'res'"),
            ("mesh_render_mv_layouts", without(layouts.clone(), "cameras"), "'cameras'"),
            ("mesh_bake_views", without(bake.clone(), "cameras"), "'cameras'"),
            ("mesh_bake_views", without(bake.clone(), "weights"), "'weights'"),
            ("mesh_bake_views", without(bake.clone(), "cfg"), "'cfg'"),
            ("mesh_bake_views", without(bake.clone(), "object_kind"), "'object_kind'"),
            ("mesh_camera_info", json!({}), "'cameras'"),
            ("image_transfer_slice_colors", json!({"views": [img.clone()], "positions": [img.clone()]}), "'depths'"),
            ("image_sample_rgb_alpha", json!({"image": img.clone(), "use_mode": false}), "'size'"),
            ("image_sample_rgb_alpha", json!({"image": img.clone(), "size": 0}), "'use_mode'"),
            ("mesh_align_to_base", json!({"mesh": mesh.clone()}), "'base'"),
        ];
        for (op, args, want) in cases {
            let err = run(op, args, &mut blobs).unwrap_err();
            assert!(err.message.contains("Missing required field") && err.message.contains(want), "{op}: {}", err.message);
        }
        let err = run("mesh_edit", json!({"mesh": mesh.clone(), "texture_sampler": "nearest"}), &mut blobs).unwrap_err();
        assert!(err.message.contains("'texture_sampler' requires a texture"), "{}", err.message);
        let err = run("mesh_edit", json!({"mesh": mesh.clone(), "texture": img.clone(), "texture_sampler": "linear_mipmap"}), &mut blobs).unwrap_err();
        assert!(err.message.contains("'texture_sampler' must be nearest or linear"), "{}", err.message);
        // Wrong types and ranges are refused too.
        let err = run("mesh_build_low_poly", with(build.clone(), json!({"target_faces": 3})), &mut blobs).unwrap_err();
        assert!(err.message.contains("at least 4"), "{}", err.message);
        let err = run("mesh_build_low_poly", with(build.clone(), json!({"layout": "grid"})), &mut blobs).unwrap_err();
        assert!(err.message.contains("\"xatlas\""), "{}", err.message);
        let err = run("mesh_build_low_poly", with(build, json!({"auto_symmetry": 1})), &mut blobs).unwrap_err();
        assert!(err.message.contains("true or false"), "{}", err.message);
        let err = run("image_tone_match", json!({"views": [img.clone()], "reference": img, "strength": 1.5}), &mut blobs)
            .unwrap_err();
        assert!(err.message.contains("strength must be 0 to 1"), "{}", err.message);
        for res in [0u64, 2049] {
            let err = run("mesh_render_mv_layouts", with(layouts.clone(), json!({"res": res})), &mut blobs).unwrap_err();
            assert!(err.message.contains("res must be 1 to 2048"), "{}", err.message);
        }
        let err = run("mesh_camera_info", json!({"cameras": [[0]]}), &mut blobs).unwrap_err();
        assert!(err.message.contains("[elev, azim]"), "{}", err.message);
    }

    #[test]
    fn mesh_build_low_poly_decimates_and_unwraps() {
        let mut blobs = BlobStore::new();
        let mesh = blobs.insert(make_sphere_bytes(16, 24)).unwrap().to_value();
        let args = with(
            retopo_json(120),
            json!({
                "mesh": mesh,
                "layout": "axis",
                "detail_stamps": [[0.0, 1.0, 0.0, 0.3, 1.0, 0.0]],
                "texel_stamps": [[0.0, -1.0, 0.0, 0.3, 1.0, 0.0]],
                "charts": [{"stamps": [[0.0, 0.0, 1.0, 0.5]], "axis": [0.0, 0.0, 1.0], "max_angle": 45.0}],
            }),
        );
        let res = run("mesh_build_low_poly", args.clone(), &mut blobs).unwrap();
        let tris = res["triangles"].as_u64().unwrap();
        assert!(tris > 0 && tris <= 120, "triangles {tris}");
        assert_eq!(res["charts"].as_array().unwrap().len(), 1);
        let h = BlobHandle::from_value(&res["blob"]).unwrap();
        let low = pk::glb_io::read_glb_bytes(blobs.get_handle(&h).unwrap()).unwrap();
        assert_eq!(low.uvs.len(), low.positions.len());
        assert!(!low.uvs.is_empty());

        let err = run("mesh_build_low_poly", with(args.clone(), json!({"charts": [{"stamps": [], "axis": [0, 0, 0], "max_angle": 10}]})), &mut blobs)
            .unwrap_err();
        assert!(err.message.contains("non-zero direction"), "{}", err.message);
        let err = run("mesh_build_low_poly", with(args.clone(), json!({"detail_stamps": [[0, 0, 0]]})), &mut blobs).unwrap_err();
        assert!(err.message.contains("strength, stroke"), "{}", err.message);

        // A mesh whose triangles all collapse when welded has nothing to rebuild.
        let flat = pk::glb_io::MeshData {
            positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let flat = blobs.insert(pk::glb_io::write_glb_bytes(&flat).unwrap()).unwrap().to_value();
        let err = run("mesh_build_low_poly", with(args, json!({"mesh": flat})), &mut blobs).unwrap_err();
        assert!(err.message.contains("no triangles to rebuild"), "{}", err.message);

        // The same options drive mesh_retopo and mesh_unwrap_uv.
        let mesh = blobs.insert(make_sphere_bytes(16, 24)).unwrap().to_value();
        let dec = run("mesh_retopo", with(retopo_json(120), json!({"mesh": mesh.clone()})), &mut blobs).unwrap();
        assert!(dec["triangles"].as_u64().unwrap() <= 120);
        let err = run("mesh_retopo", with(retopo_json(120), json!({"mesh": mesh.clone(), "vertex_weights": [1.0]})), &mut blobs)
            .unwrap_err();
        assert!(err.message.contains("one per vertex"), "{}", err.message);
        let un = run("mesh_unwrap_uv", json!({"mesh": dec["blob"].clone(), "mode": "axis"}), &mut blobs).unwrap();
        assert!(un["uvs"].as_u64().unwrap() > 0);
        assert_eq!(un["charts"], json!([]));
    }

    #[test]
    fn mesh_bake_views_refuses_unknown_cfg_keys_and_bakes() {
        let mut blobs = BlobStore::new();
        let mesh = blobs.insert(make_textured_quad_bytes(Rgb([200, 30, 30]))).unwrap().to_value();
        let view = blobs.insert(encode_png_rgb(&RgbImage::from_pixel(64, 64, Rgb([30, 200, 30]))).unwrap()).unwrap().to_value();
        let args = json!({
            "mesh": mesh, "views": [view], "cameras": [[0, 0]], "weights": [1.0],
            "object_kind": false, "cfg": {"tex_res": 64, "bake_size": 64, "no_such_key": 1},
        });
        let err = run("mesh_bake_views", args.clone(), &mut blobs).unwrap_err();
        assert!(err.message.contains("unknown cfg key 'no_such_key'"), "{}", err.message);
        assert!(err.message.contains("known keys:") && err.message.contains("tex_res"), "{}", err.message);
        let err = run("mesh_bake_views", with(args.clone(), json!({"cfg": {"tex_res": 1u64 << 20}})), &mut blobs).unwrap_err();
        assert!(err.message.contains("cfg.tex_res"), "{}", err.message);
        let err = run("mesh_bake_views", with(args.clone(), json!({"weights": []})), &mut blobs).unwrap_err();
        assert!(err.message.contains("one number per camera"), "{}", err.message);

        let res = run("mesh_bake_views", with(args, json!({"cfg": {"tex_res": 64, "bake_size": 64}})), &mut blobs).unwrap();
        assert!(res["tex_width"].as_u64().unwrap() > 0);
        assert!(res["view_palette"].is_null());
        let seen_h = BlobHandle::from_value(&res["bake_seen"]).unwrap();
        let seen = blobs.get_handle(&seen_h).unwrap().to_vec();
        let seen_blob = blobs.insert(seen).unwrap().to_value();
        let tag = "polysprite-bake-seen";
        let levels = [[0, 0], [64, 128], [160, 192], [224, 255]];
        let dec = run("image_luma_levels", json!({"image": seen_blob.clone(), "tag": tag, "levels": levels}), &mut blobs).unwrap();
        assert_eq!(dec["tag"], "bake");
        assert_eq!(dec["width"], res["tex_width"]);
        let baked = res["blob"].clone();
        let remapped = run("geometry_uv_transfer_mask", json!({
            "mask": seen_blob, "old_mesh": baked.clone(), "new_mesh": baked, "tag": tag, "default_tag": "bake",
        }), &mut blobs).unwrap();
        let rh = BlobHandle::from_value(&remapped["blob"]).unwrap();
        let (_, w, _, src) = pk::hidden_fill::decode_mask_png(blobs.get_handle(&rh).unwrap()).unwrap();
        assert_eq!((w as u64, src.as_str()), (dec["width"].as_u64().unwrap(), "bake"));

        let junk = blobs.insert(vec![1, 2, 3]).unwrap().to_value();
        assert_eq!(run("image_luma_levels", json!({"image": junk, "tag": tag, "levels": levels}), &mut blobs).unwrap(), json!({"mask": null}));
    }

    #[test]
    fn mesh_render_mv_layouts_returns_depths_and_camera_info() {
        let mut blobs = BlobStore::new();
        let mesh = blobs.insert(make_unit_cube_bytes()).unwrap().to_value();
        let cams = json!([[0, 0], [0, 90], [20, 180]]);
        let res = run("mesh_render_mv_layouts", json!({"mesh": mesh, "cameras": cams.clone(), "res": 32}), &mut blobs).unwrap();
        assert_eq!(res["views"], 3);
        for key in ["pos_blobs", "nrm_blobs", "depth_blobs"] {
            assert_eq!(res[key].as_array().unwrap().len(), 3, "{key}");
        }
        let dh = BlobHandle::from_value(&res["depth_blobs"][0]).unwrap();
        let depth = decode_image(blobs.get_handle(&dh).unwrap()).unwrap();
        assert!(matches!(depth, DynamicImage::ImageLuma8(_)));
        assert_eq!(depth.dimensions(), (32, 32));
        assert!(res["frame"]["scale"].as_f64().unwrap() > 0.0);
        assert_eq!(res["frame"]["center"].as_array().unwrap().len(), 3);
        let info = run("mesh_camera_info", json!({"cameras": cams}), &mut blobs).unwrap();
        assert_eq!(info["camera_info"], res["camera_info"]);

        // Rust rounding: half away from zero.
        let info = run("mesh_camera_info", json!({"cameras": [[19.5, -89.5]]}), &mut blobs).unwrap();
        assert_eq!(info["camera_info"], json!([pk::bake3d::camera_info_for(20, -90)]));

        let active = run("mesh_active_views", json!({}), &mut blobs).unwrap();
        let (cams, weights) = pk::bake3d::build_active_views();
        assert_eq!(active["cameras"].as_array().unwrap().len(), cams.len());
        assert_eq!(active["weights"].as_array().unwrap().len(), weights.len());
    }

    #[test]
    fn texture_atlas_ops_round_trip() {
        let mut blobs = BlobStore::new();
        let mesh = blobs.insert(make_textured_quad_bytes(Rgb([200, 30, 30]))).unwrap().to_value();
        let texture = run("mesh_base_texture", json!({"mesh": mesh.clone(), "raw": true}), &mut blobs).unwrap();
        let read = run("image_sample_rgb_alpha", json!({"image": texture["blob"], "size": 0, "use_mode": false}), &mut blobs).unwrap();
        assert_eq!((read["width"].as_u64(), read["height"].as_u64()), (Some(4), Some(4)));
        assert!(read["mask"].is_null());

        let blue = blobs.insert(encode_png_rgb(&RgbImage::from_pixel(4, 4, Rgb([10, 20, 230]))).unwrap()).unwrap().to_value();
        let bad_mask = blobs.insert(encode_png_grey(&GrayImage::new(2, 2)).unwrap()).unwrap().to_value();
        let err = run("mesh_edit", json!({"mesh": mesh.clone(), "texture": blue.clone(), "texture_mask": bad_mask, "texture_sampler": "nearest"}), &mut blobs)
            .unwrap_err();
        assert!(err.message.contains("atlas's size"), "{}", err.message);
        let patched = run("mesh_edit", json!({"mesh": mesh, "texture": blue.clone(), "texture_sampler": "nearest"}), &mut blobs).unwrap();
        let texture = run("mesh_base_texture", json!({"mesh": patched["blob"], "raw": true}), &mut blobs).unwrap();
        let back = run("image_sample_rgb_alpha", json!({"image": texture["blob"], "size": 0, "use_mode": false}), &mut blobs).unwrap();
        let ah = BlobHandle::from_value(&back["atlas"]).unwrap();
        let atlas = decode_image(blobs.get_handle(&ah).unwrap()).unwrap().to_rgb8();
        assert_eq!(atlas.get_pixel(1, 1), &Rgb([10, 20, 230]));

        let plain = pk::glb_io::MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let plain = blobs.insert(pk::glb_io::write_glb_bytes(&plain).unwrap()).unwrap().to_value();
        let none = run("mesh_base_texture", json!({"mesh": plain, "raw": true}), &mut blobs).unwrap();
        assert_eq!(none, json!({"blob": null}));

        let tune = json!({
            "atlas": blue, "seeds": [[10, 20, 230]], "recipe": pk::palette_tuner::default_recipe(),
            "preset": [[0, 0, 255], [255, 0, 0]], "preset_name": "", "dither": "none",
            "dither_amount": 0.0, "dither_band": 1, "want_labels": true,
        });
        let out = run("texture_atlas_tune", tune.clone(), &mut blobs).unwrap();
        assert_eq!(out["labels"].as_array().unwrap().len(), 16);
        assert!(BlobHandle::from_value(&out["blob"]).is_some());
        let out = run("texture_atlas_tune", with(tune.clone(), json!({"want_labels": false})), &mut blobs).unwrap();
        assert!(out["labels"].is_null());
        let err = run("texture_atlas_tune", with(tune.clone(), json!({"preset": []})), &mut blobs).unwrap_err();
        assert!(err.message.contains("at least one colour"), "{}", err.message);
        let err = run("texture_atlas_tune", without(tune, "dither_band"), &mut blobs).unwrap_err();
        assert!(err.message.contains("'dither_band'"), "{}", err.message);
    }

}
