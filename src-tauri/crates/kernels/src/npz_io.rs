//! Minimal pure-Rust NumPy `.npy` / `.npz` reader & writer (using existing `zip` + `half` crates)
//! plus crash-safe atomic file writing, for the sidecars
//! (`hp_knife.npz`, `paint_layer.npz`, `sculpt_layer.npz`, `removed_parts.npz`).

use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::Path;

use half::f16;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

const NPY_MAGIC: &[u8] = b"\x93NUMPY";

#[derive(Clone, Debug)]
pub struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Crash-safe atomic write; see [`super::fsio::atomic_write_bytes`] (never deletes the old file).
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<(), String> {
    super::fsio::atomic_write_bytes(path, data)
}

fn parse_header_dict(hdr: &str) -> Result<(String, Vec<usize>), String> {
    // Parse {'descr': '<f4', 'fortran_order': False, 'shape': (10, 3), }
    let descr = {
        let key = "'descr':";
        let i = hdr.find(key).ok_or("npy header missing descr")? + key.len();
        let rest = hdr[i..].trim_start();
        let q = rest.chars().next().ok_or("npy bad descr")?;
        let rest2 = &rest[1..];
        let end = rest2.find(q).ok_or("npy unterminated descr")?;
        rest2[..end].to_string()
    };
    let shape = {
        let key = "'shape':";
        let i = hdr.find(key).ok_or("npy header missing shape")? + key.len();
        let rest = hdr[i..].trim_start();
        let lp = rest.find('(').ok_or("npy missing shape '('")?;
        let rp = rest[lp + 1..].find(')').ok_or("npy missing shape ')'")?;
        let inner = rest[lp + 1..lp + 1 + rp].trim();
        let mut dims = Vec::new();
        if !inner.is_empty() {
            for part in inner.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    dims.push(p.parse::<usize>().map_err(|e| format!("npy shape dim: {}", e))?);
                }
            }
        }
        dims
    };
    Ok((descr, shape))
}

pub fn decode_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        return Err("not a valid .npy stream".into());
    }
    let major = bytes[6];
    let (hdr_len, data_off) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated npy v2 header".into());
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        }
        _ => return Err(format!("unsupported npy version {}", major)),
    };
    if data_off + hdr_len > bytes.len() {
        return Err("truncated npy header body".into());
    }
    let hdr = std::str::from_utf8(&bytes[data_off..data_off + hdr_len])
        .map_err(|e| format!("npy header utf8: {}", e))?;
    let (descr, shape) = parse_header_dict(hdr)?;
    Ok(NpyArray {
        descr,
        shape,
        data: bytes[data_off + hdr_len..].to_vec(),
    })
}

pub fn encode_npy(descr: &str, shape: &[usize], raw_data: &[u8]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape_str
    );
    // Pad header so 10 + hdr_len (v1) or 12 + hdr_len (v2) is a multiple of 64 bytes
    let use_v2 = dict.len() + 1 > 65000;
    let prefix_len = if use_v2 { 12 } else { 10 };
    while (prefix_len + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let hdr_bytes = dict.as_bytes();
    let mut out = Vec::with_capacity(prefix_len + hdr_bytes.len() + raw_data.len());
    out.extend_from_slice(NPY_MAGIC);
    if use_v2 {
        out.push(2);
        out.push(0);
        out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    } else {
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(hdr_bytes.len() as u16).to_le_bytes());
    }
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(raw_data);
    out
}

impl NpyArray {
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, String> {
        match self.descr.as_str() {
            "<f4" | "=f4" | "f4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "<f8" | "=f8" | "f8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect()),
            "<f2" | "=f2" | "f2" => Ok(self
                .data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => Err(format!("expected float npy, got {}", other)),
        }
    }

    pub fn as_f64_vec(&self) -> Result<Vec<f64>, String> {
        match self.descr.as_str() {
            "<f8" | "=f8" | "f8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect()),
            "<f4" | "=f4" | "f4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect()),
            "<f2" | "=f2" | "f2" => Ok(self
                .data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f64())
                .collect()),
            other => Err(format!("expected float npy, got {}", other)),
        }
    }

    pub fn as_i32_scalar(&self) -> Result<i32, String> {
        match self.descr.as_str() {
            "<i4" | "=i4" | "i4" if self.data.len() >= 4 => {
                Ok(i32::from_le_bytes([self.data[0], self.data[1], self.data[2], self.data[3]]))
            }
            "<i8" | "=i8" | "i8" if self.data.len() >= 8 => {
                Ok(i64::from_le_bytes(self.data[0..8].try_into().unwrap()) as i32)
            }
            other => Err(format!("expected int scalar npy, got {}", other)),
        }
    }

    pub fn as_indices(&self) -> Result<Vec<i64>, String> {
        let data = &self.data;
        match self.descr.trim_start_matches(['<', '|', '=']) {
            "i8" => Ok(data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            "i4" => Ok(data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            "i2" => Ok(data.chunks_exact(2).map(|c| i16::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            "u4" => Ok(data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            "u2" => Ok(data.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            other => Err(format!("expected integer indices, got {other}")),
        }
    }

    pub fn as_u8_vec(&self) -> Result<Vec<u8>, String> {
        match self.descr.as_str() {
            "|u1" | "u1" | "|b1" | "b1" => Ok(self.data.clone()),
            other => Err(format!("expected u8/bool npy, got {}", other)),
        }
    }

    pub fn as_bool_vec(&self) -> Result<Vec<bool>, String> {
        match self.descr.as_str() {
            "|b1" | "b1" | "|u1" | "u1" => Ok(self.data.iter().map(|&b| b != 0).collect()),
            other => Err(format!("expected bool npy, got {}", other)),
        }
    }

    pub fn as_string(&self) -> Result<String, String> {
        if self.descr.starts_with("<U") || self.descr.starts_with("=U") {
            let mut s = String::new();
            for ch in self.data.chunks_exact(4) {
                let cp = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if cp == 0 {
                    break;
                }
                if let Some(c) = char::from_u32(cp) {
                    s.push(c);
                }
            }
            Ok(s)
        } else if self.descr.starts_with("|S") || self.descr.starts_with("S") {
            let end = self.data.iter().position(|&b| b == 0).unwrap_or(self.data.len());
            String::from_utf8(self.data[..end].to_vec()).map_err(|e| e.to_string())
        } else {
            Err(format!("expected string npy, got {}", self.descr))
        }
    }
}

pub fn npy_from_f32(vals: &[f32], shape: &[usize]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_npy("<f4", shape, &raw)
}

pub fn npy_from_f16_from_f32(vals: &[f32], shape: &[usize]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    encode_npy("<f2", shape, &raw)
}

pub fn npy_from_f64(vals: &[f64], shape: &[usize]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_npy("<f8", shape, &raw)
}

pub fn npy_from_i32_scalar(val: i32) -> Vec<u8> {
    encode_npy("<i4", &[], &val.to_le_bytes())
}

pub fn npy_from_u8(vals: &[u8], shape: &[usize]) -> Vec<u8> {
    encode_npy("|u1", shape, vals)
}

pub fn npy_from_bool(vals: &[bool], shape: &[usize]) -> Vec<u8> {
    let raw: Vec<u8> = vals.iter().map(|&b| if b { 1 } else { 0 }).collect();
    encode_npy("|b1", shape, &raw)
}

pub fn npy_from_string(s: &str) -> Vec<u8> {
    let chars: Vec<u32> = s.chars().map(|c| c as u32).collect();
    let n = chars.len().max(1);
    let mut raw = Vec::with_capacity(n * 4);
    for cp in &chars {
        raw.extend_from_slice(&cp.to_le_bytes());
    }
    if chars.is_empty() {
        raw.extend_from_slice(&0u32.to_le_bytes());
    }
    encode_npy(&format!("<U{}", n), &[], &raw)
}

/// Read all `.npy` members from an `.npz` file into a map keyed without the `.npy` suffix.
pub fn read_npz(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    read_npz_bytes(&bytes)
}

pub fn read_npz_bytes(bytes: &[u8]) -> Result<HashMap<String, NpyArray>, String> {
    read_npz_bytes_capped(bytes, MAX_NPZ_UNPACKED_BYTES, None).map(|(arrays, _)| arrays)
}

/// Read numeric members and selected metadata files using one shared unpacking limit.
pub fn read_npz_with_members(
    bytes: &[u8], members: &[String],
) -> Result<(HashMap<String, NpyArray>, HashMap<String, Vec<u8>>), String> {
    read_npz_bytes_capped(bytes, MAX_NPZ_UNPACKED_BYTES, Some(members))
}

/// Most bytes all members of one `.npz` may unpack to. The sizes a zip declares are not trusted: a member
/// that inflates past what is left of this is refused instead of read (a decompression bomb stops here).
pub const MAX_NPZ_UNPACKED_BYTES: u64 = 512 * 1024 * 1024;

fn read_npz_bytes_capped(
    bytes: &[u8], cap: u64, members: Option<&[String]>,
) -> Result<(HashMap<String, NpyArray>, HashMap<String, Vec<u8>>), String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))
        .map_err(|e| format!("open npz zip: {}", e))?;
    let mut out = HashMap::new();
    let mut extra = HashMap::new();
    let mut unpacked = 0u64;
    for i in 0..archive.len() {
        let mut file = archive.by_index(i).map_err(|e| format!("npz entry: {}", e))?;
        let name = file.name().to_string();
        let base = name.strip_suffix(".npy");
        if let Some(members) = members {
            if members.contains(&name) {
                extra.insert(name.clone(), read_npz_member(&mut file, &name, cap, &mut unpacked)?);
                continue;
            }
            if base.is_none() {
                continue;
            }
        }
        let key = base.unwrap_or(&name).to_string();
        let buf = read_npz_member(&mut file, &name, cap, &mut unpacked)?;
        let arr = decode_npy(&buf)?;
        out.insert(key, arr);
    }
    Ok((out, extra))
}

/// Unpack one `.npz` member, counting it into `unpacked`; refused once the archive passes `cap` bytes.
pub(crate) fn read_npz_member(src: impl Read, name: &str, cap: u64, unpacked: &mut u64) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    src.take(cap - *unpacked + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {}: {}", name, e))?;
    *unpacked += buf.len() as u64;
    if *unpacked > cap {
        return Err(format!("The npz archive unpacks to more than {} MB.", (cap / (1024 * 1024)).max(1)));
    }
    Ok(buf)
}

/// Encode a set of `(key, encoded_npy_bytes)` entries into an in-memory `.npz` zip byte vector.
pub fn write_npz_bytes(entries: &[(&str, Vec<u8>)], compressed: bool) -> Result<Vec<u8>, String> {
    let files = entries.iter().map(|(name, bytes)| {
        let name = if name.ends_with(".npy") { (*name).to_owned() } else { format!("{name}.npy") };
        (name, bytes.as_slice())
    }).collect::<Vec<_>>();
    write_zip_members(files.iter().map(|(name, bytes)| (name.as_str(), *bytes)), compressed)
}

pub fn write_zip_members<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a [u8])>, compressed: bool,
) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut buf);
        let opts = SimpleFileOptions::default().compression_method(if compressed {
            CompressionMethod::Deflated
        } else {
            CompressionMethod::Stored
        });
        for (name, bytes) in files {
            zw.start_file(name, opts)
                .map_err(|e| format!("npz start {}: {}", name, e))?;
            zw.write_all(bytes)
                .map_err(|e| format!("npz write {}: {}", name, e))?;
        }
        zw.finish().map_err(|e| format!("npz finish: {}", e))?;
    }
    Ok(buf.into_inner())
}

/// Write a set of `(key, encoded_npy_bytes)` entries atomically into an `.npz` file.
pub fn write_npz(path: &Path, entries: &[(&str, Vec<u8>)], compressed: bool) -> Result<(), String> {
    let bytes = write_npz_bytes(entries, compressed)?;
    atomic_write_bytes(path, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_npz_roundtrip() {
        let tmp = std::env::temp_dir().join("ps_test_npz_io.npz");
        let pts = vec![1.0f32, 2.0, 3.0, -4.5, 5.5, 6.5];
        let flags = vec![true, false];
        let text = r#"[{"gap":0.012}]"#;
        write_npz(
            &tmp,
            &[
                ("pos", npy_from_f32(&pts, &[2, 3])),
                ("paint", npy_from_bool(&flags, &[2])),
                ("cuts", npy_from_string(text)),
                ("octree", npy_from_i32_scalar(384)),
            ],
            true,
        )
        .unwrap();
        let loaded = read_npz(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded["pos"].as_f32_vec().unwrap(), pts);
        assert_eq!(loaded["paint"].as_bool_vec().unwrap(), flags);
        assert_eq!(loaded["cuts"].as_string().unwrap(), text);
        assert_eq!(loaded["octree"].as_i32_scalar().unwrap(), 384);
    }

    /// A deflated `.npz` whose members inflate to `sizes` bytes each but whose headers all claim 16.
    fn lying_npz(sizes: &[usize]) -> Vec<u8> {
        let members: Vec<(String, Vec<u8>)> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| (format!("m{i}"), npy_from_u8(&vec![0u8; n], &[n])))
            .collect();
        let entries: Vec<(&str, Vec<u8>)> = members.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let mut zip = write_npz_bytes(&entries, true).unwrap();
        let lie = 16u32.to_le_bytes();
        let mut i = 0;
        while i + 4 <= zip.len() {
            match &zip[i..i + 4] {
                b"PK\x03\x04" => zip[i + 22..i + 26].copy_from_slice(&lie),
                b"PK\x01\x02" => zip[i + 24..i + 28].copy_from_slice(&lie),
                _ => {}
            }
            i += 1;
        }
        zip
    }

    #[test]
    fn npz_members_are_read_only_up_to_the_cap_whatever_the_zip_declares() {
        let one = lying_npz(&[64 * 1024]);
        let mut archive = ZipArchive::new(Cursor::new(&one[..])).unwrap();
        assert_eq!(archive.by_index(0).unwrap().size(), 16, "the fixture must lie about its size");
        let err = read_npz_bytes_capped(&one, 4096, None).unwrap_err();
        assert!(err.contains("unpacks to more than"), "{err}");

        // Members under the cap one by one still count together.
        let two = lying_npz(&[3000, 3000]);
        assert!(read_npz_bytes_capped(&two, 4096, None).unwrap_err().contains("unpacks to more than"));
        assert_eq!(read_npz_bytes_capped(&two, 8192, None).unwrap().0.len(), 2);
    }
}
