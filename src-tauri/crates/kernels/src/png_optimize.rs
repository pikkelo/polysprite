//! Lossless PNG optimisation (oxipng): the same picture in fewer bytes.

use crate::error::KernelError;

/// The largest PNG `optimize_png` takes, and the most pixel bytes it decodes.
pub const MAX_OPTIMIZE_BYTES: usize = 256 << 20;

/// Make PNG bytes smaller without changing a pixel. `level` 0 (fastest) to 6 (smallest). Never returns
/// more bytes than it was given. An invalid-input error when `png` isn't a PNG it can read, is over
/// `MAX_OPTIMIZE_BYTES`, or `level` is out of range.
pub fn optimize_png(png: &[u8], level: u8) -> Result<Vec<u8>, KernelError> {
    if level > 6 {
        return Err(KernelError::invalid(format!("optimize_png(): level must be 0 to 6, got {level}")));
    }
    if png.len() > MAX_OPTIMIZE_BYTES {
        return Err(KernelError::invalid(format!(
            "optimize_png(): the PNG is over {} MiB",
            MAX_OPTIMIZE_BYTES >> 20
        )));
    }
    let mut opts = oxipng::Options::from_preset(level);
    opts.max_decompressed_size = Some(MAX_OPTIMIZE_BYTES);
    let out = oxipng::optimize_from_memory(png, &opts)
        .map_err(|e| KernelError::invalid(format!("optimize_png(): {e}")))?;
    Ok(if out.len() < png.len() { out } else { png.to_vec() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, ImageFormat, Rgba};
    use std::io::Cursor;

    fn encode_fast(img: &ImageBuffer<Rgba<u16>, Vec<u16>>) -> Vec<u8> {
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    fn picture() -> ImageBuffer<Rgba<u16>, Vec<u16>> {
        // 16-bit with values an 8-bit copy can't hold, plus flat areas that compress well.
        ImageBuffer::from_fn(64, 48, |x, y| {
            let band = (y / 12) as u16;
            Rgba([band * 9000 + 257, (x as u16 / 16) * 4099 + 3, 1234, if x < 8 { 0 } else { 65535 }])
        })
    }

    #[test]
    fn smaller_and_pixel_identical_at_every_level() {
        let src = picture();
        let png = encode_fast(&src);
        for level in 0..=6u8 {
            let out = optimize_png(&png, level).unwrap();
            assert!(out.len() <= png.len(), "level {level}: {} > {}", out.len(), png.len());
            let back = image::load_from_memory(&out).unwrap().to_rgba16();
            assert_eq!(back.dimensions(), src.dimensions());
            assert!(back.pixels().eq(src.pixels()), "level {level}: a pixel changed");
        }
    }

    #[test]
    fn never_larger_than_the_input() {
        let png = encode_fast(&picture());
        let best = optimize_png(&png, 6).unwrap();
        let again = optimize_png(&best, 0).unwrap();
        assert!(again.len() <= best.len());
    }

    #[test]
    fn refuses_bad_level_and_non_png() {
        let png = encode_fast(&picture());
        assert!(optimize_png(&png, 7).unwrap_err().message.contains("level must be 0 to 6, got 7"));
        let err = optimize_png(b"not a png", 2).unwrap_err();
        assert_eq!(err.kind, crate::error::KernelErrorKind::InvalidInput);
    }
}
