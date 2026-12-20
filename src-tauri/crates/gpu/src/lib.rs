//! Polysprite's GPU side: the `--infer-worker` HTTP server, the sd.cpp FFI (Anima on Vulkan/Metal)
//! SkinTokens sharing the static GGML runtime, and Hunyuan3D on ONNX Runtime. The CPU maths it uses (bake, raster, marching cubes, MV-Paint
//! pre/post-processing) lives in `polysprite_kernels`.

pub mod accel;
pub mod hy3d;
pub mod devices;
#[cfg(feature = "llm")]
pub mod llm;
pub mod model_check;
pub mod onnx_plugin;
pub mod ort_env;
pub mod ref_kv;
pub mod sd_ffi;
pub mod sigmas;
pub mod skintokens;
pub mod worker;

// Style LoRA preprocessing runs entirely on the CPU, independently of the GPU FFI tests.
#[cfg(test)]
mod lora_file_tests {
    use super::sd_ffi::ensure_split_style_lora;

    #[test]
    fn test_ensure_split_style_lora_scales_self_attn_only() {
        // Synthetic Kohya + Diffusers hybrid safetensors:
        //   1. `lora_unet_blocks_0_self_attn_q_proj` with BF16 `.alpha = 16.0` -> scaled to `5.6`
        //   2. `lora_unet_blocks_0_mlp_layer1` with BF16 `.alpha = 16.0` -> untouched `16.0`
        //   3. `blocks.1.self_attn.v_proj.lora_down.weight` WITHOUT `.alpha` (rank=8) -> synthesized `2.8`
        let mut payload = Vec::new();
        let push_bf16 = |buf: &mut Vec<u8>, v: f32| -> (usize, usize) {
            let s = buf.len();
            buf.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            (s, buf.len())
        };
        let push_zeros = |buf: &mut Vec<u8>, n: usize| -> (usize, usize) {
            let s = buf.len();
            buf.resize(s + n, 0u8);
            (s, buf.len())
        };
        let a_sa = push_bf16(&mut payload, 16.0);
        let d_sa = push_zeros(&mut payload, 16 * 4 * 2);
        let a_mlp = push_bf16(&mut payload, 16.0);
        let d_mlp = push_zeros(&mut payload, 16 * 4 * 2);
        let d_imp = push_zeros(&mut payload, 8 * 4 * 2);

        let hdr = serde_json::json!({
            "lora_unet_blocks_0_self_attn_q_proj.alpha": {"dtype": "BF16", "shape": [], "data_offsets": [a_sa.0, a_sa.1]},
            "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": {"dtype": "BF16", "shape": [16, 4], "data_offsets": [d_sa.0, d_sa.1]},
            "lora_unet_blocks_0_mlp_layer1.alpha": {"dtype": "BF16", "shape": [], "data_offsets": [a_mlp.0, a_mlp.1]},
            "lora_unet_blocks_0_mlp_layer1.lora_down.weight": {"dtype": "BF16", "shape": [16, 4], "data_offsets": [d_mlp.0, d_mlp.1]},
            "blocks.1.self_attn.v_proj.lora_down.weight": {"dtype": "BF16", "shape": [8, 4], "data_offsets": [d_imp.0, d_imp.1]},
        });
        let mut hb = serde_json::to_vec(&hdr).unwrap();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let dir = std::env::temp_dir().join(format!("ps_test_lora_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("test_style.safetensors");
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hb);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(&src, &file_bytes).unwrap();

        let out_p = ensure_split_style_lora(src.to_str().unwrap(), 0.35).expect("split style lora");
        let out_raw = std::fs::read(&out_p).unwrap();
        let out_hlen = u64::from_le_bytes(out_raw[0..8].try_into().unwrap()) as usize;
        let out_hdr: serde_json::Value = serde_json::from_slice(&out_raw[8..8 + out_hlen]).unwrap();
        let base = 8 + out_hlen;
        let read_f32_scalar = |key: &str| -> f32 {
            let offs = out_hdr[key]["data_offsets"].as_array().unwrap();
            let s0 = offs[0].as_u64().unwrap() as usize;
            f32::from_le_bytes(out_raw[base + s0..base + s0 + 4].try_into().unwrap())
        };
        assert!((read_f32_scalar("lora_unet_blocks_0_self_attn_q_proj.alpha") - 5.6).abs() < 1e-4);
        assert!((read_f32_scalar("blocks.1.self_attn.v_proj.alpha") - 2.8).abs() < 1e-4);
        let mlp_offs = out_hdr["lora_unet_blocks_0_mlp_layer1.alpha"]["data_offsets"].as_array().unwrap();
        let m0 = mlp_offs[0].as_u64().unwrap() as usize;
        let mlp_val = half::bf16::from_le_bytes([out_raw[base + m0], out_raw[base + m0 + 1]]).to_f32();
        assert!((mlp_val - 16.0).abs() < 1e-4);
        let _ = std::fs::remove_file(&out_p);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incomplete_lora_returns_an_error() {
        let dir = std::env::temp_dir().join(format!("ps_incomplete_lora_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("partial.safetensors");
        let header = br#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header);
        std::fs::write(&path, file).unwrap();
        let result = ensure_split_style_lora(path.to_str().unwrap(), 0.35);
        // model_check refuses the truncated file before the split reads it.
        assert!(result.unwrap_err().contains("is damaged or isn't a kind of model file"));
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
