//! Links the statically built stable-diffusion.cpp (and ggml) into whatever uses this crate.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=POLYSPRITE_SDCPP_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // crates/gpu -> src-tauri -> repo root
    let repo_root = manifest_dir.ancestors().nth(3).unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    let sd_build = if let Ok(p) = env::var("POLYSPRITE_SDCPP_BUILD_DIR") {
        PathBuf::from(p)
    } else if target_os == "windows" {
        repo_root.join("third_party").join("sd.cpp").join("build-win-vk")
    } else if target_os == "macos" {
        repo_root.join("third_party").join("sd.cpp").join("build-macos-metal")
    } else {
        repo_root.join("third_party").join("sd.cpp").join("build-linux-vk")
    };

    let rig_build = env::var_os("POLYSPRITE_SKINTOKENS_BUILD_DIR")
        .map(PathBuf::from)
        .expect("Resolve POLYSPRITE_SKINTOKENS_BUILD_DIR with scripts/native_cache.py; use the repository build/test entry points.");
    assert!(rig_build.join("artifact.json").is_file(), "Static rigging artifact has no provenance manifest; run scripts/build_skintokens.py.");
    println!("cargo:rerun-if-changed={}", rig_build.join("artifact.json").display());
    let native = rig_build.join("native");
    let ggml_build = native.join("ggml/src");
    println!("cargo:rerun-if-env-changed=POLYSPRITE_SKINTOKENS_BUILD_DIR");
    println!("cargo:rustc-link-search=native={}", sd_build.display());
    println!("cargo:rustc-link-search=native={}", native.display());
    println!("cargo:rustc-link-search=native={}", ggml_build.display());
    let rig_lib = native.join(if target_os == "windows" { "skintokens.lib" } else { "libskintokens.a" });
    assert!(rig_lib.is_file(), "Build the static rigging libraries with scripts/build_skintokens.py first.");
    println!("cargo:rerun-if-changed={}", rig_lib.display());
    println!("cargo:rerun-if-changed={}", rig_build.join("revision.txt").display());
    println!("cargo:rustc-link-lib=static=skintokens");
    if cfg!(feature = "llm") {
        // libllama (with the language-model shim) is built against the same static GGML.
        let llm_lib = native.join(if target_os == "windows" { "llama.lib" } else { "libllama.a" });
        assert!(llm_lib.is_file(), "Build the static language-model library with scripts/build_skintokens.py first.");
        println!("cargo:rerun-if-changed={}", llm_lib.display());
        println!("cargo:rustc-link-lib=static=llama");
    }
    let sd_lib_file = if target_os == "windows" {
        sd_build.join("stable-diffusion.lib")
    } else {
        sd_build.join("libstable-diffusion.a")
    };
    println!("cargo:rerun-if-changed={}", sd_lib_file.display());

    if target_os == "macos" {
        println!(
            "cargo:rustc-link-search=native={}",
            ggml_build.join("ggml-metal").display()
        );
        println!("cargo:rustc-link-lib=static=stable-diffusion");
        println!("cargo:rustc-link-lib=static=ggml");
        println!("cargo:rustc-link-lib=static=ggml-metal");
        println!("cargo:rustc-link-lib=static=ggml-cpu");
        println!("cargo:rustc-link-lib=static=ggml-base");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!(
            "cargo:rustc-link-search=native={}",
            ggml_build.join("ggml-vulkan").display()
        );
        if target_os == "windows" {
            let vk_sdk = env::var("VULKAN_SDK")
                .map(PathBuf::from)
                .ok()
                .filter(|p| p.join("Lib").join("vulkan-1.lib").is_file())
                .expect("Set VULKAN_SDK to an installed SDK containing Lib/vulkan-1.lib; see docs/SETUP.md.");
            println!("cargo:rustc-link-search=native={}", vk_sdk.join("Lib").display());
            println!("cargo:rustc-link-lib=static=stable-diffusion");
            println!("cargo:rustc-link-lib=static=ggml");
            println!("cargo:rustc-link-lib=static=ggml-vulkan");
            println!("cargo:rustc-link-lib=static=ggml-cpu");
            println!("cargo:rustc-link-lib=static=ggml-base");
            println!("cargo:rustc-link-lib=dylib=vulkan-1");
            println!("cargo:rustc-link-lib=dylib=vcomp");
            println!("cargo:rustc-link-lib=dylib=advapi32");
        } else {
            let webm_dir = sd_build.join("thirdparty").join("libwebm");
            let webp_dir = sd_build.join("thirdparty").join("libwebp");
            if webm_dir.join("libwebm.a").is_file() {
                println!("cargo:rustc-link-search=native={}", webm_dir.display());
            }
            if webp_dir.join("libwebp.a").is_file() {
                println!("cargo:rustc-link-search=native={}", webp_dir.display());
            }
            println!("cargo:rustc-link-lib=static=stable-diffusion");
            if webm_dir.join("libwebm.a").is_file() {
                println!("cargo:rustc-link-lib=static=webm");
            }
            if webp_dir.join("libwebpdemux.a").is_file() {
                println!("cargo:rustc-link-lib=static=webpdemux");
            }
            if webp_dir.join("libwebp.a").is_file() {
                println!("cargo:rustc-link-lib=static=webp");
            }
            if webp_dir.join("libsharpyuv.a").is_file() {
                println!("cargo:rustc-link-lib=static=sharpyuv");
            }
            println!("cargo:rustc-link-lib=static=ggml");
            println!("cargo:rustc-link-lib=static=ggml-vulkan");
            println!("cargo:rustc-link-lib=static=ggml-cpu");
            println!("cargo:rustc-link-lib=static=ggml-base");
            println!("cargo:rustc-link-lib=dylib=vulkan");
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=gomp");
        }
    }
}
