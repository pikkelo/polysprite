fn main() {
    println!("cargo:rustc-check-cfg=cfg(polysprite_cef)");
    println!("cargo:rustc-cfg=polysprite_cef");
    // The desktop app's tauri.conf.json, capabilities and icons (one folder up) are this shell's too.
    std::env::set_current_dir("..").expect("the src-tauri folder");
    println!("cargo:rerun-if-changed=../tauri.conf.json");
    println!("cargo:rerun-if-changed=../capabilities");
    println!("cargo:rerun-if-changed=../permissions");
    println!("cargo:rerun-if-changed=../icons");
    tauri_build::build()
}
