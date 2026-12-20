fn main() {
    println!("cargo:rustc-check-cfg=cfg(polysprite_cef)");
    println!("cargo:rerun-if-changed=icons");
    println!("cargo:rerun-if-changed=tauri.conf.json");
    println!("cargo:rerun-if-changed=windows-app-manifest.xml");
    // sd.cpp is linked by crates/gpu (its build.rs); this one only runs the Tauri build step.
    #[cfg(feature = "gui")]
    {
        let windows = tauri_build::WindowsAttributes::new().app_manifest(include_str!("windows-app-manifest.xml"));
        tauri_build::try_build(tauri_build::Attributes::new().windows_attributes(windows))
            .expect("the Tauri build step failed");
    }
}
