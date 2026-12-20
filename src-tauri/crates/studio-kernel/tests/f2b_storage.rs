//! Pinned app-layer file policy cases at the native broker boundary.

use polysprite_studio_kernel::storage::{
    rebuild_zip, type_problem, Broker, MotwMode, DATA_TYPES, EXPORTS_MAX_FILE, NEVER_TYPES,
};
use std::fs;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use zip::{write::SimpleFileOptions, ZipWriter};

const MZ: &[u8] = b"MZ\x90\x00\x03\x00\x00\x00";
const RUNNABLE: &[&str] = &[
    "payload.exe",
    "setup.msi",
    "go.bat",
    "run.cmd",
    "x.com",
    "s.ps1",
    "m.psm1",
    "x.vbs",
    "x.js",
    "x.jse",
    "x.wsf",
    "x.hta",
    "shortcut.lnk",
    "site.url",
    "screen.scr",
    "lib.dll",
    "x.cpl",
    "x.reg",
    "app.jar",
    "autorun.inf",
    "install.inf",
    "macro.docm",
    "sheet.xlsm",
    "deck.pptm",
    "script.py",
    "run.sh",
    "bundle.app",
];

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "f2b-storage-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn data(&self) -> Broker {
        Broker::plugin_data(&self.0, "probe").unwrap()
    }

    fn exports(&self) -> Broker {
        Broker::exports(&self.0.join("exports"))
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in entries {
        archive
            .start_file(*name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(bytes).unwrap();
    }
    archive.finish().unwrap().into_inner()
}

fn refused(broker: &Broker, names: &[&str], bytes: &[u8]) {
    for name in names {
        assert!(broker.write(name, bytes).is_err(), "accepted {name:?}");
    }
}

#[test]
fn test_where_marking_fails_only_plain_data_reaches_exports() {
    let workspace = Workspace::new();
    let exports = workspace
        .exports()
        .with_motw_mode(MotwMode::SimulateUnsupported);
    for (name, data) in [
        ("doc.xml", b"<x/>".to_vec()),
        ("game.zip", zip(&[("player.gd", b"fixture")])),
        ("site.zip", zip(&[("index.html", b"fixture")])),
    ] {
        let error = exports.write(name, &data).unwrap_err();
        assert!(
            error.message.contains("can't mark files there"),
            "{error:?}"
        );
        assert!(!workspace.0.join("exports").join(name).exists());
    }
    exports.write("sheet.png", b"x").unwrap();
    exports.write("art.zip", &zip(&[("a.png", b"x")])).unwrap();
    let mut names: Vec<_> = fs::read_dir(workspace.0.join("exports"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["art.zip", "sheet.png"]);
}

#[test]
fn test_runnable_types_are_refused_in_data() {
    refused(&Workspace::new().data(), RUNNABLE, MZ);
}

#[test]
fn test_runnable_types_are_refused_in_exports() {
    refused(&Workspace::new().exports(), RUNNABLE, MZ);
}

#[test]
fn test_double_extension_is_judged_by_the_real_last_extension() {
    refused(
        &Workspace::new().data(),
        &[
            "a.png.exe",
            "image.png.bat",
            "model.glb.cmd",
            "doc.txt.lnk",
            "photo.jpg.scr",
        ],
        MZ,
    );
}

#[test]
fn test_reserved_device_names_are_refused() {
    refused(
        &Workspace::new().data(),
        &[
            "CON.png", "NUL", "PRN.txt", "AUX.json", "COM1.png", "LPT1.glb", "nul", "con.json",
        ],
        b"x",
    );
}

#[test]
fn test_trailing_dot_or_space_is_refused() {
    refused(
        &Workspace::new().data(),
        &["a.png.", "a.png ", "trailing. ", "dir./a.png"],
        b"x",
    );
}

#[test]
fn test_alternate_data_stream_names_are_refused() {
    refused(
        &Workspace::new().data(),
        &[
            "name.png:evil.exe",
            "a.png::$DATA",
            "stream.png:Zone.Identifier",
        ],
        MZ,
    );
}

#[test]
fn test_path_escapes_are_refused() {
    refused(
        &Workspace::new().data(),
        &[
            "../escape.png",
            r"..\escape.png",
            "sub/../x.png",
            "a/../../b.png",
            "C:/abs.png",
            r"C:\abs.png",
            "/abs.png",
            r"\\server\share\x.png",
            "x\0.png",
        ],
        b"x",
    );
}

#[test]
fn test_hidden_files_are_refused() {
    refused(
        &Workspace::new().data(),
        &[".hidden.png", ".a/b.png", "sub/.hidden.png"],
        b"x",
    );
}

#[test]
fn test_private_cache_type_only_in_data_not_exports() {
    let root = Workspace::new();
    assert_eq!(root.data().write("c.dat", b"x").unwrap(), "c.dat");
    refused(&root.exports(), &["c.dat"], b"x");
}

#[test]
fn test_a_zip_carrying_a_runnable_entry_is_refused() {
    let root = Workspace::new();
    let exports = root.exports();
    for entry in [
        "payload.exe",
        "EVIL.EXE",
        "run.Bat",
        "x.LNK",
        "autorun.inf",
        "AUTORUN.INF",
        "setup.msi",
        "macro.docm",
        "x.scr",
        "x.cpl",
    ] {
        refused(
            &exports,
            &["bundle.zip"],
            &zip(&[("readme.txt", b"ok"), (entry, b"x")]),
        );
    }
}

#[test]
fn test_a_zip_entry_that_escapes_its_folder_is_refused() {
    let root = Workspace::new();
    let exports = root.exports();
    for entry in ["../escape.png", "a/../b.png", "C:/x.png", "/abs.png"] {
        refused(&exports, &["b.zip"], &zip(&[(entry, b"x")]));
    }
}

#[test]
fn test_a_zip_with_web_or_engine_files_is_marked() {
    for (name, value) in [
        ("index.html", b"<b>".as_slice()),
        ("scene.tscn", b"x".as_slice()),
    ] {
        let data = zip(&[(name, value), ("a.png", b"x")]);
        assert!(
            rebuild_zip("b.zip", &data, EXPORTS_MAX_FILE).unwrap().1,
            "{name}"
        );
    }
}

#[test]
fn test_a_zip_whose_local_header_names_another_file_is_rejected() {
    let mut data = zip(&[("a.png", b"x")]);
    let offset = data
        .windows(5)
        .position(|window| window == b"a.png")
        .unwrap();
    data[offset..offset + 5].copy_from_slice(b"b.pn\0");
    data.extend_from_slice(b"trailing-junk");
    assert!(rebuild_zip("b.zip", &data, EXPORTS_MAX_FILE).is_err());
}

#[test]
fn test_write_allowlist_covers_common_art_formats() {
    for name in [
        "tex.exr",
        "sky.hdr",
        "tex.dds",
        "tex.ktx2",
        "scene.usdz",
        "part.3mf",
        "take.flac",
        "preview.mp4",
    ] {
        assert_eq!(type_problem(name, false, false, false), None, "{name}");
    }
    assert!(type_problem("scene.blend", false, false, false).is_some());
    assert!(type_problem("LICENSE", false, false, false).is_some());
    assert!(!DATA_TYPES
        .iter()
        .any(|extension| NEVER_TYPES.contains(extension)));
}

#[test]
fn test_broker_refuses_names_that_could_leave_the_folder() {
    let workspace = Workspace::new();
    refused(
        &workspace.data(),
        &[
            "../x",
            "/abs.txt",
            "C:/x.txt",
            ".hidden",
            "a/.b",
            "con.txt",
            "a/b/c/d/e.txt",
            &"x".repeat(101),
            "trail.",
            r"a\b.txt",
            "",
            "sp ace.txt",
        ],
        b"x",
    );
}

#[test]
fn test_broker_limits() {
    let workspace = Workspace::new();
    let broker = workspace.data().with_limits(10, Some(25), Some(3));
    let ten = b"0123456789";
    broker.write("a.bin", ten).unwrap();
    assert!(broker
        .write("big.bin", &[b'x'; 11])
        .unwrap_err()
        .message
        .contains("bigger than"));
    broker.write("b.bin", ten).unwrap();
    assert!(broker
        .write("c.bin", ten)
        .unwrap_err()
        .message
        .contains("more than"));
    broker.write("a.bin", b"01").unwrap();
    broker.write("c.bin", ten).unwrap();
    assert!(broker
        .write("d.bin", b"0")
        .unwrap_err()
        .message
        .contains("already hold 3"));
    assert_eq!(broker.list(), ["a.bin", "b.bin", "c.bin"]);
    assert!(broker.delete("a.bin").unwrap());
    assert!(!broker.delete("a.bin").unwrap());
}
