"""Persistent SkinTokens, libllama and shared GGML artifacts, verified by source identity and complete file checksums."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from native_artifacts import digest, main_checkout, read_manifest

SPIRV_CONFIG = "SPIRV-HeadersConfig.cmake"


def spirv_headers_dir(sdk):
    for config in Path(sdk).rglob(SPIRV_CONFIG):
        if config.is_file():
            return config.parent
    raise SystemExit(f"Cannot find {SPIRV_CONFIG} under VULKAN_SDK={sdk}")


def source_identity(root, llm=False):
    root = Path(root)
    paths = [root / "scripts/build_skintokens.py", root / "src-tauri/crates/gpu/src/skintokens.cpp",
             root / "src-tauri/crates/gpu/src/devices.cpp", root / "tests/gpu/skintokens_precision.cpp"]
    paths.extend(sorted((root / "third_party/patches").glob("skintokens*.patch")))
    paths.append(root / "third_party/patches/ggml_skintokens_precision.patch")
    if llm:
        paths.append(root / "src-tauri/crates/gpu/src/llm.cpp")
        paths.append(root / "third_party/patches/llama_qwen4_tokenizer.patch")
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def cache_root(root, env):
    return Path(env.get("POLYSPRITE_NATIVE_CACHE_ROOT") or
                main_checkout(root) / ".work/cache/native")


def build_identity(root, sdk, prefix, llm=False):
    identity = {"sources": source_identity(root, llm), "platform": sys.platform,
                "sdk": str(Path(sdk).resolve()) if sdk else "", "cmake_prefix": prefix}
    if os.name == "nt":
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        identity["msvc"] = subprocess.check_output([str(vswhere), "-latest", "-products", "*",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationVersion"], text=True).strip()
    else:
        identity["compiler"] = subprocess.check_output([os.environ.get("CXX", "c++"), "--version"], text=True).strip()
    if sdk:
        sdk_root = Path(sdk)
        if os.name == "nt":
            config = spirv_headers_dir(sdk_root) / SPIRV_CONFIG
            identity[config.relative_to(sdk_root).as_posix()] = digest(config)
        identity["sdk_header"] = digest(sdk_root / "include/vulkan/vulkan_core.h")
        for relative in (("Bin/glslc.exe", "Lib/vulkan-1.lib") if os.name == "nt" else ("bin/glslc",)):
            identity[relative] = digest(sdk_root / relative)
    identity["flags"] = {k: os.environ[k] for k in ("CC", "CXX", "CFLAGS", "CXXFLAGS") if k in os.environ}
    return identity


def build_directory(root, identity, env):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return Path(env.get("POLYSPRITE_SKINTOKENS_BUILD_DIR") or cache_root(root, env) / "skintokens" / key)


def verify(folder, sources, identity=None):
    folder = Path(folder)
    meta = read_manifest(folder / "artifact.json")
    if meta.get("identity", {}).get("sources") != sources or (identity is not None and meta.get("identity") != identity):
        return False
    files = meta.get("sha256", {})
    prefix, suffix = ("", ".lib") if os.name == "nt" else ("lib", ".a")
    backend = "ggml-metal" if sys.platform == "darwin" else "ggml-vulkan"
    required = {"revision.txt", "native/" + prefix + "skintokens" + suffix,
                "native/" + ("skintokens-precision-check.exe" if os.name == "nt" else "skintokens-precision-check")}
    if "src-tauri/crates/gpu/src/llm.cpp" in sources:
        required.add("native/" + prefix + "llama" + suffix)
    required.update("native/ggml/src/" + prefix + name + suffix for name in ("ggml", "ggml-base", "ggml-cpu"))
    required.add("native/ggml/src/" + backend + "/" + prefix + backend + suffix)
    if not required.issubset(files):
        return False
    try:
        return all((folder / name).resolve().is_relative_to(folder.resolve()) and digest(folder / name) == checksum
                   for name, checksum in files.items())
    except OSError:
        return False


def record(folder, identity, artifacts):
    folder = Path(folder)
    manifest = {"identity": identity, "sha256": {
        Path(p).relative_to(folder).as_posix(): digest(p) for p in artifacts}}
    temporary = folder / "artifact.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(folder / "artifact.json")


def resolve(root, env, llm=False):
    sources = source_identity(root, llm)
    explicit = env.get("POLYSPRITE_SKINTOKENS_BUILD_DIR")
    candidates = [Path(explicit)] if explicit else sorted((cache_root(root, env) / "skintokens").glob("*"))
    for folder in candidates:
        if verify(folder, sources):
            return folder.resolve()
    raise ValueError("No verified static rigging artifact matches this source. Run scripts/build_skintokens.py "
                     "with VULKAN_SDK and CMAKE_PREFIX_PATH configured. Do not borrow another task's build directory.")


if __name__ == "__main__":
    try:
        print(resolve(Path(__file__).resolve().parents[1], os.environ))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
