"""Build SkinTokens, libllama and one patched, static GGML shared with sd.cpp."""
from pathlib import Path
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile

import native_cache
from run_rust_tests import cache_lock

ROOT = Path(__file__).resolve().parents[1]
REVISION = "43aac7b0fe45f5cd802365e6964c13bfc5e5fb52"
GGML_REVISION = "eeda9ec48fc84a3df0bb9dcc19ae9053075a2539"
REPOSITORY = "https://github.com/localai-org/skin-tokens.cpp.git"
# libllama must be the llama.cpp commit the pinned GGML last synced from (ggml scripts/sync-llama.last).
# The qwen4 pre-tokenizer needs llama_qwen4_tokenizer.patch until llama.cpp 74e7f44650 or later.
LLAMA_REVISION = "5676dfbe01e7ebe0387913680eee0ed39bf4a363"
LLAMA_REPOSITORY = "https://github.com/ggml-org/llama.cpp.git"


def run(args, **kwargs):
    subprocess.run([str(a) for a in args], check=True, **kwargs)


def patch_data(patch):
    return patch.read_bytes().replace(b"\r\n", b"\n")


def normalize_targets(source, patch):
    for line in patch_data(patch).decode("utf-8").splitlines():
        if line.startswith("+++ b/"):
            target = (source / line[6:]).resolve()
            if not target.is_relative_to(source.resolve()):
                raise SystemExit("Patch target escaped its generated source tree.")
            if target.is_file():
                content = target.read_bytes()
                if b"\r\n" in content:
                    target.write_bytes(content.replace(b"\r\n", b"\n"))


def apply_patch(source, patch):
    normalize_targets(source, patch)
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(source.parent))
    data = patch_data(patch)
    if subprocess.run(["git", "apply", "--reverse", "--check"], input=data, cwd=source, env=env,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        run(["git", "apply", "--check"], input=data, cwd=source, env=env)
        run(["git", "apply"], input=data, cwd=source, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd-source-dir", type=Path)
    parser.add_argument("--check-precision", action="store_true", help="Build and run the GPU numerical regression (requires owner-approved GPU availability)")
    parser.add_argument("--cmake-prefix", default=os.environ.get("CMAKE_PREFIX_PATH", ""))
    parser.add_argument("--vulkan-sdk", default=os.environ.get("VULKAN_SDK", ""))
    parser.add_argument("--llm", action="store_true", help="include the experimental built-in language engine")
    args = parser.parse_args()
    # A published artifact needs no compiler, SDK or upstream checkout to be consumed.
    if not args.vulkan_sdk and not args.cmake_prefix:
        try:
            cached = native_cache.resolve(ROOT, os.environ, args.llm)
        except ValueError:
            pass
        else:
            if args.check_precision:
                run([cached / "native" / ("skintokens-precision-check.exe" if os.name == "nt" else "skintokens-precision-check")])
            print("Verified static rigging and shared GGML libraries:", cached)
            return
    if os.name == "nt" and not args.vulkan_sdk:
        raise SystemExit("Set VULKAN_SDK to an installed SDK before building native libraries; see docs/SETUP.md.")
    identity = native_cache.build_identity(ROOT, args.vulkan_sdk, args.cmake_prefix, args.llm)
    build = native_cache.build_directory(ROOT, identity, os.environ).resolve()
    with cache_lock(build.parent / (build.name + ".lock")):
        build_static(args, build, identity)


def build_static(args, build, identity):
    native = ROOT / "src-tauri/crates/gpu/src/skintokens.cpp"
    devices = native.with_name("devices.cpp")
    llm_native = ROOT / "src-tauri/crates/gpu/src/llm.cpp"
    patches = [ROOT / "third_party/patches" / name for name in (
        "skintokens_humanoid22.patch", "skintokens_inprocess.patch", "skintokens_shared_ggml.patch",
        "skintokens_decode_fastpath.patch")]
    ggml_patch = ROOT / "third_party/patches/ggml_skintokens_precision.patch"
    llama_patch = ROOT / "third_party/patches/llama_qwen4_tokenizer.patch"
    precision_test = ROOT / "tests/gpu/skintokens_precision.cpp"
    digest = hashlib.sha256("".join(identity["sources"].values()).encode("ascii")).hexdigest()
    stamp = REVISION + "\n" + GGML_REVISION + "\n" + (LLAMA_REVISION if args.llm else "") + "\n" + digest + "\n"
    library = build / ("native/skintokens.lib" if os.name == "nt" else "native/libskintokens.a")
    metal = sys.platform == "darwin"
    backend = "ggml-metal" if metal else "ggml-vulkan"
    suffix = ".lib" if os.name == "nt" else ".a"
    prefix = "" if os.name == "nt" else "lib"
    llm_library = build / ("native/llama.lib" if os.name == "nt" else "native/libllama.a")
    artifacts = [library, *(build / "native/ggml/src" / (prefix + name + suffix) for name in ("ggml", "ggml-base", "ggml-cpu")),
                 build / "native/ggml/src" / backend / (prefix + backend + suffix)]
    if args.llm:
        artifacts.append(llm_library)
    precision_exe = build / "native" / ("skintokens-precision-check.exe" if os.name == "nt" else "skintokens-precision-check")
    if native_cache.verify(build, identity["sources"], identity):
        if args.check_precision:
            run([precision_exe])
        print("Verified static rigging and shared GGML libraries:", build)
        return
    if (build / "artifact.json").exists():
        raise SystemExit("Published native artifact is damaged or has different settings. Choose a new build directory.")
    sd = args.sd_source_dir
    if sd is None:
        sd_build = os.environ.get("POLYSPRITE_SDCPP_BUILD_DIR")
        sd = Path(sd_build).parent if sd_build else ROOT / "third_party/sd.cpp"
    upstream = sd / "ggml"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != GGML_REVISION:
        raise SystemExit("sd.cpp and SkinTokens must use the same pinned GGML revision.")
    source = ROOT / "third_party/skintokens"
    if not source.exists():
        run(["git", "clone", REPOSITORY, source])
        run(["git", "-C", source, "checkout", "--detach", REVISION])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() if (source / ".git").exists() else (source / ".upstream-revision").read_text().strip()
    if revision != REVISION:
        raise SystemExit("The SkinTokens checkout does not match its pinned revision.")
    # Later patches may alter earlier patch context; unwind in reverse order.
    patch_env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(source.parent))
    for patch in patches:
        normalize_targets(source, patch)
    applied = build / "applied-patches"
    previous = sorted(applied.glob("*.patch")) if applied.is_dir() else patches
    for patch in reversed(previous):
        if subprocess.run(["git", "apply", "--reverse", "--check"], input=patch_data(patch), cwd=source,
                          env=patch_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            run(["git", "apply", "--reverse"], input=patch_data(patch), cwd=source, env=patch_env)
    for patch in patches:
        apply_patch(source, patch)
    # Retain the exact applied versions so a changed patch can be unwound next time.
    applied.mkdir(parents=True, exist_ok=True)
    for index, patch in enumerate(patches):
        (applied / f"{index:02d}-{patch.name}").write_bytes(patch_data(patch))
    ggml = build / "ggml-source"
    if not ggml.exists():
        archive = subprocess.check_output(["git", "-C", str(upstream), "archive", GGML_REVISION])
        ggml.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(ggml, filter="data")
    ggml_env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(ggml.parent))
    ggml_applied = subprocess.run(["git", "apply", "--reverse", "--check"], input=patch_data(ggml_patch),
        cwd=ggml, env=ggml_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not ggml_applied:
        # Regenerate patched files from the immutable pin when the patch changes.
        for line in ggml_patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("+++ b/"):
                relative = line[6:]
                destination = (ggml / relative).resolve()
                if not destination.is_relative_to(ggml.resolve()):
                    raise SystemExit("GGML patch target escaped its generated source tree.")
                content = subprocess.check_output(["git", "-C", str(upstream), "show", GGML_REVISION + ":" + relative])
                if not destination.exists() or destination.read_bytes() != content:
                    destination.write_bytes(content)
    apply_patch(ggml, ggml_patch)
    llama_cmake = ''
    if args.llm:
        if (ggml / "scripts/sync-llama.last").read_text(encoding="ascii").strip() != LLAMA_REVISION:
            raise SystemExit("libllama must match the llama.cpp commit the pinned GGML synced from; move them together.")
        llama = ROOT / "third_party/llama.cpp"
        if not llama.exists():
            # Only the pinned commit is needed: fetch it shallowly.
            llama.mkdir(parents=True)
            run(["git", "-C", llama, "init", "-q"])
            run(["git", "-C", llama, "fetch", "-q", "--depth", "1", LLAMA_REPOSITORY, LLAMA_REVISION])
            run(["git", "-C", llama, "checkout", "-q", "--detach", "FETCH_HEAD"])
        if subprocess.check_output(["git", "-C", str(llama), "rev-parse", "HEAD"], text=True).strip() != LLAMA_REVISION:
            raise SystemExit("The llama.cpp checkout does not match its pinned revision.")
        apply_patch(llama, llama_patch)
        llama_cpp = " ".join('"' + p.as_posix() + '"' for p in sorted(
            [*(llama / "src").glob("llama*.cpp"), *(llama / "src").glob("unicode*.cpp"), *(llama / "src/models").glob("*.cpp")]))
        # mtmd lets a model with an mmproj read images; it goes into the same static library.
        mtmd = llama / "tools/mtmd"
        mtmd_cpp = " ".join('"' + p.as_posix() + '"' for p in sorted(
            [*(mtmd / n for n in ("mtmd.cpp", "mtmd-audio.cpp", "mtmd-image.cpp", "mtmd-helper.cpp", "mtmd-helper-gen.cpp",
                                   "mtmd-model.cpp", "mtmd-subcontext.cpp", "mtmd-graph.cpp")),
             *(mtmd / "models").glob("*.cpp"), llama / "vendor/hash/hash.cpp", llama / "vendor/hash/sha1/sha1.c"]))
        vendor_c = " ".join('"' + (llama / "vendor/hash" / n).as_posix() + '"' for n in ("xxhash/xxhash.c", "sha256/sha256.c"))
        llama_cmake = f'''set(LLAMA_VERSION "0.0.0")
set(LLAMA_BUILD_COMMIT "{LLAMA_REVISION[:7]}")
configure_file("{llama.as_posix()}/src/llama-version.h.in" "${{CMAKE_CURRENT_BINARY_DIR}}/llama-version.h" @ONLY)
add_library(llama STATIC {llama_cpp} {mtmd_cpp} {vendor_c} "{llm_native.as_posix()}")
# llama.cpp is written for C++17 and asks not to be built as a newer standard.
set_target_properties(llama PROPERTIES CXX_STANDARD 17)
target_include_directories(llama PRIVATE "{llama.as_posix()}/src" "{mtmd.as_posix()}" "{llama.as_posix()}/vendor"
  "{llama.as_posix()}/vendor/hash" "${{CMAKE_CURRENT_BINARY_DIR}}" PUBLIC "{llama.as_posix()}/include")
# sha1 is C++ (it lives in a namespace); the vendored hash sources build without warnings.
set_source_files_properties("{(llama / "vendor/hash/sha1/sha1.c").as_posix()}" PROPERTIES LANGUAGE CXX)
set_source_files_properties({vendor_c} "{(llama / "vendor/hash/sha1/sha1.c").as_posix()}" PROPERTIES COMPILE_OPTIONS "$<IF:$<C_COMPILER_ID:MSVC>,/w,-w>")
# M_PI for mtmd's sources.
target_compile_definitions(llama PRIVATE _USE_MATH_DEFINES)
if(MSVC)
  target_compile_options(llama PRIVATE /bigobj)
endif()
target_link_libraries(llama PRIVATE ggml)
'''
    project = build / "project"
    project.mkdir(parents=True, exist_ok=True)
    cpp = " ".join('"' + p.as_posix() + '"' for p in (source / "src").glob("*.cpp") if p.name != "cli.cpp")
    (project / "CMakeLists.txt").write_text(f'''cmake_minimum_required(VERSION 3.25)
project(polysprite_rigging LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 23)
# Match sd.cpp's public ggml_tensor layout and long model tensor names.
add_compile_definitions(GGML_MAX_NAME=160)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN {"OFF" if metal else "ON"} CACHE BOOL "" FORCE)
set(GGML_METAL {"ON" if metal else "OFF"} CACHE BOOL "" FORCE)
# ggml builds its shader tool in a nested project; a short folder keeps it inside Windows' 260-character paths.
set_property(DIRECTORY PROPERTY EP_PREFIX "${{CMAKE_BINARY_DIR}}/ep")
add_subdirectory("{ggml.as_posix()}" ggml EXCLUDE_FROM_ALL)
include(FetchContent)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
FetchContent_MakeAvailable(json)
add_library(skintokens STATIC {cpp} "{native.as_posix()}" "{devices.as_posix()}")
target_include_directories(skintokens PRIVATE "{source.as_posix()}/include" "{source.as_posix()}/src")
target_link_libraries(skintokens PRIVATE ggml nlohmann_json::nlohmann_json)
{llama_cmake}add_executable(skintokens-precision-check EXCLUDE_FROM_ALL "{precision_test.as_posix()}")
target_link_libraries(skintokens-precision-check PRIVATE ggml)
''', encoding="utf-8")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]
    prefixes = [args.cmake_prefix, args.vulkan_sdk]
    flags += ["-DCMAKE_PREFIX_PATH=" + ";".join(p for p in prefixes if p)]
    sdk = Path(args.vulkan_sdk) if args.vulkan_sdk else None
    if os.name == "nt":
        flags += ["-DSPIRV-Headers_DIR=" + native_cache.spirv_headers_dir(sdk).as_posix()]
    elif sdk and (sdk / "cmake/SPIRV-Headers").is_dir():
        flags += ["-DSPIRV-Headers_DIR=" + (sdk / "cmake/SPIRV-Headers").as_posix()]
    if sdk and (sdk / "bin/glslc").is_file():  # ahead of a distribution glslc too old for ggml's int8 shaders
        flags += ["-DVulkan_GLSLC_EXECUTABLE=" + (sdk / "bin/glslc").as_posix()]
    if os.name == "nt":
        portable = ("/utf-8 /D_CRT_SECURE_NO_WARNINGS /experimental:deterministic /pathmap:" + str(ROOT) +
                    "=polysprite /pathmap:" + str(build) + "=polysprite-native")
        flags += ["-DCMAKE_C_FLAGS=" + portable, "-DCMAKE_CXX_FLAGS=/EHsc " + portable]
    else:  # the same for GCC and Clang (__FILE__ in asserts); the last matching map wins
        portable = (f"-ffile-prefix-map={Path.home()}=user -ffile-prefix-map={ROOT}=polysprite "
                    f"-ffile-prefix-map={build}=polysprite-native")
        flags += ["-DCMAKE_C_FLAGS=" + portable, "-DCMAKE_CXX_FLAGS=" + portable]
    cmake = shutil.which("cmake") or str(Path(os.environ.get("ProgramFiles", "")) / "CMake/bin/cmake.exe")
    configure = [cmake, "-S", project, "-B", build / "native", *flags]
    compile = [cmake, "--build", build / "native", "--target", "skintokens", *(["llama"] if args.llm else []), "ggml-cpu", backend, "-j", "6"]
    compile.insert(compile.index("-j"), "skintokens-precision-check")
    if os.name == "nt":
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        vs = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
        quote = lambda value: '"' + str(value).replace('"', '') + '"'
        command = build / "build.cmd"
        command.write_text('@echo off\ncall ' + quote(Path(vs) / "VC/Auxiliary/Build/vcvars64.bat") +
                           '\nif errorlevel 1 exit /b 1\n' + ' '.join(map(quote, configure)) +
                           '\nif errorlevel 1 exit /b 1\n' + ' '.join(map(quote, compile)) + '\n', encoding="utf-8")
        run(["cmd", "/c", command])
    else:
        run(configure)
        run(compile)
    if not all(p.is_file() for p in artifacts):
        raise SystemExit("The requested native libraries were not all produced.")
    (build / "revision.txt").write_text(stamp, encoding="ascii")
    if native_cache.source_identity(ROOT, args.llm) != identity["sources"]:
        raise SystemExit("Native source changed during compilation; no artifact was published. Run the build again.")
    native_cache.record(build, identity, [*artifacts, build / "revision.txt", precision_exe])
    if args.check_precision:
        run([precision_exe])
    print("Static rigging and shared GGML libraries:", build / "native")


if __name__ == "__main__":
    main()
