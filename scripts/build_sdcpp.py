"""Builds Polysprite's stable-diffusion.cpp fork as static libraries for the GPU crate (`cargo xtask build`
runs it when there are none yet; `cargo xtask build --sdcpp` rebuilds them).

    python scripts/build_sdcpp.py [<checkout>]

Clones sd.cpp at its pinned revision into <checkout>/third_party/sd.cpp (this checkout by default), applies
third_party/patches/sd_cpp_anima.patch and builds it with CMake and Ninja: Vulkan on Windows and Linux
(build-win-vk, build-linux-vk), Metal on macOS. Needs the Vulkan SDK (VULKAN_SDK); on Windows also the Visual
Studio C++ build tools, whose environment it loads itself. The libraries keep this computer's folder names
out of assert and log messages.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import native_cache

REPOSITORY = "https://github.com/leejet/stable-diffusion.cpp.git"
PIN = "0d71f963af9c94941f4a67e8ea145935651dd756"
WINDOWS = os.name == "nt"
MAC = sys.platform == "darwin"


def log(message):
    print(f"[sdcpp] {message}", flush=True)


# On Windows cl prints its translated "including file" note in its console's code page (850 in a console of
# its own, 65001 under PowerShell, 850 under Git Bash), and Ninja finds header dependencies by matching
# those bytes against the prefix CMake stored at configure time. Giving each command a console of its own
# (the system's default code page) keeps the bytes the same whichever shell starts the build.
OWN_CONSOLE = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


def run(command, **kwargs):
    command = [str(c) for c in command]
    if WINDOWS:  # the output comes back through a pipe, since the command's own console is hidden
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=OWN_CONSOLE, **kwargs) as process:
            for line in process.stdout:
                sys.stdout.write(line.decode("oem", "replace"))
                sys.stdout.flush()
        code = process.returncode
    else:
        code = subprocess.run(command, **kwargs).returncode
    if code:
        raise SystemExit(f"[sdcpp] failed: {' '.join(command)}")


def tool(name, env):
    """`name` found on the PATH in `env`: on Windows a child's environment doesn't change where Python looks."""
    path = next((value for key, value in env.items() if key.upper() == "PATH"), None)
    return shutil.which(name, path=path) or name


def visual_studio_env(env):
    """The environment vcvars64.bat sets up for the latest Visual Studio with the C++ tools."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                   "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not vswhere.is_file():
        raise SystemExit("[sdcpp] Visual Studio Installer (vswhere.exe) not found: install the Visual Studio "
                         "Build Tools with C++ (docs/SETUP.md).")
    found = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True).stdout.strip().splitlines()
    if not found:
        raise SystemExit("[sdcpp] Visual Studio C++ Build Tools not found (docs/SETUP.md).")
    vcvars = Path(found[0], "VC", "Auxiliary", "Build", "vcvars64.bat")
    # One command string: cmd strips the outer quotes and keeps the ones around the path.
    out = subprocess.run(f'cmd /d /c "call "{vcvars}" >nul && set"', capture_output=True, text=True, env=env)
    if out.returncode:
        raise SystemExit(f"[sdcpp] {vcvars} failed")
    return dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line and not line.startswith("="))


def check_ninja_deps(build, env):
    """Ninja finds header dependencies by matching cl's "Note: including file:" lines against the prefix
    CMake stored at configure time. On a non-English Windows that line is translated, and a configure run
    under another console code page stores it with different bytes: then no header dependency is recorded
    and a changed header leaves stale objects behind (2026-11-25: a struct with two layouts in one library
    crashed every T-pose). When the stored prefix isn't what cl prints now, configure afresh once (cl runs in
    a console of its own, OWN_CONSOLE, so that is only after a change of the system's code page)."""
    rules = build / "CMakeFiles" / "rules.ninja"
    if not rules.is_file():
        return
    probe = build / "deps_probe.c"
    probe.write_text("#include <stddef.h>\n", encoding="ascii")
    out = subprocess.run([tool("cl", env), "/nologo", "/showIncludes", "/Zs", str(probe)], capture_output=True, env=env,
                         cwd=build, creationflags=OWN_CONSOLE)
    for name in ("deps_probe.c", "deps_probe.obj"):
        (build / name).unlink(missing_ok=True)
    stored = re.search(r"msvc_deps_prefix = ([^\r\n]*)", rules.read_bytes().decode("latin-1"))
    printed = (out.stdout + out.stderr).decode("latin-1")
    if not stored or stored.group(1).rstrip() not in printed:
        log("ninja isn't tracking header dependencies in this build folder; configuring it afresh")
        (build / "CMakeCache.txt").unlink(missing_ok=True)
        (build / ".ninja_deps").unlink(missing_ok=True)
        shutil.rmtree(build / "CMakeFiles", ignore_errors=True)


def check_glslc(source, glslc):
    """ggml and sd.cpp build their int8 kernels only when glslc knows GL_EXT_integer_dot_product; without it
    they build anyway and run far slower (most of all on GPUs without cooperative matrices, such as the Steam
    Deck's). Distribution glslc is often too old (Ubuntu 24.04's is), so use the LunarG SDK's."""
    test = source / "ggml/src/ggml-vulkan/vulkan-shaders/feature-tests/integer_dot.comp"
    if subprocess.run([glslc, "-o", os.devnull, "-fshader-stage=compute", "--target-env=vulkan1.3",
                       str(test)]).returncode:
        raise SystemExit(f"[sdcpp] {glslc} can't compile GL_EXT_integer_dot_product shaders. Install the LunarG "
                         "Vulkan SDK and set VULKAN_SDK to it (docs/SETUP.md).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkout", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    root = parser.parse_args(argv).checkout.resolve()
    source = root / "third_party" / "sd.cpp"
    patch = root / "third_party" / "patches" / "sd_cpp_anima.patch"
    sdk = os.environ.get("VULKAN_SDK", "")
    if not MAC and not sdk:
        raise SystemExit("[sdcpp] Set VULKAN_SDK to an installed Vulkan SDK (docs/SETUP.md).")
    env = dict(os.environ)
    if WINDOWS:
        env = visual_studio_env(env)
        path = next((key for key in env if key.upper() == "PATH"), "PATH")  # Windows spells it Path
        env[path] = os.pathsep.join([str(Path(sdk, "Bin")), r"C:\Program Files\CMake\bin", env.get(path, "")])
        # Keep this computer's folder names out of __FILE__ in the libraries (and so the app).
        env["CL"] = f'/Brepro "/d1trimfile:{source}\\\\" "/d1trimfile:{root}\\\\"'

    if not (source / ".git").exists():
        log(f"cloning {REPOSITORY} at {PIN[:10]}")
        run(["git", "clone", "--no-checkout", REPOSITORY, source])
        run(["git", "-C", source, "checkout", PIN])
        run(["git", "-C", source, "submodule", "update", "--init", "--recursive"])
    if not (source / "include" / "polysprite_anima.h").is_file():
        run(["git", "-C", source, "apply", patch])
    if subprocess.run(["git", "-C", str(source), "apply", "--reverse", "--check", str(patch)]).returncode:
        raise SystemExit("[sdcpp] The sd.cpp source doesn't match the current Polysprite patch. Build from a "
                         "fresh pinned checkout.")

    accel = f"-DPOLYSPRITE_ACCEL_DIR={root / 'third_party' / 'sd_accel'}"
    # -U: a build folder keeps the CPU features GGML_NATIVE=ON turned off, and would then build without AVX2.
    common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSD_BUILD_EXAMPLES=OFF", "-UGGML_*", "-DGGML_NATIVE=OFF", accel]
    if WINDOWS:
        build = source / "build-win-vk"
        check_ninja_deps(build, env)
        configure = [*common, "-DSD_VULKAN=ON", "-DSD_BUILD_SHARED_LIBS=OFF", "-DSD_WEBP=OFF", "-DSD_WEBM=OFF",
                     f"-DCMAKE_PREFIX_PATH={sdk}", f"-DSPIRV-Headers_DIR={native_cache.spirv_headers_dir(sdk)}",
                     f"-DVulkan_INCLUDE_DIR={Path(sdk, 'Include')}", f"-DVulkan_LIBRARY={Path(sdk, 'Lib', 'vulkan-1.lib')}",
                     f"-DVulkan_GLSLC_EXECUTABLE={Path(sdk, 'Bin', 'glslc.exe')}"]
    elif MAC:
        build = source / "build-macos-metal"
        configure = [*common, "-DSD_METAL=ON", "-DBUILD_SHARED_LIBS=OFF"]
    else:
        build = source / "build-linux-vk"
        glslc = shutil.which("glslc", path=str(Path(sdk, "bin"))) or "glslc"
        check_glslc(source, glslc)
        # The last matching map wins, so the most specific comes last.
        portable = f"-ffile-prefix-map={Path.home()}=user -ffile-prefix-map={root}=polysprite"
        configure = [*common, "-DSD_VULKAN=ON", "-DBUILD_SHARED_LIBS=OFF", f"-DCMAKE_C_FLAGS={portable}",
                     f"-DCMAKE_CXX_FLAGS={portable}", f"-DVulkan_GLSLC_EXECUTABLE={shutil.which(glslc) or glslc}"]
    cmake = tool("cmake", env)
    run([cmake, "-S", source, "-B", build, *configure], env=env)
    run([cmake, "--build", build, "--target", "stable-diffusion", "-j", str(os.cpu_count() or 4)], env=env)
    log(f"built the static libraries in {build}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
