"""Fetch the x64 runner inputs that Cargo and the project lockfiles don't install."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
WINDOWS = os.name == "nt"
PLATFORM = "windows" if WINDOWS else "linux"


def download(url, sha256, target=None, size=None):
    path = target or WORK / url.rsplit("/", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "--fail", "--location", "--proto", "=https", "--globoff", "--output", path, url], check=True)
    if size is not None and path.stat().st_size != size:
        raise SystemExit(f"Size mismatch for {url}")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != sha256:
            raise SystemExit(f"SHA-256 mismatch for {url}")
    return path


def export(name, value):
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        print(f"{name}={value}", file=env)


def add_path(folder):
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as paths:
        print(folder, file=paths)


def sdk():
    version = "1.4.370.0"
    base = f"https://sdk.lunarg.com/sdk/download/{version}/{PLATFORM}"
    if WINDOWS:
        installer = download(f"{base}/vulkansdk-windows-X64-{version}.exe",
                             "05b984f7279c82b5e4cee9db326ade1f759230fa07a37f5f1f486f158f3a4102")
        folder = WORK / "vulkan"
        subprocess.run([installer, "--root", folder, "--accept-licenses", "--default-answer",
                        "--confirm-command", "install"], check=True)
    else:
        archive = download(f"{base}/vulkansdk-linux-x86_64-{version}.tar.xz",
                           "bb620dd5874ca198e07aebaff9a5824af6dc15074927dc93c43dc525bf42fdc4")
        subprocess.run(["tar", "-xf", archive, "-C", WORK, f"{version}/x86_64"], check=True)
        folder = WORK / version / "x86_64"
    export("VULKAN_SDK", folder)
    add_path(folder / "bin")


def native():
    sys.path.insert(0, str(ROOT / "scripts"))
    import native_cache
    identity = native_cache.build_identity(ROOT, os.environ["VULKAN_SDK"], os.getenv("CMAKE_PREFIX_PATH", ""))
    rig = native_cache.build_directory(ROOT, identity, {})
    sd = ROOT / "third_party/sd.cpp" / ("build-win-vk" if WINDOWS else "build-linux-vk")
    export("POLYSPRITE_SDCPP_BUILD_DIR", sd)
    export("POLYSPRITE_SKINTOKENS_BUILD_DIR", rig)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"key={rig.name}", file=output)


def redist():
    # Visual Studio 17.14, Microsoft.VC.14.44.17.14.CRT.Redist.X64.base 14.44.35211
    sha = "4aaf54db0bfc9435f7c3660e1a00237a4b556042bfeea64bde44c2e0194e6ee5"
    archive = download("https://download.visualstudio.microsoft.com/download/pr/"
                       f"45d3b8dd-bced-4b37-9974-142f748d710c/{sha}/Microsoft.VC.14.44.17.14.CRT.Redist.X64.base.vsix", sha)
    with zipfile.ZipFile(archive) as vsix:
        vsix.extractall(WORK / "redist")
    export("VCToolsRedistDir", next((WORK / "redist/Contents/VC/Redist/MSVC").glob("*/x64")))


def cef():
    # cef-dll-sys accepts the flattened minimal distribution with its archive.json.
    version = "154.0.34+g14c5a08+chromium-154.0.8037.98"
    name = f"cef_binary_{version}_{PLATFORM}64_minimal.tar.bz2"
    sha = ("c81c34d048d87276f4a18f0b000206710a1709bb67dd658948b87100e1a538da" if WINDOWS else
           "e87e2c76304372dd28b899ceb6efa4b353f52700594ddc358a8237ec07ec6492")
    archive = download("https://cef-builds.spotifycdn.com/" + name.replace("+", "%2B"), sha)
    with tarfile.open(archive) as bundle:  # tar hangs on bzip2 on windows-2022
        bundle.extractall(WORK, filter="data")
    folder = WORK / name.removesuffix(".tar.bz2")
    for part in ("Release", "Resources"):
        for path in (folder / part).iterdir():
            path.rename(folder / path.name)
        (folder / part).rmdir()
    with archive.open("rb") as source:
        meta = dict(type="minimal", name=name, sha1=hashlib.file_digest(source, "sha1").hexdigest())
    (folder / "archive.json").write_text(json.dumps(meta), encoding="utf-8")
    export("CEF_PATH", folder)


def tools():
    # rustup checks the compiler, Cargo and target libraries against this release manifest.
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]["channel"]
    download(f"https://static.rust-lang.org/dist/channel-rust-{channel}.toml",
             "5b7037aed7436905b9c8ebc5af92554df9e045408a294a8f08f216ff7687d273")
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", WORK / "bootstrap",
                    "--only-binary=:all:", "--require-hashes", "-r", ROOT / ".github/uv.txt"], check=True)
    export("POLYSPRITE_UV", next(p for p in (WORK / "bootstrap").rglob("uv.exe" if WINDOWS else "uv") if p.is_file()))


def node():
    version = "v22.22.0"
    base = f"https://nodejs.org/dist/{version}/node-{version}"
    if WINDOWS:
        archive = download(f"{base}-win-x64.zip", "c97fa376d2becdc8863fcd3ca2dd9a83a9f3468ee7ccf7a6d076ec66a645c77a")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(WORK)
        add_path(WORK / archive.stem)
    else:
        archive = download(f"{base}-linux-x64.tar.xz", "9aa8e9d2298ab68c600bd6fb86a6c13bce11a4eca1ba9b39d79fa021755d7c37")
        subprocess.run(["tar", "-xf", archive, "-C", WORK], check=True)
        add_path(WORK / f"node-{version}-linux-x64/bin")


def butler():
    archive = download("https://broth.itch.zone/butler/linux-amd64/15.32.0/archive/default",
                       "2335971394ef6596f95ded0833e85ee28755e13761716ef4c91d6b11f69162f5")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(WORK)
    (WORK / "butler").chmod(0o755)


def top_downloads(models):
    # Use Settings' own grouping and optional-file rules for an empty installation.
    script = """
    const fs = require('node:fs'), vm = require('node:vm');
    const ui = {llmUi: {cfg: null}};
    vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), ui);
    const status = ui.normalizeSetupStatus({models: JSON.parse(fs.readFileSync(0, 'utf8'))});
    const files = status.groups.flatMap(group => ui.setupGroupFiles(status, group.id).files);
    console.log(JSON.stringify(files.filter(file => file.wanted && file.downloadable).map(file => file.id)));
    """
    return set(json.loads(subprocess.check_output(
        ["node", "-e", script, ROOT / "app/ui/js/app/models_setup.js"],
        input=json.dumps(models), text=True)))


def model_pins(root):
    enabled = []
    pins = {}
    for manifest in root.glob("plugins/*/plugin.toml"):
        plugin = tomllib.loads(manifest.read_text(encoding="utf-8"))
        name = plugin["name"]
        for key, model in plugin.get("models", {}).items():
            folder = model.get("dir") or f"plugins/{name}/{key}"
            owner = f"plugin:{name}"
            if plugin.get("default") == "on":
                enabled.append(dict(model, owner=owner, id=key))
            for file in model["files"]:
                path = file["path"]
                file.update(rel_path=path, downloadable=not file.get("local_only"))
                if not file["downloadable"]:
                    continue
                source, remote = file["from"].split(":", 1)
                urls = [base.rstrip("/") + "/" + remote for base in plugin["sources"][source]]
                pins[f"{owner}::{key}::{path}"] = (f"{folder}/{path}", urls, file["size_bytes"], file["sha256"])
    wanted = top_downloads(enabled)
    channels = {"models": {}, "models-extra": {}}
    for ident, (path, *pin) in pins.items():
        channels["models" if ident in wanted else "models-extra"][path] = pin
    return channels


def plan():
    channels = model_pins(ROOT)
    jobs = [{"channel": "app"}]
    if not os.getenv("PREVIOUS") or channels != model_pins(ROOT / "previous"):
        sizes = {name: sum(size for _, size, _ in files.values()) for name, files in channels.items()}
        for name in sorted(channels, key=sizes.get, reverse=True):
            print(f"{name}: {sizes[name]:,} bytes")
            jobs.append({"channel": name, "files": json.dumps(channels[name])})
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print("jobs=" + json.dumps(jobs), file=output)


def models():
    root = WORK / "upload/data/models"
    for path, (urls, size, sha) in json.loads(os.environ["FILES"]).items():
        target = root / path
        if not target.resolve().is_relative_to(root):
            raise SystemExit(f"Invalid model path: {path}")
        for url in urls:
            if not url.startswith("https://huggingface.co/"):
                raise SystemExit(f"Invalid model source: {url}")
            try:
                download(url, sha, target, size)
                break
            except subprocess.CalledProcessError:
                if url == urls[-1]:
                    raise


if __name__ == "__main__":
    commands = {f.__name__: f for f in (tools, node, sdk, native, redist, cef, butler, plan, models)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="+", choices=commands)
    for step in parser.parse_args().steps:
        commands[step]()
