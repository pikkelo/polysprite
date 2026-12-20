<#
.SYNOPSIS
Builds the Polysprite release zip in dist\.

.DESCRIPTION
  dist\Polysprite-<version>-win64.zip   polysprite.exe + runtime\ (MSVC runtime DLLs, runtime.manifest,
  and ort\ ONNX Runtime) + app\ (ui\, assets\) + plugins\ + LICENSES\ (with rust-crates.txt, built by crate_licenses.py)
  plus <zip>.sha256, <zip>.scan.json (machine-path / identity scan) and SHA256SUMS.txt.

  -ModelsDir <path> (or -IncludeModels) adds weights under data\models\.

<version> is "version" in src-tauri\tauri.conf.json. polysprite.exe (cargo xtask build) is built with
--remap-path-prefix so no local paths are embedded. User and dev state (workspace, projects\, logs\,
exports\, settings.json, dev.local) are excluded.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\package_release.ps1
#>
param(
    [switch]$IncludeDocs,
    [switch]$AllowUntracked,
    [switch]$IncludeModels,
    [string]$ModelsDir = "",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
if ($ModelsDir -and $ModelsDir.Trim()) {
    $IncludeModels = $true
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Root = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
if (-not $OutDir) { $OutDir = Join-Path $Root "dist" }
$PackageDir = Join-Path $Root ".work\package"
$null = New-Item -ItemType Directory -Force $PackageDir

$conf = Get-Content -Raw -Encoding UTF8 (Join-Path $Root "src-tauri\tauri.conf.json") | ConvertFrom-Json
$Version = [string]$conf.version
if (-not $Version) { throw "No version in src-tauri\tauri.conf.json" }
Write-Host "[package] Polysprite $Version -> $OutDir" -ForegroundColor Cyan

function Resolve-ModelsDir([string]$RawPath) {
    if (-not (Test-Path -LiteralPath $RawPath -PathType Container)) {
        throw "[package] models folder not found: $RawPath"
    }
    $resolved = (Resolve-Path -LiteralPath $RawPath).Path.TrimEnd('\', '/')
    $leaf = Split-Path -Leaf $resolved
    $hasAnima = Test-Path -LiteralPath (Join-Path $resolved "anima") -PathType Container
    $hasNestedAnima = Test-Path -LiteralPath (Join-Path $resolved "models\anima") -PathType Container
    if ($leaf.Equals("models", [System.StringComparison]::OrdinalIgnoreCase)) {
        return $resolved
    }
    if ($hasAnima -and -not $hasNestedAnima) {
        return $resolved
    }
    $sub = Join-Path $resolved "models"
    if (Test-Path -LiteralPath $sub -PathType Container) {
        return $sub
    }
    throw "[package] '$resolved' does not contain a 'models\' or 'anima\' folder"
}

$HelperPython = $env:POLYSPRITE_TEST_PYTHON
if (-not $HelperPython) {
    $common = & git -C $Root rev-parse --path-format=absolute --git-common-dir 2>$null
    if ($LASTEXITCODE -eq 0 -and $common) {
        $HelperPython = Join-Path (Split-Path $common) ".work\venv\tests\Scripts\python.exe"
    }
    if (-not $HelperPython -or -not (Test-Path -LiteralPath $HelperPython)) { $HelperPython = "python" }
}

# --- 1. Build polysprite.exe, published with its MSVC runtime in .work\host ----------------
Write-Host "[package] Building polysprite.exe (cargo xtask build --no-sync) ..." -ForegroundColor Cyan
Push-Location $Root
try { $printed = & cargo xtask build --no-sync } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw "cargo xtask build failed (exit $LASTEXITCODE)" }
$BuiltExe = [string]($printed | Select-Object -Last 1)
if (-not (Test-Path -LiteralPath $BuiltExe -PathType Leaf)) { throw "cargo xtask build named no program: $BuiltExe" }
$StageRuntimeDir = Join-Path (Split-Path -Parent $BuiltExe) "runtime"

$OrtSourceDir = $null
foreach ($cand in @($env:POLYSPRITE_ORT_DIR, (Join-Path $PackageDir "ort"), (Join-Path $Root "runtime\ort"))) {
    if ($cand -and (Test-Path -LiteralPath (Join-Path $cand "onnxruntime.dll") -PathType Leaf)) {
        $OrtSourceDir = (Resolve-Path -LiteralPath $cand).Path
        break
    }
}
if (-not $OrtSourceDir) {
    $ortTarget = Join-Path $PackageDir "ort"
    Write-Host "[package] Fetching ONNX Runtime into $ortTarget ..." -ForegroundColor Cyan
    & $HelperPython "$PSScriptRoot\fetch_ort_webgpu.py" $ortTarget
    if ($LASTEXITCODE -ne 0) { throw "fetch_ort_webgpu.py failed (exit $LASTEXITCODE)" }
    $OrtSourceDir = $ortTarget
}
foreach ($reqDll in @("onnxruntime.dll", "onnxruntime_providers_webgpu.dll")) {
    $dllPath = Join-Path $OrtSourceDir $reqDll
    if (-not (Test-Path -LiteralPath $dllPath -PathType Leaf)) {
        throw "Required ONNX Runtime library missing: $dllPath"
    }
}

# --- 2. Collect files & enforce git-tracked / LFS hygiene --------------------------------
$TrackedSet = $null
try {
    $gitOut = & git -C $Root ls-files 2>$null
    if ($LASTEXITCODE -eq 0 -and $gitOut) {
        $TrackedSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($line in $gitOut) {
            if ($line) { [void]$TrackedSet.Add(($line -replace '\\', '/')) }
        }
    }
} catch {}

if (-not $TrackedSet -and -not $AllowUntracked) {
    throw "[package] git ls-files failed; run inside the git checkout or pass -AllowUntracked"
}

$AppFiles = @("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md", "INSTALL.txt")
$ShippedDocs = @("docs/API.md")
if ($IncludeDocs) { $ShippedDocs += @("docs/PLUGINS.md", "docs/SETUP.md") }
$ExclDirs = [System.Collections.Generic.HashSet[string]]::new([string[]]@("__pycache__", "node_modules", ".git", "build", "dist"), [System.StringComparer]::OrdinalIgnoreCase)
$ExclNames = [System.Collections.Generic.HashSet[string]]::new([string[]]@("thumbs.db", ".ds_store", "desktop.ini", "requirements-tests.lock", "requirements-ort.lock"), [System.StringComparer]::OrdinalIgnoreCase)
$ExclSuffixes = @(".pyc", ".pyo", ".tmp", ".part", ".pdb", ".gpu-check.json")
$WeightSuffixes = @(".safetensors", ".gguf", ".onnx", ".bin", ".ckpt", ".pt", ".pth")
$StoreSuffixes = @(".safetensors", ".gguf", ".onnx", ".bin", ".ckpt", ".pt", ".pth", ".png", ".jpg", ".jpeg", ".webp", ".gz", ".zip", ".7z", ".mp4", ".glb", ".ico")

function Test-ExcludedFile([string]$Name) {
    $low = $Name.ToLowerInvariant()
    if ($ExclNames.Contains($low) -or $low.StartsWith(".git")) { return $true }
    foreach ($s in $ExclSuffixes) {
        if ($low.EndsWith($s)) { return $true }
    }
    return $false
}

$Entries = [System.Collections.Generic.List[object]]::new()
$Untracked = [System.Collections.Generic.List[string]]::new()

function Add-RelFile([string]$RelFwd, [bool]$MustBeTracked) {
    $src = Join-Path $Root ($RelFwd -replace '/', '\')
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "[package] missing required file: $RelFwd"
    }
    if ($MustBeTracked -and $TrackedSet -and -not $TrackedSet.Contains($RelFwd)) {
        $Untracked.Add($RelFwd)
    }
    $Entries.Add([PSCustomObject]@{ Arc = $RelFwd; Src = $src })
}

function Add-DirTree([string]$TopRel, [bool]$MustBeTracked, [string]$SrcBase = "") {
    $rawBase = if ($SrcBase) { $SrcBase } else { Join-Path $Root ($TopRel -replace '/', '\') }
    if (-not (Test-Path -LiteralPath $rawBase -PathType Container)) {
        throw "[package] missing required folder: $TopRel ($rawBase)"
    }
    $base = (Resolve-Path -LiteralPath $rawBase).Path.TrimEnd('\', '/')
    $stack = [System.Collections.Generic.Stack[string]]::new()
    $stack.Push($base)
    $collected = [System.Collections.Generic.List[object]]::new()
    while ($stack.Count -gt 0) {
        $cur = $stack.Pop()
        foreach ($d in (Get-ChildItem -LiteralPath $cur -Directory -Force)) {
            if ($ExclDirs.Contains($d.Name) -or $d.Name.StartsWith(".git")) { continue }
            $stack.Push($d.FullName)
        }
        foreach ($f in (Get-ChildItem -LiteralPath $cur -File -Force)) {
            if (Test-ExcludedFile $f.Name) { continue }
            $relSub = $f.FullName.Substring($base.Length).TrimStart('\', '/') -replace '\\', '/'
            $arc = if ($relSub) { "$TopRel/$relSub" } else { $TopRel }
            $collected.Add([PSCustomObject]@{ Arc = $arc; Src = $f.FullName })
        }
    }
    foreach ($item in ($collected | Sort-Object { $_.Arc.ToLowerInvariant() })) {
        if ($MustBeTracked -and $TrackedSet -and -not $TrackedSet.Contains($item.Arc)) {
            $Untracked.Add($item.Arc)
        }
        $Entries.Add($item)
    }
}

$Entries.Add([PSCustomObject]@{ Arc = "polysprite.exe"; Src = $BuiltExe })
foreach ($f in $AppFiles) { Add-RelFile $f $true }

# Stage MSVC CRT/OpenMP DLLs + runtime.manifest (top-level files only) and runtime/ort/.
foreach ($f in (Get-ChildItem -LiteralPath $StageRuntimeDir -File -Force)) {
    if (Test-ExcludedFile $f.Name) { continue }
    $Entries.Add([PSCustomObject]@{ Arc = "runtime/$($f.Name)"; Src = $f.FullName })
}
Add-DirTree "runtime/ort" $false $OrtSourceDir

Add-DirTree "app" $true
Add-DirTree "LICENSES" $true
# The licence texts of the Rust crates linked into polysprite.exe; built here, so it is not a tracked file.
$CrateLicenses = Join-Path $PackageDir "rust-crates.txt"
& $HelperPython "$PSScriptRoot\crate_licenses.py" $CrateLicenses
if ($LASTEXITCODE -ne 0) { throw "crate_licenses.py failed (exit $LASTEXITCODE)" }
$Entries.Add([PSCustomObject]@{ Arc = "LICENSES/rust-crates.txt"; Src = $CrateLicenses })
Add-DirTree "plugins" $true
foreach ($df in $ShippedDocs) { Add-RelFile $df $true }

# The only LoRAs and adapters a models package may carry: our own, plus the reference adapter the app
# requires (credited in THIRD_PARTY_NOTICES.md). Anything else under anima\loras\ or anima\adapters\ stays out.
$BundledLoras = [System.Collections.Generic.HashSet[string]]::new([string[]]@(
    "anima/adapters/front_tpose.safetensors",
    "anima/adapters/alpha.safetensors",
    "anima/adapters/mvpaint.safetensors",
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
    "anima/loras/pixel_art.safetensors",
    "anima/loras/gamecg.safetensors",
    "anima/loras/pixel_painterly.safetensors",
    "anima/loras/pixel_retro.safetensors"
), [System.StringComparer]::OrdinalIgnoreCase)

$ModelFileCount = 0
if ($IncludeModels) {
    $modelsSrcRaw = if ($ModelsDir -and $ModelsDir.Trim()) {
        $ModelsDir.Trim()
    } elseif ($env:POLYSPRITE_MODELS_ROOT -and $env:POLYSPRITE_MODELS_ROOT.Trim()) {
        $env:POLYSPRITE_MODELS_ROOT.Trim()
    } else {
        Join-Path $Root "data"
    }
    $ResolvedModels = Resolve-ModelsDir $modelsSrcRaw
    $ModelExclDirs = [System.Collections.Generic.HashSet[string]]::new([string[]]@(".cache", ".locks", "__pycache__", ".git"), [System.StringComparer]::OrdinalIgnoreCase)
    $ModelExclNames = [System.Collections.Generic.HashSet[string]]::new([string[]]@("thumbs.db", ".ds_store", "desktop.ini", "cachedir.tag"), [System.StringComparer]::OrdinalIgnoreCase)
    $ModelExclSuffixes = @(".tmp", ".part", ".metadata")
    $ModelBytes = [int64]0
    $ModelWeightCount = 0
    $modelCollected = [System.Collections.Generic.List[object]]::new()
    $mStack = [System.Collections.Generic.Stack[string]]::new()
    $mStack.Push($ResolvedModels)
    while ($mStack.Count -gt 0) {
        $cur = $mStack.Pop()
        foreach ($d in (Get-ChildItem -LiteralPath $cur -Directory -Force)) {
            if ($d.Name.Equals(".polysprite_downloading", [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "[package] Unfinished model download detected: $($d.FullName)"
            }
            if ($ModelExclDirs.Contains($d.Name) -or $d.Name.StartsWith(".git")) { continue }
            $mStack.Push($d.FullName)
        }
        foreach ($f in (Get-ChildItem -LiteralPath $cur -File -Force)) {
            if ($f.Name.Equals(".polysprite_downloading", [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "[package] Unfinished model download detected: $($f.FullName)"
            }
            $fLow = $f.Name.ToLowerInvariant()
            if ($ModelExclNames.Contains($fLow) -or $fLow.StartsWith(".git")) { continue }
            $skipModelFile = $false
            foreach ($ms in $ModelExclSuffixes) {
                if ($fLow.EndsWith($ms)) { $skipModelFile = $true; break }
            }
            if ($skipModelFile) { continue }
            $relSub = $f.FullName.Substring($ResolvedModels.Length).TrimStart('\', '/') -replace '\\', '/'
            if (($relSub -like "anima/loras/*" -or $relSub -like "anima/adapters/*") -and -not $BundledLoras.Contains($relSub)) {
                Write-Host "[package] Leaving out $relSub (not on the bundled LoRA list)" -ForegroundColor Yellow
                continue
            }
            $modelCollected.Add([PSCustomObject]@{ Arc = "data/models/$relSub"; Src = $f.FullName; Len = $f.Length; Low = $fLow })
        }
    }
    foreach ($m in ($modelCollected | Sort-Object { $_.Arc.ToLowerInvariant() })) {
        $Entries.Add([PSCustomObject]@{ Arc = $m.Arc; Src = $m.Src })
        $ModelFileCount++
        $ModelBytes += $m.Len
        foreach ($ws in $WeightSuffixes) {
            if ($m.Low.EndsWith($ws)) { $ModelWeightCount++; break }
        }
    }
    if ($ModelWeightCount -eq 0) {
        throw "[package] no model weight files found under $ResolvedModels"
    }
    Write-Host ("[package] Bundling {0} model files ({1:N2} GB) from {2}" -f $ModelFileCount, ($ModelBytes / 1GB), $ResolvedModels) -ForegroundColor Cyan
}

if ($Untracked.Count -gt 0 -and -not $AllowUntracked) {
    throw ("[package] $($Untracked.Count) file(s) in shipped folders are not tracked by git (commit them or pass -AllowUntracked):`n  " + ($Untracked -join "`n  "))
}

# Check for unpulled Git LFS pointer files
$LfsMagic = [System.Text.Encoding]::ASCII.GetBytes("version https://git-lfs.github.com/spec/")
foreach ($e in $Entries) {
    $fi = Get-Item -LiteralPath $e.Src
    if ($fi.Length -le 1024 -and $fi.Length -ge $LfsMagic.Length) {
        $head = [byte[]]::new($LfsMagic.Length)
        $fs = [System.IO.File]::OpenRead($e.Src)
        try { [void]$fs.Read($head, 0, $head.Length) } finally { $fs.Dispose() }
        $same = $true
        for ($i = 0; $i -lt $LfsMagic.Length; $i++) {
            if ($head[$i] -ne $LfsMagic[$i]) { $same = $false; break }
        }
        if ($same) { throw "[package] Git LFS pointer file instead of real weights: $($e.Arc)" }
    }
}

# Write a temporary ZIP, then inspect the actual filenames and decompressed contents.
New-Item -ItemType Directory -Force $OutDir | Out-Null
$ZipName = if ($IncludeModels) { "Polysprite-$Version-win64-models.zip" } else { "Polysprite-$Version-win64.zip" }
$ZipPath = Join-Path $OutDir $ZipName
$TmpZip = "$ZipPath.partial"
if (Test-Path -LiteralPath $TmpZip) { Remove-Item -LiteralPath $TmpZip -Force }

$Sorted = $Entries | Sort-Object { $_.Arc.ToLowerInvariant() }
$TotalBytes = [int64]0
$Sw = [System.Diagnostics.Stopwatch]::StartNew()

$ZipFs = [System.IO.File]::Open($TmpZip, [System.IO.FileMode]::Create, [System.IO.FileAccess]::ReadWrite)
try {
    $Archive = [System.IO.Compression.ZipArchive]::new($ZipFs, [System.IO.Compression.ZipArchiveMode]::Create, $true)
    try {
        foreach ($e in $Sorted) {
            $arcLow = $e.Arc.ToLowerInvariant()
            $store = $false
            foreach ($s in $StoreSuffixes) {
                if ($arcLow.EndsWith($s)) { $store = $true; break }
            }
            $level = if ($store) { [System.IO.Compression.CompressionLevel]::NoCompression } else { [System.IO.Compression.CompressionLevel]::Optimal }
            $entry = $Archive.CreateEntry("Polysprite/$($e.Arc)", $level)
            $fi = Get-Item -LiteralPath $e.Src
            $TotalBytes += $fi.Length
            if ($fi.LastWriteTime.Year -ge 1980) {
                $entry.LastWriteTime = [System.DateTimeOffset]$fi.LastWriteTime
            }

            $inFs = [System.IO.File]::OpenRead($e.Src)
            $outStream = $entry.Open()
            try {
                $inFs.CopyTo($outStream)
            } finally {
                $outStream.Dispose()
                $inFs.Dispose()
            }
        }
    } finally {
        $Archive.Dispose()
    }
} finally {
    $ZipFs.Dispose()
}

$ScanPath = [System.IO.Path]::ChangeExtension($ZipPath, ".scan.json")
try {
    & $HelperPython "$PSScriptRoot\scan_release.py" $TmpZip --report $ScanPath
    if ($LASTEXITCODE -ne 0) { throw "[package] Release scan failed; see $ScanPath" }
    $CleanHits = (Get-Content -Raw -Encoding UTF8 $ScanPath | ConvertFrom-Json).scan_hits
} catch {
    Remove-Item -LiteralPath $TmpZip -Force
    throw
}

if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
Move-Item -LiteralPath $TmpZip -Destination $ZipPath

# --- 5. SHA-256 & Scan Report -----------------------------------------------------------
$Sha = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$ZipLeaf = Split-Path -Leaf $ZipPath
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText("$ZipPath.sha256", "$Sha *$ZipLeaf`n", $Utf8NoBom)

$SumLines = @(
    Get-ChildItem -LiteralPath $OutDir -Filter "Polysprite-$Version-win64*.zip.sha256" -File |
        Sort-Object Name |
        ForEach-Object { ([System.IO.File]::ReadAllText($_.FullName)).TrimEnd("`r", "`n") }
)
[System.IO.File]::WriteAllText((Join-Path $OutDir "SHA256SUMS.txt"), (($SumLines -join "`n") + "`n"), $Utf8NoBom)

$Sw.Stop()
$ZippedBytes = (Get-Item -LiteralPath $ZipPath).Length
$Report = [ordered]@{
    zip            = $ZipLeaf
    files          = $Sorted.Count
    model_files    = $ModelFileCount
    include_models = [bool]$IncludeModels
    unzipped_bytes = $TotalBytes
    zipped_bytes   = $ZippedBytes
    sha256         = $Sha
    seconds        = [Math]::Round($Sw.Elapsed.TotalSeconds, 1)
    scan_hits      = $CleanHits
}
[System.IO.File]::WriteAllText($ScanPath, ($Report | ConvertTo-Json -Depth 6), $Utf8NoBom)

Write-Host ""
Write-Host ("[package] Done: {0}  ({1:N1} MB zipped, {2:N1} MB unzipped, {3} files, {4:N1} s)" -f `
    $ZipLeaf, ($ZippedBytes / 1MB), ($TotalBytes / 1MB), $Sorted.Count, $Sw.Elapsed.TotalSeconds) -ForegroundColor Green
Write-Host "    SHA-256 $Sha"
