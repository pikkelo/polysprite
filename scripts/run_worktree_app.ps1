[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 7866,
    [string]$SandboxRoot,
    [string]$ModelsRoot,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

if ($Port -eq 7865) {
    throw 'Port 7865 belongs to the live desktop app. Choose another port with -Port.'
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$commonDirOutput = & git -C $repoRoot rev-parse --path-format=absolute --git-common-dir
if ($LASTEXITCODE -ne 0) {
    throw "Could not locate the shared Git checkout for $repoRoot."
}
$commonDir = ([string]$commonDirOutput).Trim()
$mainRoot = Split-Path -Parent $commonDir

$hostPath = $null
if ($env:POLYSPRITE_RUST_EXE -and (Test-Path -LiteralPath $env:POLYSPRITE_RUST_EXE -PathType Leaf)) {
    $hostPath = (Resolve-Path -LiteralPath $env:POLYSPRITE_RUST_EXE).Path
} else {
    # This checkout's published build (cargo xtask build), found by its native fingerprint.
    $python = Join-Path $mainRoot '.work\venv\tests\Scripts\python.exe'
    $hostPath = ([string](& $python (Join-Path $repoRoot 'scripts\native_artifacts.py') host)).Trim()
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hostPath -PathType Leaf)) {
        throw "No build of this checkout's native sources: run cargo xtask build, or set POLYSPRITE_RUST_EXE to a polysprite.exe (published builds are in $mainRoot\.work\host)."
    }
}

# Optional ONNX Runtime folder (this checkout's runtime\ort when present, else main's).
$ortDir = Join-Path $repoRoot 'runtime\ort'
if (-not (Test-Path -LiteralPath $ortDir -PathType Container)) {
    $ortDir = Join-Path $mainRoot 'runtime\ort'
}

if (-not $SandboxRoot) {
    $worktreeName = Split-Path -Leaf $repoRoot
    $SandboxRoot = Join-Path $mainRoot ".work\run\$worktreeName"
}
if (-not [System.IO.Path]::IsPathRooted($SandboxRoot)) {
    $SandboxRoot = Join-Path $repoRoot $SandboxRoot
}
$SandboxRoot = [System.IO.Path]::GetFullPath($SandboxRoot)
$pathComparison = [System.StringComparison]::OrdinalIgnoreCase
$runRoot = [System.IO.Path]::GetFullPath((Join-Path $mainRoot '.work\run')) + [System.IO.Path]::DirectorySeparatorChar
$inRunRoot = $SandboxRoot.StartsWith($runRoot, $pathComparison)
foreach ($protectedRoot in @($repoRoot, $mainRoot)) {
    if ($inRunRoot) { break }
    $protectedPath = [System.IO.Path]::GetFullPath($protectedRoot).TrimEnd([char[]]@('\', '/'))
    if ($SandboxRoot.Equals($protectedPath, $pathComparison) -or
        $SandboxRoot.StartsWith($protectedPath + [System.IO.Path]::DirectorySeparatorChar, $pathComparison)) {
        throw "Keep the writable sandbox in <repo>\.work\run or outside both checkouts: $SandboxRoot"
    }
}

if ($ModelsRoot) {
    if (-not (Test-Path -LiteralPath $ModelsRoot -PathType Container)) {
        throw "The requested models folder does not exist: $ModelsRoot"
    }
    $modelsRootPath = (Resolve-Path -LiteralPath $ModelsRoot).Path
} else {
    $modelsRootPath = Join-Path $SandboxRoot 'models'
}

$requestedPort = $Port
$portProbe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
try {
    $portProbe.Start()
}
catch {
    $portProbe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    try {
        $portProbe.Start()
        $Port = $portProbe.LocalEndpoint.Port
        Write-Warning "Port $requestedPort is unavailable; using free port $Port."
    }
    catch {
        throw "Could not reserve a studio port. Choose another with -Port; 7865 is reserved for the live app."
    }
}
finally {
    $portProbe.Stop()
}

$env:POLYSPRITE_ROOT = $repoRoot
$env:POLYSPRITE_DEV = '1'
$env:POLYSPRITE_PORT = [string]$Port
if (Test-Path -LiteralPath $ortDir -PathType Container) {
    $env:POLYSPRITE_ORT_DIR = $ortDir
}
$env:POLYSPRITE_DATA_DIR = Join-Path $SandboxRoot 'data'
$env:POLYSPRITE_PROJECTS_DIR = Join-Path $SandboxRoot 'projects'
$env:POLYSPRITE_LOGS_DIR = Join-Path $SandboxRoot 'logs'
$env:POLYSPRITE_EXPORTS_DIR = Join-Path $SandboxRoot 'exports'
$env:POLYSPRITE_SETTINGS_PATH = Join-Path $SandboxRoot 'settings.json'
$env:POLYSPRITE_MODELS_ROOT = $modelsRootPath

Write-Host "Worktree app: $repoRoot"
Write-Host "Published host: $hostPath"
Write-Host "Studio port: $Port"
Write-Host "Sandbox: $SandboxRoot"
Write-Host "Models root: $modelsRootPath"
if ($ModelsRoot) {
    Write-Warning 'This models folder is shared. Do not download, replace, or delete models while testing.'
}
Write-Host "Request-size logs: $(Join-Path $SandboxRoot 'logs\engine.log')"

if ($DryRun) {
    Write-Host 'Dry run complete; the app was not started.'
    exit 0
}

New-Item -ItemType Directory -Force -Path $SandboxRoot | Out-Null
& $hostPath
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
