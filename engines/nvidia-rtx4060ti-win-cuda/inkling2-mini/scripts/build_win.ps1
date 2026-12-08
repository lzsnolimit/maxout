param(
    [string]$BuildDir = "",
    [string]$ToolsDir = $env:INK4060_TOOLS_DIR,
    [string]$CudaArchs = "89;120a",
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $RepoRoot 'build' }

# 1. Auto-detect Visual Studio 2022 (vcvars64.bat) via vswhere.exe
$vcvars = $null
$vsRoot = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vsRoot = (& $vswhere -latest -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
}
if ($vsRoot) {
    $cand = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path $cand) { $vcvars = $cand }
}
if (-not $vcvars -and $env:VCINSTALLDIR) {
    $cand = Join-Path $env:VCINSTALLDIR 'Auxiliary\Build\vcvars64.bat'
    if (Test-Path $cand) { $vcvars = $cand }
}
if (-not $vcvars) {
    foreach ($ed in @('BuildTools', 'Community', 'Professional', 'Enterprise')) {
        $cand = "C:\Program Files\Microsoft Visual Studio\2022\$ed\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $cand) { $vcvars = $cand; $vsRoot = Split-Path (Split-Path (Split-Path $cand)) ; break }
    }
}
if (-not $vcvars) {
    throw "Could not locate Visual Studio 2022 vcvars64.bat via vswhere.exe. Install VS 2022 C++ Build Tools."
}

# 2. Auto-detect CUDA Toolkit via $env:CUDA_PATH or standard NVIDIA GPU Computing Toolkit directory
$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot -or -not (Test-Path (Join-Path $cudaRoot 'bin\nvcc.exe'))) {
    $cudaBase = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $cudaBase) {
        $latest = Get-ChildItem $cudaBase -Directory | Sort-Object Name -Descending | Where-Object { Test-Path (Join-Path $_.FullName 'bin\nvcc.exe') } | Select-Object -First 1
        if ($latest) { $cudaRoot = $latest.FullName }
    }
}
if (-not $cudaRoot -or -not (Test-Path (Join-Path $cudaRoot 'bin\nvcc.exe'))) {
    throw "Could not locate CUDA Toolkit (nvcc.exe). Set CUDA_PATH or install CUDA Toolkit."
}
$cudaBin = Join-Path $cudaRoot 'bin'

# 3. Import vcvars64 environment into PowerShell
$envDump = cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}

# 4. Auto-detect cmake.exe and ninja.exe (PATH -> VS bundled -> ToolsDir -> Program Files)
function Find-ToolBin([string]$ExeName) {
    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd) { return Split-Path $cmd.Source -Parent }
    if ($vsRoot) {
        $vsFound = Get-ChildItem (Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake') -Recurse -Filter $ExeName -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($vsFound) { return $vsFound.DirectoryName }
    }
    if ($ToolsDir -and (Test-Path $ToolsDir)) {
        $tFound = Get-ChildItem $ToolsDir -Recurse -Filter $ExeName -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($tFound) { return $tFound.DirectoryName }
    }
    if ($ExeName -eq 'cmake.exe' -and (Test-Path 'C:\Program Files\CMake\bin\cmake.exe')) {
        return 'C:\Program Files\CMake\bin'
    }
    return $null
}

$extraPaths = @($cudaBin)
foreach ($tool in @('cmake.exe', 'ninja.exe')) {
    $dir = Find-ToolBin $tool
    if (-not $dir) {
        throw "Could not locate $tool. Add it to PATH or pass -ToolsDir <dir> (or set INK4060_TOOLS_DIR)."
    }
    $extraPaths += $dir
}
$env:PATH = (($extraPaths | Select-Object -Unique) -join ';') + ';' + $env:PATH
$env:CUDA_PATH = $cudaRoot
$env:CUDACXX = Join-Path $cudaBin 'nvcc.exe'

Set-Location $RepoRoot
if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

cmake -S . -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CUDA_COMPILER=$cudaBin\nvcc.exe" `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $BuildDir --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output "BUILD SUCCEEDED! ($BuildDir)"
