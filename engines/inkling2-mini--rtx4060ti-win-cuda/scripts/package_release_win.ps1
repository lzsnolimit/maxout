param(
    [string]$Version = "v1.0.0",
    [string]$OutDir = "",
    [string]$ModelPath = "",
    [string]$ToolsDir = $env:INK4060_TOOLS_DIR
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot 'dist' }
if (-not $ModelPath) { $ModelPath = Join-Path $RepoRoot 'weights\ink4060-12g-tight.ik4060' }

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
        if (Test-Path $cand) { $vcvars = $cand; $vsRoot = Split-Path (Split-Path (Split-Path $cand)); break }
    }
}
if (-not $vcvars) {
    throw "Could not locate Visual Studio 2022 vcvars64.bat via vswhere.exe."
}

# 2. Auto-detect CUDA Toolkit
$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot -or -not (Test-Path (Join-Path $cudaRoot 'bin\nvcc.exe'))) {
    $cudaBase = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $cudaBase) {
        $latest = Get-ChildItem $cudaBase -Directory | Sort-Object Name -Descending | Where-Object { Test-Path (Join-Path $_.FullName 'bin\nvcc.exe') } | Select-Object -First 1
        if ($latest) { $cudaRoot = $latest.FullName }
    }
}
if (-not $cudaRoot -or -not (Test-Path (Join-Path $cudaRoot 'bin\nvcc.exe'))) {
    throw "Could not locate CUDA Toolkit (nvcc.exe)."
}
$cudaBin = Join-Path $cudaRoot 'bin'

# 3. Import vcvars64 environment
$envDump = cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}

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

# Build clean portable static-runtime Release binary (/MT + cudart_static, dual arch sm_89 + sm_120a)
$buildDir = Join-Path $RepoRoot 'build-release'
cmake -S . -B $buildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CUDA_COMPILER=$cudaBin\nvcc.exe" `
    "-DCMAKE_CUDA_ARCHITECTURES=89;120a" `
    -DINK4060_STATIC_RUNTIME=ON
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $buildDir --target ink4060_server --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$srcExe = Join-Path $buildDir 'ink4060_server.exe'
if (-not (Test-Path $srcExe)) { throw "Missing built executable: $srcExe" }

# Verify ZERO external CUDA Toolkit or MSVC runtime DLL dependencies
Write-Output "`n=== DLL Dependency Check (dumpbin /dependents) ==="
$deps = & dumpbin.exe /nologo /dependents $srcExe
$deps | Out-Host
$badDeps = $deps | Select-String -Pattern 'cudart64|vcruntime|msvcp|ucrtbase' -CaseSensitive:$false
if ($badDeps) {
    throw "Portable release binary unexpectedly depends on non-OS runtime DLLs: $badDeps"
}
Write-Output "[PASS] Zero cudart64 / vcruntime / msvcp DLL dependencies!"

# Stage clean portable folder containing ONLY ink4060.exe + start.bat + SHA256SUMS.txt
$stageDir = Join-Path $OutDir "ink4060-$Version-win-x64"
if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

$dstExe = Join-Path $stageDir 'ink4060.exe'
$dstBat = Join-Path $stageDir 'start.bat'
Copy-Item -Force $srcExe $dstExe
Copy-Item -Force (Join-Path $RepoRoot 'start.bat') $dstBat

# Generate SHA256SUMS.txt (includes model SHA-256 so start.bat auto-verifies downloads!)
$shaExe = (Get-FileHash -Algorithm SHA256 $dstExe).Hash.ToLower()
$shaBat = (Get-FileHash -Algorithm SHA256 $dstBat).Hash.ToLower()
$sumsPath = Join-Path $stageDir 'SHA256SUMS.txt'
$sumLines = @(
    "$shaExe  ink4060.exe"
    "$shaBat  start.bat"
)
if ($ModelPath -and (Test-Path $ModelPath)) {
    Write-Output "Computing SHA-256 of model ($ModelPath)..."
    $shaModel = (Get-FileHash -Algorithm SHA256 $ModelPath).Hash.ToLower()
    $modelName = [System.IO.Path]::GetFileName($ModelPath)
    $sumLines += "$shaModel  $modelName"
}
$sumLines | Set-Content -Path $sumsPath -Encoding Ascii

# Create portable Release ZIP
$zipPath = Join-Path $OutDir "ink4060-$Version-win-x64.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path "$stageDir\*" -DestinationPath $zipPath -CompressionLevel Optimal

$zipInfo = Get-Item $zipPath
Write-Output "`n=== PORTABLE RELEASE PACKAGE READY ==="
Write-Output ("ZIP      : {0} ({1:N2} MiB)" -f $zipInfo.FullName, ($zipInfo.Length / 1MB))
Write-Output "Contents :"
Get-ChildItem $stageDir | ForEach-Object { Write-Output ("  - {0} ({1:N0} B)" -f $_.Name, $_.Length) }
Write-Output "SHA256SUMS.txt:"
Get-Content $sumsPath
