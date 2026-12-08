param(
    [string]$Model = "",
    [string]$ServerExe = "",
    [string]$Tokenizer = "",
    [string]$ExternalBenchScript = ""
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Model) { $Model = Join-Path $RepoRoot 'weights\ink4060-12g-tight.ik4060' }
if (-not $ServerExe) { $ServerExe = Join-Path $RepoRoot 'build\ink4060_server.exe' }

# Clean up any leftover process just in case
Get-Process -Name ink4060_server -ErrorAction SilentlyContinue | Stop-Process -Force

$dmonLog = Join-Path $RepoRoot 'phase5_dmon.log'
$srvLog  = Join-Path $RepoRoot 'phase5_server.log'
$srvErr  = Join-Path $RepoRoot 'phase5_server.err'
Remove-Item $dmonLog, $srvLog, $srvErr -ErrorAction SilentlyContinue

$argStr = "--model `"$Model`" --port 18088 --no-open"
if ($Tokenizer) { $argStr += " --tokenizer `"$Tokenizer`"" }
$dmon = Start-Process -FilePath "nvidia-smi" -ArgumentList "dmon -s mt -d 1" -RedirectStandardOutput $dmonLog -PassThru -NoNewWindow
$srv  = Start-Process -FilePath $ServerExe -ArgumentList $argStr -RedirectStandardOutput $srvLog -RedirectStandardError $srvErr -PassThru -NoNewWindow

try {
  $ready = $false
  for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try {
      $h = Invoke-RestMethod -Uri "http://127.0.0.1:18088/health" -TimeoutSec 2
      if ($h.status -eq "ok") { $ready = $true; break }
    } catch {}
    if ($srv.HasExited) { break }
  }
  Write-Output "=== SERVER STARTUP LOG ==="
  if (Test-Path $srvLog) { Get-Content $srvLog }
  if (Test-Path $srvErr) { Get-Content $srvErr }
  if (-not $ready) { throw "ink4060_server.exe did not become ready on port 18088!" }

  Write-Output "`n=== RUNNING bench_phase5_win.ps1 ==="
  & (Join-Path $PSScriptRoot 'bench_phase5_win.ps1') -Url "http://127.0.0.1:18088"

  if ($ExternalBenchScript -and (Test-Path $ExternalBenchScript)) {
    Write-Output "`n=== RUNNING $ExternalBenchScript -Url http://127.0.0.1:18088 ==="
    & $ExternalBenchScript -Url "http://127.0.0.1:18088"
  }
} finally {
  if ($srv -and -not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }
  if ($dmon -and -not $dmon.HasExited) { Stop-Process -Id $dmon.Id -Force }
  Start-Sleep -Seconds 1
  Write-Output "`n=== VRAM & PCIE SUMMARY (phase5_dmon.log) ==="
  if (Test-Path $dmonLog) {
    $lines = Get-Content $dmonLog | Where-Object { $_ -notmatch '^#' -and $_.Trim() -ne '' }
    $maxFb = 0; $rxSum = 0.0; $txSum = 0.0; $rxMax = 0.0; $txMax = 0.0; $cnt = 0; $steadyCnt = 0
    foreach ($ln in $lines) {
      $p = ($ln.Trim() -split '\s+')
      if ($p.Length -ge 6) {
        $fb = [int]$p[1]; $rx = [double]$p[4]; $tx = [double]$p[5]
        if ($fb -gt $maxFb) { $maxFb = $fb }
        $cnt++
        if ($cnt -gt 35) {
          $rxSum += $rx; $txSum += $tx
          if ($rx -gt $rxMax) { $rxMax = $rx }
          if ($tx -gt $txMax) { $txMax = $tx }
          $steadyCnt++
        }
      }
    }
    $rxAvg = if ($steadyCnt -gt 0) { [math]::Round($rxSum / $steadyCnt, 2) } else { 0 }
    $txAvg = if ($steadyCnt -gt 0) { [math]::Round($txSum / $steadyCnt, 2) } else { 0 }
    Write-Output "Samples=$cnt (steady=$steadyCnt) | Peak FB=$maxFb MiB | Steady PCIe RX avg=$rxAvg MB/s (max=$rxMax) | TX avg=$txAvg MB/s (max=$txMax)"
  }
}
