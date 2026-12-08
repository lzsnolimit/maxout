param(
    [string]$Phase = "12",
    [string]$Model = "",
    [string]$ModelSq15 = "",
    [string]$ServerExe = ""
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

$model = if ($Model) { $Model } else { Join-Path $RepoRoot 'weights\ink4060-12g-tight.ik4060' }
$modelSq15 = if ($ModelSq15) { $ModelSq15 } else { Join-Path $RepoRoot 'weights\ink4060-sq15-nvfp4.ik4060' }
$srvExe = if ($ServerExe) { $ServerExe } else { Join-Path $RepoRoot 'build\ink4060_server.exe' }
$port = 18088
$url = "http://127.0.0.1:$port"

function Stop-Srv {
    Get-Process ink4060_server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 700
}

function Start-Srv([string[]]$argList, [string]$logFile) {
    Stop-Srv
    if (Test-Path $logFile) { Remove-Item -Force $logFile }
    $errFile = "$logFile.err"
    if (Test-Path $errFile) { Remove-Item -Force $errFile }
    $p = Start-Process -FilePath $srvExe -ArgumentList $argList -RedirectStandardOutput $logFile -RedirectStandardError $errFile -PassThru -NoNewWindow
    for ($i = 0; $i -lt 180; $i++) {
        if ($p.HasExited) {
            Write-Output "SERVER EXITED PREMATURELY (code $($p.ExitCode)):"
            Get-Content $logFile -ErrorAction SilentlyContinue
            Get-Content $errFile -ErrorAction SilentlyContinue
            throw "Server crashed on startup"
        }
        try {
            $h = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
            if ($h.status -eq 'ok') { return $p }
        } catch {}
        Start-Sleep -Milliseconds 500
    }
    throw "Server health check timed out"
}

function Get-MetricsMap {
    $txt = Invoke-RestMethod -Uri "$url/metrics" -TimeoutSec 5
    $m = @{}
    foreach ($line in ($txt -split "`n")) {
        $l = $line.Trim()
        if ($l -eq '' -or $l.StartsWith('#')) { continue }
        $parts = $l -split '\s+'
        if ($parts.Length -ge 2) { $m[$parts[0]] = [double]$parts[1] }
    }
    return $m
}

function Send-Chat([string]$sys, [string]$user, [int]$maxTok = 48) {
    $msgs = @()
    if ($sys -ne '') { $msgs += @{ role = 'system'; content = $sys } }
    $msgs += @{ role = 'user'; content = $user }
    $body = @{ model = 'ink4060-inkling-2-mini'; messages = $msgs; max_tokens = $maxTok; temperature = 0.0; draft = $true } | ConvertTo-Json -Depth 6 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-RestMethod -Uri "$url/v1/chat/completions" -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
    $sw.Stop()
    return [PSCustomObject]@{
        WallMs = [math]::Round($sw.Elapsed.TotalMilliseconds, 1)
        PromptTok = $resp.usage.prompt_tokens
        CompTok = $resp.usage.completion_tokens
        Text = $resp.choices[0].message.content
    }
}

function Make-Codebase([string]$tag, [string]$secret, [int]$blocks) {
    $sb = [System.Text.StringBuilder]::new($blocks * 300)
    [void]$sb.AppendLine("# Repository: $tag | Secret Build Token: $secret")
    for ($i = 0; $i -lt $blocks; $i++) {
        [void]$sb.AppendLine("def module_${tag}_fn_${i}(x, y):`n    # Compute deterministic checksum for module ${tag} step ${i}`n    acc = (x * $((($i * 13) % 97) + 3) + y * $((($i * 7) % 53) + 5)) % 1000003`n    return acc ^ $(($i * 31) % 65535)`n")
    }
    return $sb.ToString()
}

if ($Phase -eq "12" -or $Phase -eq "all") {
    # ==============================================================================
    # SCENARIO 1: RAM -> SSD Offload under tight RAM budget (128 MiB) & 20K pool
    # ==============================================================================
    Write-Output "======================================================================"
    Write-Output "SCENARIO 1: RAM -> SSD OFFLOAD & SSD -> VRAM PROMOTION (16K, DSpark ON)"
    Write-Output "======================================================================"
    $e2eDir1 = Join-Path $RepoRoot 'kv_cache_srv_e2e'
    if (Test-Path $e2eDir1) { Remove-Item -Recurse -Force $e2eDir1 }

    $log1 = Join-Path $RepoRoot 'srv_e2e_1.log'
    $p1 = Start-Srv @('--model', $model, '--port', "$port", '--max-total-ctx', '20000', '--ram-cache-mib', '128', '--ssd-cache-dir', $e2eDir1, '--ssd-cache-gb', '200', '--no-open') $log1
    Get-Content $log1 | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE'

    $codeA = (Make-Codebase 'ALPHA' 'ALPHA-9182-COBALT' 260) + "`nQuestion: What is the exact Secret Build Token for Repository ALPHA? Reply with ONLY the token."
    $codeB = (Make-Codebase 'BRAVO' 'BRAVO-4471-AMBER' 260) + "`nQuestion: What is the exact Secret Build Token for Repository BRAVO? Reply with ONLY the token."

    $rA1 = Send-Chat '' $codeA 48
    $mA1 = Get-MetricsMap
    Write-Output ("  [Req A Cold ] prompt={0} wall={1}ms comp={2} reused_tot={3} ssd_blks={4} ram_to_ssd={5} dspark_rnds={6} ans=`"{7}`"" -f $rA1.PromptTok, $rA1.WallMs, $rA1.CompTok, $mA1['ink4060_prefix_reused_tokens_total'], $mA1['ink4060_prefix_ssd_blocks_stored'], $mA1['ink4060_prefix_ram_to_ssd_offloads_total'], $mA1['ink4060_dspark_rounds_total'], ($rA1.Text -replace '\r?\n',' '))

    $rB1 = Send-Chat '' $codeB 48
    $mB1 = Get-MetricsMap
    Write-Output ("  [Req B Evict] prompt={0} wall={1}ms comp={2} ram_used_mib={3:N1} ssd_offloaded={4} ram_to_ssd={5} ssd_used_mib={6:N1} ans=`"{7}`"" -f $rB1.PromptTok, $rB1.WallMs, $rB1.CompTok, ($mB1['ink4060_prefix_ram_used_bytes']/1MB), $mB1['ink4060_prefix_ssd_blocks_offloaded'], $mB1['ink4060_prefix_ram_to_ssd_offloads_total'], ($mB1['ink4060_prefix_ssd_used_bytes']/1MB), ($rB1.Text -replace '\r?\n',' '))

    $rA2 = Send-Chat '' $codeA 48
    $mA2 = Get-MetricsMap
    Write-Output ("  [Req A SSD  ] prompt={0} wall={1}ms comp={2} reused_tot={3} ssd_hits={4} ssd_prom={5} ssd_dspk_hits={6} dspark_rnds={7} exact={8} ans=`"{9}`"" -f $rA2.PromptTok, $rA2.WallMs, $rA2.CompTok, $mA2['ink4060_prefix_reused_tokens_total'], $mA2['ink4060_prefix_ssd_hits_total'], $mA2['ink4060_prefix_ssd_promotions_total'], $mA2['ink4060_prefix_ssd_dspark_hits_total'], $mA2['ink4060_dspark_rounds_total'], ($rA2.Text -eq $rA1.Text), ($rA2.Text -replace '\r?\n',' '))

    if ($mB1['ink4060_prefix_ram_to_ssd_offloads_total'] -le 0) { throw "FAIL: Expected RAM->SSD offloads > 0" }
    if ($mB1['ink4060_prefix_ssd_blocks_offloaded'] -le 0) { throw "FAIL: Expected ssd_blocks_offloaded > 0" }
    if ($mA2['ink4060_prefix_ssd_hits_total'] -le 0) { throw "FAIL: Expected ssd_hits > 0" }
    if ($mA2['ink4060_prefix_ssd_promotions_total'] -le 0) { throw "FAIL: Expected ssd_promotions > 0" }
    if ($rA2.Text -ne $rA1.Text) { throw "FAIL: Req A output mismatch after SSD offload+promote" }
    Stop-Srv
    Remove-Item -Recurse -Force $e2eDir1
    Write-Output "  [PASS] SCENARIO 1 PASSED!"

    # ==============================================================================
    # SCENARIO 2: FULL SERVER STOP + RESTART (64K k8v4 + 2.4K SysPrompt, ALL DEFAULTS!)
    # ==============================================================================
    Write-Output "`n======================================================================"
    Write-Output "SCENARIO 2: FULL SERVER STOP + RESTART (64K k8v4 + 2.4K SYS, AUTO DEFAULTS)"
    Write-Output "======================================================================"
    $defCache = Join-Path $RepoRoot 'kv_cache'
    if (Test-Path $defCache) { Remove-Item -Recurse -Force $defCache }

    $log2a = Join-Path $RepoRoot 'srv_e2e_2a.log'
    $p2a = Start-Srv @('--model', $model, '--port', "$port", '--ssd-cache-dir', $defCache, '--no-open') $log2a
    Get-Content $log2a | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE|READY'
    $h2a = Invoke-RestMethod -Uri "$url/health"
    Write-Output ("  [Health Pre-Restart] " + ($h2a | ConvertTo-Json -Compress))

    $sysPrompt = "You are a senior systems engineer auditing a distributed storage engine.`n" + ((1..80 | ForEach-Object { "Rule #${_}: Always verify CRC64 checksums, enforce atomic rename durability, avoid O(N^2) scans, and preserve strict KV cache isolation across quantization modes." }) -join "`n")
    $code64k = (Make-Codebase 'OMEGA64K' 'OMEGA-6400-TITAN' 1060) + "`nQuestion: What is the exact Secret Build Token for Repository OMEGA64K? Reply with ONLY the token."

    $rSys1 = Send-Chat $sysPrompt "In one short sentence, what is the purpose of atomic file rename?" 48
    Write-Output ("  [Run1 Sys Cold] prompt={0} wall={1}ms comp={2}" -f $rSys1.PromptTok, $rSys1.WallMs, $rSys1.CompTok)

    $r64Cold = Send-Chat '' $code64k 48
    $m2a = Get-MetricsMap
    Write-Output ("  [Run1 64K Cold] prompt={0} wall={1}ms comp={2} ssd_blks={3} ssd_ckpts={4} ssd_dspk={5} ssd_used_mib={6:N1} ram_budget_mib={7:N1} ans=`"{8}`"" -f $r64Cold.PromptTok, $r64Cold.WallMs, $r64Cold.CompTok, $m2a['ink4060_prefix_ssd_blocks_stored'], $m2a['ink4060_prefix_ssd_checkpoints_stored'], $m2a['ink4060_prefix_ssd_dspark_checkpoints_stored'], ($m2a['ink4060_prefix_ssd_used_bytes']/1MB), ($m2a['ink4060_prefix_ram_budget_bytes']/1MB), ($r64Cold.Text -replace '\r?\n',' '))

    Write-Output "  >>> STOPPING ink4060_server.exe (PID $($p2a.Id)) COMPLETELY <<<"
    Stop-Srv
    if (Get-Process ink4060_server -ErrorAction SilentlyContinue) { throw "Server failed to stop" }

    Write-Output "  >>> RESTARTING FRESH ink4060_server.exe PROCESS <<<"
    $log2b = Join-Path $RepoRoot 'srv_e2e_2b.log'
    $p2b = Start-Srv @('--model', $model, '--port', "$port", '--ssd-cache-dir', $defCache, '--no-open') $log2b
    Get-Content $log2b | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE|READY'

    $rSys2 = Send-Chat $sysPrompt "In one short sentence, why verify CRC64 checksums?" 48
    $m2b1 = Get-MetricsMap
    Write-Output ("  [Run2 Sys Post-Restart] prompt={0} wall={1}ms reused_tot={2} ssd_hits={3} ssd_prom={4} ssd_dspk_hits={5} dspark_rnds={6} acc={7:P1}" -f $rSys2.PromptTok, $rSys2.WallMs, $m2b1['ink4060_prefix_reused_tokens_total'], $m2b1['ink4060_prefix_ssd_hits_total'], $m2b1['ink4060_prefix_ssd_promotions_total'], $m2b1['ink4060_prefix_ssd_dspark_hits_total'], $m2b1['ink4060_dspark_rounds_total'], $m2b1['ink4060_dspark_accept_rate'])

    $r64Warm = Send-Chat '' $code64k 48
    $m2b2 = Get-MetricsMap
    Write-Output ("  [Run2 64K Post-Restart] prompt={0} wall={1}ms (speedup={2:N1}x vs cold!) reused_tot={3} ssd_hits={4} ssd_prom={5} ssd_dspk_hits={6} dspark_rnds={7} acc={8:P1} exact={9} ans=`"{10}`"" -f $r64Warm.PromptTok, $r64Warm.WallMs, ($r64Cold.WallMs / [math]::Max(1.0, $r64Warm.WallMs)), $m2b2['ink4060_prefix_reused_tokens_total'], $m2b2['ink4060_prefix_ssd_hits_total'], $m2b2['ink4060_prefix_ssd_promotions_total'], $m2b2['ink4060_prefix_ssd_dspark_hits_total'], $m2b2['ink4060_dspark_rounds_total'], $m2b2['ink4060_dspark_accept_rate'], ($r64Warm.Text -eq $r64Cold.Text), ($r64Warm.Text -replace '\r?\n',' '))

    Write-Output "`n  [Full /metrics Post-Restart Snapshot]:"
    Invoke-RestMethod -Uri "$url/metrics"

    if ($m2b2['ink4060_prefix_ssd_hits_total'] -lt 2) { throw "FAIL: Expected >= 2 SSD hits post-restart" }
    if ($m2b2['ink4060_prefix_ssd_dspark_hits_total'] -lt 2) { throw "FAIL: Expected >= 2 DSpark SSD hits post-restart" }
    if ($m2b2['ink4060_dspark_rounds_total'] -le 0) { throw "FAIL: Expected DSpark ON rounds > 0 post-restart" }
    if ($r64Warm.Text -notmatch 'OMEGA-6400-TITAN') { throw "FAIL: Post-restart 64K answer missing token!" }
    Stop-Srv
    Write-Output "  [PASS] SCENARIO 2 PASSED!"
}

if ($Phase -eq "3" -or $Phase -eq "34" -or $Phase -eq "all") {
    # ==============================================================================
    # SCENARIO 3: kv_quant ISOLATION + FULL STOP/RESTART AT 150K (k4v4, DSpark ON)
    # ==============================================================================
    Write-Output "`n======================================================================"
    Write-Output "SCENARIO 3: kv_quant ISOLATION + 150K FULL STOP/RESTART (k4v4, DSpark ON)"
    Write-Output "======================================================================"
    $defCache = Join-Path $RepoRoot 'kv_cache'
    $log3a = Join-Path $RepoRoot 'srv_e2e_3a.log'
    $p3a = Start-Srv @('--model', $model, '--port', "$port", '--kv-quant', 'k4v4', '--ssd-cache-dir', $defCache, '--no-open') $log3a
    Get-Content $log3a | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE|READY'
    $m3init = Get-MetricsMap
    Write-Output ("  [k4v4 Isolation Check] ssd_blocks_stored={0} (must be 0 from k8v4!) global_ssd_used_mib={1:N1}" -f $m3init['ink4060_prefix_ssd_blocks_stored'], ($m3init['ink4060_prefix_ssd_used_bytes']/1MB))
    if ($m3init['ink4060_prefix_ssd_blocks_stored'] -ne 0) { throw "FAIL: k4v4 loaded blocks from k8v4 namespace!" }

    $code150k = (Make-Codebase 'HYPER150K' 'HYPER-150K-SAPPHIRE' 2460) + "`nQuestion: What is the exact Secret Build Token for Repository HYPER150K? Reply with ONLY the token."
    $r150Cold = Send-Chat '' $code150k 128
    $m3a = Get-MetricsMap
    Write-Output ("  [Run1 150K Cold] prompt={0} wall={1}ms comp={2} ssd_blks={3} ssd_ckpts={4} ssd_dspk={5} ssd_used_mib={6:N1} ans=`"{7}`"" -f $r150Cold.PromptTok, $r150Cold.WallMs, $r150Cold.CompTok, $m3a['ink4060_prefix_ssd_blocks_stored'], $m3a['ink4060_prefix_ssd_checkpoints_stored'], $m3a['ink4060_prefix_ssd_dspark_checkpoints_stored'], ($m3a['ink4060_prefix_ssd_used_bytes']/1MB), ($r150Cold.Text -replace '\r?\n',' '))

    Write-Output "  >>> STOPPING 150K ink4060_server.exe (PID $($p3a.Id)) COMPLETELY <<<"
    Stop-Srv
    Write-Output "  >>> RESTARTING FRESH 150K k4v4 ink4060_server.exe PROCESS <<<"
    $log3b = Join-Path $RepoRoot 'srv_e2e_3b.log'
    $p3b = Start-Srv @('--model', $model, '--port', "$port", '--kv-quant', 'k4v4', '--ssd-cache-dir', $defCache, '--no-open') $log3b
    Get-Content $log3b | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE|READY'

    $r150Warm = Send-Chat '' $code150k 128
    $m3b = Get-MetricsMap
    Write-Output ("  [Run2 150K Post-Restart] prompt={0} wall={1}ms (speedup={2:N1}x vs cold!) reused_tot={3} ssd_hits={4} ssd_prom={5} ssd_dspk_hits={6} dspark_rnds={7} acc={8:P1} exact={9} ans=`"{10}`"" -f $r150Warm.PromptTok, $r150Warm.WallMs, ($r150Cold.WallMs / [math]::Max(1.0, $r150Warm.WallMs)), $m3b['ink4060_prefix_reused_tokens_total'], $m3b['ink4060_prefix_ssd_hits_total'], $m3b['ink4060_prefix_ssd_promotions_total'], $m3b['ink4060_prefix_ssd_dspark_hits_total'], $m3b['ink4060_dspark_rounds_total'], $m3b['ink4060_dspark_accept_rate'], ($r150Warm.Text -eq $r150Cold.Text), ($r150Warm.Text -replace '\r?\n',' '))

    if ($m3b['ink4060_prefix_ssd_hits_total'] -lt 1) { throw "FAIL: Expected SSD hit at 150K post-restart" }
    if ($m3b['ink4060_prefix_ssd_dspark_hits_total'] -lt 1) { throw "FAIL: Expected DSpark SSD hit at 150K post-restart" }
    if ($m3b['ink4060_dspark_rounds_total'] -le 0) { throw "FAIL: Expected DSpark ON rounds > 0 at 150K post-restart" }
    if ($r150Warm.Text -notmatch 'HYPER-150K-SAPPHIRE') { throw "FAIL: Post-restart 150K answer missing token!" }
    Stop-Srv
    Write-Output "  [PASS] SCENARIO 3 PASSED!"
}

if ($Phase -eq "4" -or $Phase -eq "34" -or $Phase -eq "all") {
    # ==============================================================================
    # SCENARIO 4: MODEL MISMATCH ISOLATION (sq15-nvfp4) + DISK BUDGET LRU (400 MiB)
    # ==============================================================================
    Write-Output "`n======================================================================"
    Write-Output "SCENARIO 4: MODEL ISOLATION (sq15-nvfp4) + DISK BUDGET LRU (400 MiB)"
    Write-Output "======================================================================"
    $defCache = Join-Path $RepoRoot 'kv_cache'
    $log4m = Join-Path $RepoRoot 'srv_e2e_4m.log'
    $p4m = Start-Srv @('--model', $modelSq15, '--port', "$port", '--ssd-cache-dir', $defCache, '--no-open') $log4m
    Get-Content $log4m | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE|READY'
    $m4m = Get-MetricsMap
    Write-Output ("  [Model Mismatch Check sq15-nvfp4] ssd_blocks_stored={0} (must be 0 from 12g-tight!) global_ssd_used_mib={1:N1}" -f $m4m['ink4060_prefix_ssd_blocks_stored'], ($m4m['ink4060_prefix_ssd_used_bytes']/1MB))
    if ($m4m['ink4060_prefix_ssd_blocks_stored'] -ne 0) { throw "FAIL: sq15-nvfp4 loaded blocks from 12g-tight!" }
    Stop-Srv

    $lruDir = Join-Path $RepoRoot 'kv_cache_lru_test'
    if (Test-Path $lruDir) { Remove-Item -Recurse -Force $lruDir }
    $log4l = Join-Path $RepoRoot 'srv_e2e_4l.log'
    $p4l = Start-Srv @('--model', $model, '--port', "$port", '--max-total-ctx', '20000', '--ram-cache-mib', '128', '--ssd-cache-dir', $lruDir, '--ssd-cache-mib', '400', '--no-open') $log4l
    Get-Content $log4l | Select-String 'AUTO-CTX|AUTO-RAM|SSD-CACHE'

    $pA = (Make-Codebase 'LRU1' 'LRU1-1111' 260) + "`nQuestion: What is the Secret Build Token for LRU1? Reply with ONLY the token."
    $pB = (Make-Codebase 'LRU2' 'LRU2-2222' 260) + "`nQuestion: What is the Secret Build Token for LRU2? Reply with ONLY the token."
    $pC = (Make-Codebase 'LRU3' 'LRU3-3333' 260) + "`nQuestion: What is the Secret Build Token for LRU3? Reply with ONLY the token."

    $rL1 = Send-Chat '' $pA 96
    $rL2 = Send-Chat '' $pB 96
    $rL3 = Send-Chat '' $pC 96
    $mL = Get-MetricsMap
    $diskBytes = (Get-ChildItem -Recurse -File $lruDir | Measure-Object -Property Length -Sum).Sum
    Write-Output ("  [LRU 400 MiB Budget] ssd_used_mib={0:N1} actual_disk_mib={1:N1} budget_mib={2:N1} ssd_evictions={3}" -f ($mL['ink4060_prefix_ssd_used_bytes']/1MB), ($diskBytes/1MB), ($mL['ink4060_prefix_ssd_budget_bytes']/1MB), $mL['ink4060_prefix_ssd_evictions_total'])

    # Verify oldest (evicted) prompt still cleanly runs & recovers without crash/error!
    $rL1Again = Send-Chat '' $pA 96
    Write-Output ("  [LRU Re-Run Evicted Prompt] wall={0}ms ans=`"{1}`"" -f $rL1Again.WallMs, ($rL1Again.Text -replace '\r?\n',' '))

    if ($mL['ink4060_prefix_ssd_evictions_total'] -le 0) { throw "FAIL: Expected ssd_evictions > 0 under 400 MiB cap" }
    if ($diskBytes -gt (405 * 1024 * 1024)) { throw "FAIL: Actual disk usage ($($diskBytes/1MB) MiB) exceeded 400 MiB budget!" }
    if ($rL1Again.Text -notmatch 'LRU1-1111') { throw "FAIL: Evicted prompt re-run failed!" }

    Stop-Srv
    Remove-Item -Recurse -Force $lruDir
    Write-Output "  [PASS] SCENARIO 4 PASSED!"
}
