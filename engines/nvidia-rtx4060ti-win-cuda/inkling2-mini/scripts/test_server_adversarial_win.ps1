param(
    [string]$Model = "",
    [string]$ServerExe = "",
    [string]$Tokenizer = ""
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Model) { $Model = Join-Path $RepoRoot 'weights\ink4060-12g-tight.ik4060' }
if (-not $ServerExe) { $ServerExe = Join-Path $RepoRoot 'build\ink4060_server.exe' }

Get-Process -Name ink4060_server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 500

$srvLog = Join-Path $RepoRoot 'adv_srv.log'
$srvErr = Join-Path $RepoRoot 'adv_srv.err'
Remove-Item $srvLog, $srvErr -ErrorAction SilentlyContinue

$argStr = "--model `"$Model`" --port 18088 --max-total-ctx 4096 --no-open"
if ($Tokenizer) { $argStr += " --tokenizer `"$Tokenizer`"" }
$srv = Start-Process -FilePath $ServerExe `
  -ArgumentList $argStr `
  -RedirectStandardOutput $srvLog -RedirectStandardError $srvErr -PassThru -NoNewWindow

$failed = 0
function Assert-True([bool]$cond, [string]$msg) {
  if ($cond) { Write-Host "[PASS] $msg" }
  else { Write-Host "[FAIL] $msg"; $script:failed++ }
}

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
  Write-Host "=== STARTUP ==="
  if (Test-Path $srvLog) { Get-Content $srvLog | ForEach-Object { Write-Host $_ } }
  if (-not $ready) { throw "Server failed to start!" }

  Add-Type -AssemblyName System.Net.Http
  $http = New-Object System.Net.Http.HttpClient
  $http.Timeout = [TimeSpan]::FromSeconds(240)

  function PostJson([string]$path, [string]$json) {
    $content = New-Object System.Net.Http.StringContent($json, [System.Text.Encoding]::UTF8, "application/json")
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $http.PostAsync("http://127.0.0.1:18088$path", $content).GetAwaiter().GetResult()
    $body = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
    $sw.Stop()
    return [pscustomobject]@{ Code = [int]$resp.StatusCode; Body = $body; Ms = [math]::Round($sw.Elapsed.TotalMilliseconds, 1) }
  }

  Write-Host "`n=== TEST 1: Over-capacity HTTP 400 (stream=false & stream=true) ==="
  $huge = "hello " * 4500
  $r1a = PostJson "/v1/chat/completions" ((@{ messages=@(@{role="user";content=$huge}); max_tokens=8; stream=$false } | ConvertTo-Json -Depth 5 -Compress))
  Write-Host "stream=false -> HTTP $($r1a.Code) | $($r1a.Body)"
  Assert-True ($r1a.Code -eq 400 -and $r1a.Body -match 'context_length_exceeded') "Over-capacity stream=false returns HTTP 400 context_length_exceeded"

  $r1b = PostJson "/v1/chat/completions" ((@{ messages=@(@{role="user";content=$huge}); max_tokens=8; stream=$true } | ConvertTo-Json -Depth 5 -Compress))
  Write-Host "stream=true  -> HTTP $($r1b.Code) | $($r1b.Body)"
  Assert-True ($r1b.Code -eq 400 -and $r1b.Body -match 'context_length_exceeded') "Over-capacity stream=true returns HTTP 400 context_length_exceeded"

  Write-Host "`n=== TEST 2: temperature=0.7 DSpark ON (random default seed + top_p + unique IDs) ==="
  $pTemp = @{ messages=@(@{role="user";content="Pick a single random fruit name and explain why in one sentence."}); temperature=0.9; top_p=0.9; max_tokens=24; draft=$true; stream=$false } | ConvertTo-Json -Depth 5 -Compress
  $t2a = PostJson "/v1/chat/completions" $pTemp
  $t2b = PostJson "/v1/chat/completions" $pTemp
  $j2a = $t2a.Body | ConvertFrom-Json
  $j2b = $t2b.Body | ConvertFrom-Json
  Write-Host "Run1 ($($t2a.Ms) ms, d_tps=$([math]::Round($j2a.timings.predicted_per_second,1)), acc=$($j2a.timings.draft_accepted)/$($j2a.timings.draft_proposed), id=$($j2a.id))"
  Write-Host "Run2 ($($t2b.Ms) ms, d_tps=$([math]::Round($j2b.timings.predicted_per_second,1)), acc=$($j2b.timings.draft_accepted)/$($j2b.timings.draft_proposed), id=$($j2b.id))"
  Assert-True ($t2a.Code -eq 200 -and $t2b.Code -eq 200) "Sampled temperature=0.9 DSpark requests succeed"
  Assert-True ($j2a.id -ne $j2b.id) "Consecutive requests have unique request IDs ($($j2a.id) vs $($j2b.id))"

  Write-Host "`n=== TEST 2b: Explicit seed determinism (temperature=0.7, seed=12345) ==="
  $pSeed = @{ messages=@(@{role="user";content="Name one random animal and one random color."}); temperature=0.7; top_p=0.9; seed=12345; max_tokens=20; draft=$true; stream=$false } | ConvertTo-Json -Depth 5 -Compress
  $t2c = PostJson "/v1/chat/completions" $pSeed
  $t2d = PostJson "/v1/chat/completions" $pSeed
  $j2c = $t2c.Body | ConvertFrom-Json
  $j2d = $t2d.Body | ConvertFrom-Json
  Assert-True ($j2c.id -ne $j2d.id) "Same-second seeded requests still have unique IDs ($($j2c.id) vs $($j2d.id))"
  Assert-True ($j2c.choices[0].message.content -eq $j2d.choices[0].message.content) "Explicit seed=12345 is deterministic"

  Write-Host "`n=== TEST 3: UTF-8 Chinese/Emoji SSE streaming ==="
  $pUtf8 = @{ messages=@(@{role="user";content="Write two Chinese sentences about rockets and include rocket and fire emojis."}); temperature=0.0; max_tokens=48; draft=$false; stream=$true } | ConvertTo-Json -Depth 5 -Compress
  $cUtf8 = New-Object System.Net.Http.StringContent($pUtf8, [System.Text.Encoding]::UTF8, "application/json")
  $respUtf8 = $http.PostAsync("http://127.0.0.1:18088/v1/chat/completions", $cUtf8).GetAwaiter().GetResult()
  $rawBytes = $respUtf8.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult()
  $strictUtf8 = New-Object System.Text.UTF8Encoding($false, $true)
  $utf8Text = $strictUtf8.GetString($rawBytes)
  $lines = ($utf8Text -split "`n") | Where-Object { $_ -match '^data: \{' }
  $badChunks = 0
  foreach ($ln in $lines) {
    $obj = ($ln.Substring(6)) | ConvertFrom-Json
    if ($obj.choices[0].delta.content -and $obj.choices[0].delta.content.Contains([char]0xFFFD)) { $badChunks++ }
  }
  Assert-True ($lines.Count -gt 0 -and $badChunks -eq 0) "Strict UTF-8 SSE decode passed ($($lines.Count) chunks, bad_FFFD=$badChunks)"

  Write-Host "`n=== TEST 4: /v1/completions + stop stripping + Transfer-Encoding: chunked + Expect: 100-continue ==="
  $r4a = PostJson "/v1/completions" ((@{ prompt="1, 2, 3,"; temperature=0.0; max_tokens=24; stop=@("6"); draft=$false } | ConvertTo-Json -Depth 5 -Compress))
  Write-Host "/v1/completions stop='6' -> HTTP $($r4a.Code) | $($r4a.Body)"
  $j4a = $r4a.Body | ConvertFrom-Json
  Assert-True ($r4a.Code -eq 200 -and $j4a.choices[0].finish_reason -eq "stop" -and (-not $j4a.choices[0].text.Contains("6"))) "/v1/completions stop='6' strips stop sequence ('$($j4a.choices[0].text)')"

  # Raw Transfer-Encoding: chunked + Expect: 100-continue
  $tcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", 18088)
  $ns = $tcp.GetStream()
  $ns.ReadTimeout = 10000
  $chunkBody = '{"prompt":"1, 2, 3,","max_tokens":4,"temperature":0.0}'
  $hexLen = [Convert]::ToString($chunkBody.Length, 16)
  $rawHdr = "POST /v1/completions HTTP/1.1`r`nHost: 127.0.0.1:18088`r`nContent-Type: application/json`r`nExpect: 100-continue`r`nTransfer-Encoding: chunked`r`n`r`n"
  $hb = [System.Text.Encoding]::ASCII.GetBytes($rawHdr)
  $ns.Write($hb, 0, $hb.Length); $ns.Flush()
  $buf = New-Object byte[] 4096
  $n1 = $ns.Read($buf, 0, $buf.Length)
  $resp100 = [System.Text.Encoding]::ASCII.GetString($buf, 0, $n1)
  Assert-True ($resp100.StartsWith("HTTP/1.1 100 Continue")) "Expect: 100-continue answered immediately"
  $rawChunks = "$hexLen`r`n$chunkBody`r`n0`r`n`r`n"
  $cb = [System.Text.Encoding]::ASCII.GetBytes($rawChunks)
  $ns.Write($cb, 0, $cb.Length); $ns.Flush()
  $n2 = $ns.Read($buf, 0, $buf.Length)
  $resp200 = [System.Text.Encoding]::UTF8.GetString($buf, 0, $n2)
  $firstLine = ($resp200 -split "`r`n")[0]
  Write-Host "Transfer-Encoding: chunked -> $firstLine"
  Assert-True ($firstLine -match '200 OK') "Transfer-Encoding: chunked returns HTTP 200 OK"
  $tcp.Close()

  Write-Host "`n=== TEST 5: Simultaneous 16-client total-context-pool saturation (4096 pool, 0 OOM!) ==="
  $tasks = New-Object 'System.Collections.Generic.List[System.Threading.Tasks.Task[System.Net.Http.HttpResponseMessage]]'
  $unit = ("Explain paged KV caches and virtual slots clearly. " * 28)
  for ($i = 0; $i -lt 16; $i++) {
    $jb = @{ messages=@(@{role="user";content="Request #$i : $unit Summarize briefly."}); temperature=0.0; max_tokens=96; draft=$true; stream=$false } | ConvertTo-Json -Depth 5 -Compress
    $sc = New-Object System.Net.Http.StringContent($jb, [System.Text.Encoding]::UTF8, "application/json")
    $tasks.Add($http.PostAsync("http://127.0.0.1:18088/v1/chat/completions", $sc))
  }
  [System.Threading.Tasks.Task]::WaitAll($tasks.ToArray())
  $okCnt = 0; $errCnt = 0; $errSamples = @()
  foreach ($t in $tasks) {
    $rm = $t.Result
    $rb = $rm.Content.ReadAsStringAsync().GetAwaiter().GetResult()
    if ([int]$rm.StatusCode -eq 200) { $okCnt++ } else { $errCnt++; if ($errSamples.Count -lt 3) { $errSamples += "HTTP $([int]$rm.StatusCode): $rb" } }
  }
  Write-Host "16-way saturation (4096 pool): OK=$okCnt, FAIL=$errCnt"
  foreach ($es in $errSamples) { Write-Host "  ERR: $es" }
  Assert-True ($okCnt -eq 16 -and $errCnt -eq 0) "16-way simultaneous saturation completes 16/16 with ZERO OOM failures"

  Write-Host "`n=== TEST 6: SSE client mid-stream hard disconnect (UAF + leak test) ==="
  for ($d = 1; $d -le 5; $d++) {
    if ($srv.HasExited) { break }
    $tcp2 = New-Object System.Net.Sockets.TcpClient("127.0.0.1", 18088)
    $tcp2.LingerState = New-Object System.Net.Sockets.LingerOption($true, 0)
    $ns2 = $tcp2.GetStream()
    $ns2.ReadTimeout = 10000
    $sb2 = '{"messages":[{"role":"user","content":"Write a 200 word story about a spaceship."}],"max_tokens":128,"temperature":0.0,"stream":true,"draft":false}'
    $r2 = "POST /v1/chat/completions HTTP/1.1`r`nHost: 127.0.0.1:18088`r`nContent-Type: application/json`r`nContent-Length: $($sb2.Length)`r`n`r`n$sb2"
    $b2 = [System.Text.Encoding]::ASCII.GetBytes($r2)
    $ns2.Write($b2, 0, $b2.Length); $ns2.Flush()
    $rbuf = New-Object byte[] 512
    $rn = $ns2.Read($rbuf, 0, $rbuf.Length)
    $rn2 = $ns2.Read($rbuf, 0, $rbuf.Length)
    $tcp2.Close()
    Start-Sleep -Milliseconds 250
  }
  Start-Sleep -Milliseconds 500
  Assert-True (-not $srv.HasExited) "Server survived 5 SSE mid-stream TCP RST disconnects without crashing"
  $mText = Invoke-RestMethod -Uri "http://127.0.0.1:18088/metrics" -TimeoutSec 5
  Write-Host $mText
  Assert-True ($mText -match 'ink4060_active_requests 0' -and $mText -match 'ink4060_virtual_slots_active 0') "Zero active_requests / virtual_slots leaked after disconnects"
} finally {
  if ($srv -and -not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }
}

if ($failed -gt 0) {
  Write-Host "`nADVERSARIAL SUITE FAILED ($failed failures)"
  exit 1
}
Write-Host "`nALL ADVERSARIAL SERVER TESTS PASSED!"
exit 0
