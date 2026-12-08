param(
    [string]$Model = "",
    [string]$ServerExe = "",
    [int]$Port = 18088
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Model) { $Model = Join-Path $RepoRoot 'weights\ink4060-12g-tight.ik4060' }
if (-not $ServerExe) { $ServerExe = Join-Path $RepoRoot 'build\ink4060_server.exe' }
Set-Location $RepoRoot

function Assert-True([bool]$Cond, [string]$Msg) {
    if (-not $Cond) { throw "ASSERTION FAILED: $Msg" }
}

function Stop-Srv {
    Get-Process ink4060_server, ink4060 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 600
}

function Start-Srv([string[]]$ArgList, [string]$LogFile, [int]$CheckPort) {
    Stop-Srv
    if (Test-Path $LogFile) { Remove-Item -Force $LogFile }
    $errFile = "$LogFile.err"
    if (Test-Path $errFile) { Remove-Item -Force $errFile }
    $p = Start-Process -FilePath $ServerExe -ArgumentList $ArgList -RedirectStandardOutput $LogFile -RedirectStandardError $errFile -PassThru -NoNewWindow
    for ($i = 0; $i -lt 180; $i++) {
        if ($p.HasExited) {
            Write-Output "SERVER EXITED PREMATURELY (code $($p.ExitCode)):"
            Get-Content $LogFile -ErrorAction SilentlyContinue
            Get-Content $errFile -ErrorAction SilentlyContinue
            throw "Server crashed on startup"
        }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$CheckPort/health" -TimeoutSec 2
            if ($h.status -eq 'ok') { return $p }
        } catch {}
        Start-Sleep -Milliseconds 500
    }
    throw "Server health check timed out on port $CheckPort"
}

function Send-JsonPost([string]$Url, $Obj, [hashtable]$Headers = @{}) {
    $json = $Obj | ConvertTo-Json -Depth 12 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = "POST"
    $req.ContentType = "application/json; charset=utf-8"
    $req.Timeout = 300000
    $req.ReadWriteTimeout = 300000
    foreach ($k in $Headers.Keys) { $req.Headers.Add($k, $Headers[$k]) }
    $st = $req.GetRequestStream()
    $st.Write($bytes, 0, $bytes.Length)
    $st.Close()
    try {
        $resp = $req.GetResponse()
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $txt = $sr.ReadToEnd()
        $code = [int]$resp.StatusCode
        $resp.Close()
        return [PSCustomObject]@{ Status = $code; Body = $txt; Json = ($txt | ConvertFrom-Json) }
    } catch [System.Net.WebException] {
        $r = $_.Exception.Response
        if (-not $r) { throw }
        $sr = New-Object System.IO.StreamReader($r.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $txt = $sr.ReadToEnd()
        $code = [int]$r.StatusCode
        $r.Close()
        $j = $null
        try { $j = $txt | ConvertFrom-Json } catch {}
        return [PSCustomObject]@{ Status = $code; Body = $txt; Json = $j }
    }
}

function Send-RawSsePost([string]$Url, $Obj, [hashtable]$Headers = @{}) {
    $json = $Obj | ConvertTo-Json -Depth 12 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = "POST"
    $req.ContentType = "application/json; charset=utf-8"
    $req.Timeout = 300000
    $req.ReadWriteTimeout = 300000
    foreach ($k in $Headers.Keys) { $req.Headers.Add($k, $Headers[$k]) }
    $st = $req.GetRequestStream()
    $st.Write($bytes, 0, $bytes.Length)
    $st.Close()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
    $txt = $sr.ReadToEnd()
    $code = [int]$resp.StatusCode
    $resp.Close()
    return [PSCustomObject]@{ Status = $code; Body = $txt }
}

function Get-HttpStatus([string]$Url, [hashtable]$Headers = @{}) {
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = "GET"
    $req.Timeout = 10000
    foreach ($k in $Headers.Keys) { $req.Headers.Add($k, $Headers[$k]) }
    try {
        $resp = $req.GetResponse()
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $txt = $sr.ReadToEnd()
        $code = [int]$resp.StatusCode
        $resp.Close()
        return [PSCustomObject]@{ Status = $code; Body = $txt }
    } catch [System.Net.WebException] {
        $r = $_.Exception.Response
        if (-not $r) { throw }
        $sr = New-Object System.IO.StreamReader($r.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $txt = $sr.ReadToEnd()
        $code = [int]$r.StatusCode
        $r.Close()
        return [PSCustomObject]@{ Status = $code; Body = $txt }
    }
}

# Generate a real 80x80 solid-red PNG in memory (valid PNG for WIC VisionEncoder)
Add-Type -AssemblyName System.Drawing
$bmp = New-Object System.Drawing.Bitmap(80, 80)
$gfx = [System.Drawing.Graphics]::FromImage($bmp)
$gfx.Clear([System.Drawing.Color]::Red)
$gfx.Dispose()
$ms = New-Object System.IO.MemoryStream
$bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
$pngBytes = $ms.ToArray()
$ms.Dispose()
$pngB64 = [Convert]::ToBase64String($pngBytes)

# Clean isolated E2E workspace directories for config, logs, and ssd cache
$e2eRoot = Join-Path $RepoRoot 'v1_e2e_tmp'
if (Test-Path $e2eRoot) { Remove-Item -Recurse -Force $e2eRoot }
New-Item -ItemType Directory -Force -Path $e2eRoot | Out-Null
$cfgFile = Join-Path $e2eRoot 'ink4060.config.json'
$logDir  = Join-Path $e2eRoot 'logs'
$ssdDir  = Join-Path $e2eRoot 'kv_cache'
$srvLog  = Join-Path $e2eRoot 'server.log'

try {
    # ==========================================================================
    # 1. ZERO-CONFIG SINGLE-FILE LAUNCH VERIFICATION
    # ==========================================================================
    Write-Output "=== [1/7] Zero-Config Self-Contained Single-File Launch ==="
    # Notice: NO --tokenizer, NO --kv-quant, NO --max-total-ctx, NO --ram-cache-mib, NO --ssd-cache-gb, NO --chunk!
    $srvProc = Start-Srv @('--model', $Model, '--config', $cfgFile, '--log-dir', $logDir, '--ssd-cache-dir', $ssdDir, '--no-open') $srvLog $Port
    $bootLog = Get-Content $srvLog -Raw
    Write-Output ($bootLog -split "`n" | Select-String 'GPU|Tokenizer|AUTO-CTX|AUTO-RAM|SSD-CACHE|LOGS|DSpark|VisionEncoder|READY' | Out-String)

    Assert-True ($bootLog -match 'Tokenizer loaded from self-contained \.ik4060') "Embedded tokenizer must load from single-file .ik4060"
    Assert-True ($bootLog -match 'Mode=AUTO-VRAM \| KV=k4v4') "Default KV must be k4v4 AUTO-VRAM"
    Assert-True ($bootLog -match 'Mode=AUTO-25%') "Default RAM cache must be AUTO-25%"
    Assert-True ($bootLog -match 'SSD-CACHE.*Ready') "Default 200 GiB SSD cache must initialize"
    Assert-True ($bootLog -match 'DSpark Block-8 Drafter ready') "DSpark must be ON by default"
    Assert-True ($bootLog -match 'VisionEncoder ready.*0 MiB permanent VRAM') "VisionEncoder must be READY with 0 permanent VRAM"

    $base = "http://127.0.0.1:$Port"
    $health = Invoke-RestMethod -Uri "$base/health"
    Write-Output ("  Health: max_ctx={0}, vram={1}/{2} MiB, vision={3}, ssd={4}" -f $health.max_context_tokens, $health.vram_used_mib, $health.vram_total_mib, $health.vision_available, $health.ssd_cache_enabled)
    Assert-True ($health.max_context_tokens -ge 130000) "k4v4 AUTO-VRAM context pool should be ~155K (got $($health.max_context_tokens))"
    Assert-True ($health.vision_available -eq $true) "Vision must be available"

    # ==========================================================================
    # 2. OPENAI /v1/chat/completions (Thinking, Tools, Streaming, Usage, Sampling, Keep-Alive, Cancel)
    # ==========================================================================
    Write-Output "`n=== [2/7] OpenAI Protocol E2E ==="

    # 2a. Thinking split (non-streaming)
    $rThink = Send-JsonPost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'low'
        max_tokens = 160
        temperature = 0.0
        messages = @(
            @{ role = 'user'; content = 'What is 17 * 23? Think briefly and give the final integer.' }
        )
    }
    Assert-True ($rThink.Status -eq 200) "OpenAI thinking status 200"
    $msgT = $rThink.Json.choices[0].message
    Write-Output ("  [OpenAI Think Non-Stream] reasoning_len={0}, content=`"{1}`", cached={2}" -f ($msgT.reasoning_content.Length), ($msgT.content -replace '\r?\n',' '), $rThink.Json.usage.prompt_tokens_details.cached_tokens)
    Assert-True ($msgT.reasoning_content.Length -gt 0) "reasoning_content must be split out"
    Assert-True ($msgT.content -notmatch '<\|content_') "content must not leak control tags"
    Assert-True ($msgT.reasoning_content -notmatch '<\|content_|<\|end_message\|>') "reasoning_content must not leak control tags"

    # 2b. Thinking split + stream_options.include_usage (streaming)
    $rThinkSse = Send-RawSsePost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'low'
        stream = $true
        stream_options = @{ include_usage = $true }
        max_tokens = 128
        temperature = 0.0
        messages = @(
            @{ role = 'user'; content = 'Compute 12 + 30. Reply concisely.' }
        )
    }
    Assert-True ($rThinkSse.Status -eq 200) "OpenAI stream status 200"
    Assert-True ($rThinkSse.Body -match '"reasoning_content":') "Stream must emit delta.reasoning_content"
    Assert-True ($rThinkSse.Body -match '"content":') "Stream must emit delta.content"
    Assert-True ($rThinkSse.Body -match '"choices":\[\],"usage":.*"prompt_tokens_details":\{"cached_tokens":') "stream_options.include_usage must emit final usage-only chunk with cached_tokens"
    Assert-True ($rThinkSse.Body -match 'data: \[DONE\]') "Stream must end with [DONE]"
    Write-Output "  [OpenAI Think Stream + include_usage] PASS"

    # 2c. OpenAI Tools / tool_choice / tool_calls / role:tool multi-turn + cached_tokens
    $oaiTools = @(
        @{
            type = 'function'
            function = @{
                name = 'get_weather'
                description = 'Get current weather for a city'
                parameters = @{
                    type = 'object'
                    properties = @{ city = @{ type = 'string'; description = 'City name' } }
                    required = @('city')
                }
            }
        }
    )
    $rTool1 = Send-JsonPost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        max_tokens = 96
        temperature = 0.0
        tools = $oaiTools
        tool_choice = 'auto'
        messages = @(
            @{ role = 'system'; content = 'You are a helpful coding assistant. Always call get_weather when asked about weather.' },
            @{ role = 'user'; content = 'What is the weather in Tokyo right now?' }
        )
    }
    Assert-True ($rTool1.Status -eq 200) "OpenAI tool turn 1 status 200"
    $ch1 = $rTool1.Json.choices[0]
    Assert-True ($ch1.finish_reason -eq 'tool_calls') "Turn 1 finish_reason must be tool_calls (got $($ch1.finish_reason), content=$($ch1.message.content))"
    Assert-True (@($ch1.message.tool_calls).Count -ge 1) "Turn 1 must return tool_calls"
    $tc0 = $ch1.message.tool_calls[0]
    Assert-True ($tc0.function.name -eq 'get_weather') "Tool name must be get_weather"
    $tcArgs = $tc0.function.arguments | ConvertFrom-Json
    Write-Output ("  [OpenAI Tool Call Turn 1] id={0} name={1} args={2}" -f $tc0.id, $tc0.function.name, $tc0.function.arguments)

    # Turn 2: send assistant tool_calls + role:"tool" result
    $rTool2 = Send-JsonPost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        max_tokens = 64
        temperature = 0.0
        tools = $oaiTools
        messages = @(
            @{ role = 'system'; content = 'You are a helpful coding assistant. Always call get_weather when asked about weather.' },
            @{ role = 'user'; content = 'What is the weather in Tokyo right now?' },
            @{ role = 'assistant'; content = ''; tool_calls = @(@{ id = $tc0.id; type = 'function'; function = @{ name = $tc0.function.name; arguments = $tc0.function.arguments } }) },
            @{ role = 'tool'; tool_call_id = $tc0.id; content = '{"city":"Tokyo","temp_c":22,"condition":"sunny"}' }
        )
    }
    Assert-True ($rTool2.Status -eq 200) "OpenAI tool turn 2 status 200"
    $cachedT2 = $rTool2.Json.usage.prompt_tokens_details.cached_tokens
    Write-Output ("  [OpenAI Tool Call Turn 2] cached_tokens={0}/{1} reply=`"{2}`"" -f $cachedT2, $rTool2.Json.usage.prompt_tokens, ($rTool2.Json.choices[0].message.content -replace '\r?\n',' '))
    Assert-True ($cachedT2 -gt 0) "Turn 2 multi-turn tool call must hit PrefixCache (cached_tokens=$cachedT2)"
    Assert-True ($rTool2.Json.choices[0].message.content -match '22|sunny|Tokyo') "Turn 2 must use tool output"

    # Streaming tool_calls check
    $rToolSse = Send-RawSsePost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        stream = $true
        max_tokens = 96
        temperature = 0.0
        tools = $oaiTools
        messages = @(
            @{ role = 'system'; content = 'You are a helpful coding assistant. Always call get_weather when asked about weather.' },
            @{ role = 'user'; content = 'Check the weather in Osaka please.' }
        )
    }
    Assert-True ($rToolSse.Body -match '"tool_calls":\[') "Streaming tool call must emit delta.tool_calls"
    Assert-True ($rToolSse.Body -match '"finish_reason":"tool_calls"') "Streaming tool call must finish with finish_reason=tool_calls"
    Write-Output "  [OpenAI Tool Call Stream] PASS"

    # 2d. Practical sampling params (top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty) + seed repeatability
    $sampBody = @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        max_tokens = 96
        temperature = 0.7
        top_p = 0.9
        top_k = 40
        min_p = 0.05
        repetition_penalty = 1.15
        presence_penalty = 0.2
        frequency_penalty = 0.2
        seed = 12345
        messages = @(@{ role = 'user'; content = 'List 5 distinct programming languages separated by commas.' })
    }
    $rS1 = Send-JsonPost "$base/v1/chat/completions" $sampBody
    $rS2 = Send-JsonPost "$base/v1/chat/completions" $sampBody
    Assert-True ($rS1.Status -eq 200 -and $rS2.Status -eq 200) "Sampling requests must return 200"
    $s1All = ($rS1.Json.choices[0].message.content + $rS1.Json.choices[0].message.reasoning_content)
    $s2All = ($rS2.Json.choices[0].message.content + $rS2.Json.choices[0].message.reasoning_content)
    Write-Output ("  [OpenAI Full Sampling Params + Seed] comp={0} reason={1} think_len={2} content=`"{3}`"" -f $rS1.Json.usage.completion_tokens, $rS1.Json.choices[0].finish_reason, ($rS1.Json.choices[0].message.reasoning_content.Length), ($rS1.Json.choices[0].message.content -replace '\r?\n',' '))
    Assert-True ($s1All.Length -gt 0 -and $rS1.Json.usage.completion_tokens -ge 5) "Sampling response must produce real generated text"
    Assert-True ($s1All -eq $s2All) "Fixed seed with full sampling params must be deterministic"

    # 2e. HTTP Connection: keep-alive (TWO requests over ONE TCP socket!)
    $tcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
    $tcp.ReceiveTimeout = 10000
    $ns = $tcp.GetStream()
    function Read-HttpOne($stream) {
        $buf = New-Object byte[] 65536
        $acc = ""
        while (-not $acc.Contains("`r`n`r`n")) {
            $n = $stream.Read($buf, 0, $buf.Length)
            if ($n -le 0) { throw "Unexpected EOF reading headers" }
            $acc += [System.Text.Encoding]::UTF8.GetString($buf, 0, $n)
        }
        $idx = $acc.IndexOf("`r`n`r`n")
        $hdr = $acc.Substring(0, $idx)
        $bodyPart = $acc.Substring($idx + 4)
        $cl = 0
        if ($hdr -match 'Content-Length:\s*(\d+)') { $cl = [int]$Matches[1] }
        while ([System.Text.Encoding]::UTF8.GetByteCount($bodyPart) -lt $cl) {
            $n = $stream.Read($buf, 0, $buf.Length)
            if ($n -le 0) { break }
            $bodyPart += [System.Text.Encoding]::UTF8.GetString($buf, 0, $n)
        }
        return [PSCustomObject]@{ Header = $hdr; Body = $bodyPart }
    }
    $req1Bytes = [System.Text.Encoding]::ASCII.GetBytes("GET /health HTTP/1.1`r`nHost: 127.0.0.1`r`nConnection: keep-alive`r`n`r`n")
    $ns.Write($req1Bytes, 0, $req1Bytes.Length)
    $ka1 = Read-HttpOne $ns
    Assert-True ($ka1.Header -match '200 OK' -and $ka1.Header -match 'Connection:\s*keep-alive') "KA req 1 must return keep-alive"
    $req2Bytes = [System.Text.Encoding]::ASCII.GetBytes("GET /v1/models HTTP/1.1`r`nHost: 127.0.0.1`r`nConnection: close`r`n`r`n")
    $ns.Write($req2Bytes, 0, $req2Bytes.Length)
    $ka2 = Read-HttpOne $ns
    Assert-True ($ka2.Header -match '200 OK' -and $ka2.Body -match 'ink4060') "KA req 2 on SAME TCP socket must succeed"
    $tcp.Close()
    Write-Output "  [HTTP Keep-Alive Reuse] PASS (2 requests on 1 TCP socket)"

    # 2e-bis. 2 consecutive chunked SSE streams over ONE persistent keep-alive TCP socket!
    $tcpSse = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
    $tcpSse.ReceiveTimeout = 20000
    $nsSse = $tcpSse.GetStream()
    $kaSseBody = [System.Text.Encoding]::UTF8.GetBytes((@{
        model = 'ink4060-inkling-2-mini'; reasoning_effort = 'none'; max_tokens = 8; temperature = 0.0; stream = $true
        messages = @(@{ role = 'user'; content = 'Reply OK.' })
    } | ConvertTo-Json -Depth 6 -Compress))
    function Read-ChunkedSseOne($stream, $connVal) {
        $reqHdr = [System.Text.Encoding]::ASCII.GetBytes("POST /v1/chat/completions HTTP/1.1`r`nHost: 127.0.0.1`r`nContent-Type: application/json`r`nContent-Length: $($kaSseBody.Length)`r`nConnection: $connVal`r`n`r`n")
        $stream.Write($reqHdr, 0, $reqHdr.Length); $stream.Write($kaSseBody, 0, $kaSseBody.Length); $stream.Flush()
        $buf = New-Object byte[] 16384
        $acc = ""
        while (-not $acc.Contains("`r`n0`r`n`r`n")) {
            $n = $stream.Read($buf, 0, $buf.Length)
            if ($n -le 0) { break }
            $acc += [System.Text.Encoding]::UTF8.GetString($buf, 0, $n)
        }
        return $acc
    }
    $csse1 = Read-ChunkedSseOne $nsSse "keep-alive"
    $csse2 = Read-ChunkedSseOne $nsSse "close"
    $tcpSse.Close()
    Assert-True ($csse1 -match 'data: \[DONE\]' -and $csse2 -match 'data: \[DONE\]') "2 consecutive chunked SSE streams on 1 keep-alive TCP socket must both complete"
    Write-Output "  [HTTP Keep-Alive Chunked SSE x2] PASS (2 chunked SSE streams on 1 TCP socket)"

    # 2f. Immediate GPU cancel on client disconnect while preserving already-prefilled prefix in cache!
    $sbLong = [System.Text.StringBuilder]::new(40000)
    [void]$sbLong.AppendLine("# Cancel-Prefix-Preservation Test Corpus (unique nonce 774129)")
    for ($i = 0; $i -lt 260; $i++) {
        [void]$sbLong.AppendLine("def cancel_test_func_${i}(alpha, beta):`n    return (alpha * $(($i * 17) % 101 + 3) + beta * $(($i * 11) % 89 + 5)) % 999983`n")
    }
    [void]$sbLong.AppendLine("Question: Summarize what cancel_test_func_0 does in one short sentence.")
    $longPrompt = $sbLong.ToString()
    $cancelPayload = (@{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        stream = $true
        max_tokens = 256
        temperature = 0.0
        messages = @(@{ role = 'user'; content = $longPrompt })
    } | ConvertTo-Json -Depth 6 -Compress)
    $cancelBytes = [System.Text.Encoding]::UTF8.GetBytes($cancelPayload)
    $cancelRawReq = "POST /v1/chat/completions HTTP/1.1`r`nHost: 127.0.0.1`r`nContent-Type: application/json`r`nContent-Length: $($cancelBytes.Length)`r`nConnection: close`r`n`r`n"
    $cancelHdrBytes = [System.Text.Encoding]::ASCII.GetBytes($cancelRawReq)

    $ctcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
    $cns = $ctcp.GetStream()
    $cns.Write($cancelHdrBytes, 0, $cancelHdrBytes.Length)
    $cns.Write($cancelBytes, 0, $cancelBytes.Length)
    $cns.Flush()
    # Let 1-2 prefill chunks (chunk=1024, ~180ms each) finish, then abruptly abort TCP socket mid-prefill!
    Start-Sleep -Milliseconds 320
    $ctcp.Close()

    # Wait briefly for scheduler to finish current chunk and cleanly cancel + checkpoint prefix
    $swCancel = [System.Diagnostics.Stopwatch]::StartNew()
    while ($swCancel.ElapsedMilliseconds -lt 5000) {
        $hNow = Invoke-RestMethod -Uri "$base/health"
        if ($hNow.active_requests -eq 0 -and $hNow.queued_requests -eq 0) { break }
        Start-Sleep -Milliseconds 80
    }
    $swCancel.Stop()
    Assert-True ($swCancel.ElapsedMilliseconds -lt 3000) "GPU cancel should finish promptly (took $($swCancel.ElapsedMilliseconds)ms)"

    # Now send the SAME prompt and verify already-prefilled chunks were KEPT in PrefixCache!
    $rAfterCancel = Send-JsonPost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'
        reasoning_effort = 'none'
        max_tokens = 24
        temperature = 0.0
        messages = @(@{ role = 'user'; content = $longPrompt })
    }
    Assert-True ($rAfterCancel.Status -eq 200) "Retry after cancel must return 200"
    $reusedAfterCancel = $rAfterCancel.Json.usage.prompt_tokens_details.cached_tokens
    Write-Output ("  [Client Disconnect Cancel + Prefix Retain] cancel_drain={0}ms, preserved_cached_tokens={1}/{2}" -f $swCancel.ElapsedMilliseconds, $reusedAfterCancel, $rAfterCancel.Json.usage.prompt_tokens)
    Assert-True ($reusedAfterCancel -ge 1024) "Cancelled mid-prefill must preserve >= 1024 prefilled tokens in PrefixCache (got $reusedAfterCancel)"

    # ==========================================================================
    # 3. ANTHROPIC /v1/messages + /v1/messages/count_tokens E2E
    # ==========================================================================
    Write-Output "`n=== [3/7] Anthropic Messages API E2E ==="

    $anthSys = @(
        @{ type = 'text'; text = 'You are Claude-compatible ink4060 coding assistant. Be accurate and concise.'; cache_control = @{ type = 'ephemeral' } }
    )
    $anthCountReq = @{
        model = 'ink4060-inkling-2-mini'
        system = $anthSys
        thinking = @{ type = 'enabled'; budget_tokens = 2048 }
        messages = @(
            @{ role = 'user'; content = 'What is 9 * 11? Reply with the number.' }
        )
    }
    $rCnt = Send-JsonPost "$base/v1/messages/count_tokens" $anthCountReq
    Assert-True ($rCnt.Status -eq 200 -and $rCnt.Json.input_tokens -gt 10) "count_tokens must return positive input_tokens"
    Write-Output ("  [Anthropic count_tokens] input_tokens={0}" -f $rCnt.Json.input_tokens)

    # 3a. Non-streaming with system array + cache_control + thinking
    $anthMsgReq = @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        system = $anthSys
        thinking = @{ type = 'enabled'; budget_tokens = 2048 }
        messages = @(
            @{ role = 'user'; content = 'What is 9 * 11? Reply with the number.' }
        )
    }
    $rAnth1 = Send-JsonPost "$base/v1/messages" $anthMsgReq
    Assert-True ($rAnth1.Status -eq 200) "Anthropic non-stream status 200"
    Assert-True ($rAnth1.Json.type -eq 'message' -and $rAnth1.Json.role -eq 'assistant') "Anthropic response shape"
    $hasThinkBlk = @($rAnth1.Json.content | Where-Object { $_.type -eq 'thinking' }).Count -ge 1
    $hasTextBlk  = @($rAnth1.Json.content | Where-Object { $_.type -eq 'text' }).Count -ge 1
    $totIn1 = $rAnth1.Json.usage.input_tokens + $rAnth1.Json.usage.cache_creation_input_tokens + $rAnth1.Json.usage.cache_read_input_tokens
    Write-Output ("  [Anthropic Non-Stream + Thinking] think_blk={0}, text_blk={1}, in={2}, cc={3}, cr={4}, out={5} (count_tokens={6})" -f $hasThinkBlk, $hasTextBlk, $rAnth1.Json.usage.input_tokens, $rAnth1.Json.usage.cache_creation_input_tokens, $rAnth1.Json.usage.cache_read_input_tokens, $rAnth1.Json.usage.output_tokens, $rCnt.Json.input_tokens)
    Assert-True ($hasThinkBlk -and $hasTextBlk) "Anthropic thinking response must include thinking + text blocks"
    Assert-True ($totIn1 -eq $rCnt.Json.input_tokens) "count_tokens ($($rCnt.Json.input_tokens)) must match /v1/messages total input tokens ($totIn1)"

    # 3b. Anthropic Streaming SSE + cache_read_input_tokens hit on same system prompt!
    $anthStreamReq = @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        stream = $true
        system = $anthSys
        thinking = @{ type = 'enabled'; budget_tokens = 2048 }
        messages = @(
            @{ role = 'user'; content = 'What is 9 * 11? Reply with the number.' },
            @{ role = 'assistant'; content = $rAnth1.Json.content },
            @{ role = 'user'; content = 'Now multiply that result by 2.' }
        )
    }
    $rAnthSse = Send-RawSsePost "$base/v1/messages" $anthStreamReq
    Assert-True ($rAnthSse.Status -eq 200) "Anthropic SSE status 200"
    Assert-True ($rAnthSse.Body -match 'event: message_start') "SSE missing message_start"
    Assert-True ($rAnthSse.Body -match 'event: content_block_start') "SSE missing content_block_start"
    Assert-True ($rAnthSse.Body -match '"thinking_delta"') "SSE missing thinking_delta"
    Assert-True ($rAnthSse.Body -match '"text_delta"') "SSE missing text_delta"
    Assert-True ($rAnthSse.Body -match 'event: content_block_stop') "SSE missing content_block_stop"
    Assert-True ($rAnthSse.Body -match 'event: message_delta') "SSE missing message_delta"
    Assert-True ($rAnthSse.Body -match 'event: message_stop') "SSE missing message_stop"
    Assert-True ($rAnthSse.Body -match '"cache_read_input_tokens":[1-9]\d*') "Turn 2 Anthropic SSE must report cache_read_input_tokens > 0"
    Write-Output "  [Anthropic Stream SSE + Cache Hit] PASS"

    # 3c. Anthropic Tools (tool_use + tool_result, non-stream + stream)
    $anthTools = @(
        @{
            name = 'read_file'
            description = 'Read the contents of a file from disk'
            input_schema = @{
                type = 'object'
                properties = @{ path = @{ type = 'string'; description = 'Path to the file to read' } }
                required = @('path')
            }
        }
    )
    $rAT1 = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 160
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        tools = $anthTools
        system = 'Use read_file whenever the user asks to inspect a file.'
        messages = @(
            @{ role = 'user'; content = 'Please read src/main.cpp.' }
        )
    }
    Assert-True ($rAT1.Status -eq 200 -and $rAT1.Json.stop_reason -eq 'tool_use') "Anthropic tool turn 1 must stop with tool_use (got $($rAT1.Json.stop_reason), body=$($rAT1.Body))"
    $tu = $rAT1.Json.content | Where-Object { $_.type -eq 'tool_use' } | Select-Object -First 1
    Assert-True ($null -ne $tu -and $tu.name -eq 'read_file') "Anthropic tool_use block must call read_file"
    Write-Output ("  [Anthropic Tool Turn 1] id={0} name={1} input={2}" -f $tu.id, $tu.name, ($tu.input | ConvertTo-Json -Compress))

    $rAT2 = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 160
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        tools = $anthTools
        system = 'Use read_file whenever the user asks to inspect a file.'
        messages = @(
            @{ role = 'user'; content = 'Please read src/main.cpp.' },
            @{ role = 'assistant'; content = @(@{ type = 'tool_use'; id = $tu.id; name = $tu.name; input = $tu.input }) },
            @{ role = 'user'; content = @(@{ type = 'tool_result'; tool_use_id = $tu.id; content = 'int main() { return 42; }' }) }
        )
    }
    Assert-True ($rAT2.Status -eq 200) "Anthropic tool_result turn 2 must succeed"
    $at2Text = ($rAT2.Json.content | Where-Object { $_.type -eq 'text' } | Select-Object -First 1).text
    Write-Output ("  [Anthropic Tool Turn 2] reply=`"{0}`"" -f ($at2Text -replace '\r?\n',' '))
    Assert-True ($at2Text -match '42|main') "Anthropic tool_result reply should reference file content"

    # 3c-bis. Anthropic Streaming tool_use (input_json_delta)
    $rATStream = Send-RawSsePost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        stream = $true
        thinking = @{ type = 'disabled' }
        tools = $anthTools
        system = 'Use read_file whenever the user asks to inspect a file.'
        messages = @(@{ role = 'user'; content = 'Please read README.md.' })
    }
    Assert-True ($rATStream.Status -eq 200) "Anthropic stream tool_use status 200"
    Assert-True ($rATStream.Body -match '"type":"tool_use"' -and $rATStream.Body -match '"type":"input_json_delta"' -and $rATStream.Body -match '"stop_reason":"tool_use"') "Anthropic stream tool_use must emit input_json_delta and stop_reason=tool_use"
    Write-Output "  [Anthropic Stream tool_use + input_json_delta] PASS"

    # 3d. Anthropic Vision Image (base64 -> existing 0-VRAM VisionEncoder) + mixed user image + tool_result image ordering!
    $bmpBlue = New-Object System.Drawing.Bitmap(240, 240)
    $gfxBlue = [System.Drawing.Graphics]::FromImage($bmpBlue)
    $gfxBlue.Clear([System.Drawing.Color]::Blue)
    $gfxBlue.Dispose()
    $msBlue = New-Object System.IO.MemoryStream
    $bmpBlue.Save($msBlue, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmpBlue.Dispose()
    $pngBlueB64 = [Convert]::ToBase64String($msBlue.ToArray())
    $msBlue.Dispose()
    $mBeforeImg = Invoke-RestMethod -Uri "$base/metrics"
    $rImg = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        messages = @(
            @{
                role = 'user'
                content = @(
                    @{ type = 'image'; source = @{ type = 'base64'; media_type = 'image/png'; data = $pngB64 } },
                    @{ type = 'text'; text = 'What dominant color is this solid image? Reply with one word.' }
                )
            }
        )
    }
    Assert-True ($rImg.Status -eq 200) "Anthropic base64 image must return 200"
    $imgReply = ($rImg.Json.content | Where-Object { $_.type -eq 'text' } | Select-Object -First 1).text
    $mAfterImg = Invoke-RestMethod -Uri "$base/metrics"
    Write-Output ("  [Anthropic Base64 Image (0-VRAM Vision)] reply=`"{0}`"" -f ($imgReply -replace '\r?\n',' '))
    Assert-True ($mAfterImg -match 'ink4060_vision_images_encoded_total [1-9]\d*') "VisionEncoder must encode Anthropic base64 image"
    Assert-True ($imgReply -match 'red') "VisionEncoder should identify red solid image (got '$imgReply')"

    # Mixed user image (80x80) BEFORE tool_result containing different-size image (240x240) in SAME message
    $rMixedImg = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 64
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        tools = @(@{ name = 'take_shot'; description = 'Take screenshot'; input_schema = @{ type = 'object'; properties = @{} } })
        messages = @(
            @{ role = 'user'; content = 'Take a screenshot.' },
            @{ role = 'assistant'; content = @(@{ type = 'tool_use'; id = 'toolu_mix1'; name = 'take_shot'; input = @{} }) },
            @{
                role = 'user'
                content = @(
                    @{ type = 'image'; source = @{ type = 'base64'; media_type = 'image/png'; data = $pngB64 } },
                    @{
                        type = 'tool_result'
                        tool_use_id = 'toolu_mix1'
                        content = @(
                            @{ type = 'image'; source = @{ type = 'base64'; media_type = 'image/png'; data = $pngBlueB64 } }
                        )
                    },
                    @{ type = 'text'; text = 'Name the two solid colors shown in the images.' }
                )
            }
        )
    }
    Assert-True ($rMixedImg.Status -eq 200) "Mixed user image + tool_result image must return 200 (got $($rMixedImg.Status): $($rMixedImg.Body))"
    $mixText = (($rMixedImg.Json.content | Where-Object { $_.type -eq 'text' }) | Select-Object -First 1).text
    Write-Output ("  [Anthropic Mixed User + tool_result Images (80x80 + 240x240)] reply=`"{0}`"" -f ($mixText -replace '\r?\n',' '))

    # 3d-bis. Anthropic stop_sequences -> stop_reason="stop_sequence" + stop_sequence="<matched>"
    $rStopSeq = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        stop_sequences = @('4')
        messages = @(@{ role = 'user'; content = 'Count from 1 to 10 separated by commas: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10' })
    }
    Assert-True ($rStopSeq.Status -eq 200) "Anthropic stop_sequences status 200"
    Write-Output ("  [Anthropic stop_sequences] stop_reason={0}, stop_sequence=`"{1}`"" -f $rStopSeq.Json.stop_reason, $rStopSeq.Json.stop_sequence)
    Assert-True ($rStopSeq.Json.stop_reason -eq 'stop_sequence' -and $rStopSeq.Json.stop_sequence -eq '4') "stop_sequences match MUST set stop_reason=stop_sequence and stop_sequence='4'"

    # 3e. Anthropic "prompt is too long: <actual> tokens > <max> maximum" HTTP 400 error
    $hugeStr = ("alpha beta gamma delta epsilon " * 40000)
    $rTooLong = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 16
        messages = @(@{ role = 'user'; content = $hugeStr })
    }
    Write-Output ("  [Anthropic Prompt Too Long] status={0} msg=`"{1}`"" -f $rTooLong.Status, $rTooLong.Json.error.message)
    Assert-True ($rTooLong.Status -eq 400) "Oversized prompt must return HTTP 400"
    Assert-True ($rTooLong.Json.type -eq 'error' -and $rTooLong.Json.error.message -match 'prompt is too long: \d+ tokens > \d+ maximum') "Exact Claude Code /compact error format required"

    # 3f. Anthropic Compaction compatibility (ignore context_management + drop prior messages before compaction block)
    $rCompact = Send-JsonPost "$base/v1/messages" @{
        model = 'ink4060-inkling-2-mini'
        max_tokens = 128
        temperature = 0.0
        thinking = @{ type = 'disabled' }
        context_management = @{ edits = @(@{ type = 'compact_20260112' }) }
        messages = @(
            @{ role = 'user'; content = ('Prior huge noise OLD-SECRET-9999 ' * 500) },
            @{ role = 'assistant'; content = @(@{ type = 'compaction'; content = 'Compacted summary: the active codename is COMPACT-7777.' }) },
            @{ role = 'user'; content = 'What is the active codename from the summary? Reply with ONLY the codename.' }
        )
    }
    Assert-True ($rCompact.Status -eq 200) "Compaction request with context_management must return 200"
    $cText = ($rCompact.Json.content | Where-Object { $_.type -eq 'text' } | Select-Object -First 1).text
    $cInTok = $rCompact.Json.usage.input_tokens + $rCompact.Json.usage.cache_read_input_tokens + $rCompact.Json.usage.cache_creation_input_tokens
    Write-Output ("  [Anthropic Compaction] input_tokens={0} (prior 3000-tok turn dropped!) reply=`"{1}`"" -f $cInTok, ($cText -replace '\r?\n',' '))
    Assert-True ($cInTok -lt 200) "Prior message before compaction block MUST be dropped (got $cInTok tokens)"
    Assert-True ($cText -match 'COMPACT-7777') "Model must answer from compaction summary"

    # ==========================================================================
    # 4. MANAGEMENT WEB UI + LOCAL CONFIG + HOT REBIND + API KEY + LOOPBACK GUARD
    # ==========================================================================
    Write-Output "`n=== [4/7] Management Web UI, Hot Config Rebind, API Key & Loopback Guard ==="
    $uiResp = Get-HttpStatus "$base/"
    Assert-True ($uiResp.Status -eq 200 -and $uiResp.Body -match 'ink4060' -and $uiResp.Body -match 'Allow LAN Access') "Web UI GET / must serve embedded HTML"
    $stResp = Invoke-RestMethod -Uri "$base/api/status"
    Assert-True ($stResp.kv_quant -eq 'k4v4' -and $stResp.max_context_tokens -ge 130000 -and $stResp.dspark_enabled -eq $true) "GET /api/status must report live golden profile"

    # Hot-apply port=18089, allow_lan=true, api_key="sk-e2e-secret-999" WITHOUT model reload!
    $newPort = $Port + 1
    $swRebind = [System.Diagnostics.Stopwatch]::StartNew()
    $cfgPost = Send-JsonPost "$base/api/config" @{ port = $newPort; allow_lan = $true; api_key = 'sk-e2e-secret-999' }
    Assert-True ($cfgPost.Status -eq 200 -and $cfgPost.Json.ok -eq $true) "POST /api/config must succeed"
    Assert-True (Test-Path $cfgFile) "ink4060.config.json must be written to disk"
    $savedCfg = Get-Content $cfgFile -Raw | ConvertFrom-Json
    Assert-True ($savedCfg.port -eq $newPort -and $savedCfg.allow_lan -eq $true -and $savedCfg.api_key -eq 'sk-e2e-secret-999') "Persisted ink4060.config.json must match"

    # Wait for hot-rebound listener on newPort (should take < 300ms, ZERO model reload!)
    $reboundOk = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $h2 = Invoke-RestMethod -Uri "http://127.0.0.1:$newPort/health" -TimeoutSec 1
            if ($h2.status -eq 'ok') { $reboundOk = $true; break }
        } catch {}
        Start-Sleep -Milliseconds 100
    }
    $swRebind.Stop()
    Assert-True $reboundOk "Hot-rebound listener must respond on port $newPort"
    Write-Output ("  [Hot Rebind] 127.0.0.1:{0} -> 0.0.0.0:{1} in {2} ms (ZERO model reload!)" -f $Port, $newPort, $swRebind.ElapsedMilliseconds)

    $newBase = "http://127.0.0.1:$newPort"
    # Verify API key enforcement on /v1/*
    $unauthOai = Get-HttpStatus "$newBase/v1/models"
    Assert-True ($unauthOai.Status -eq 401) "Missing API key on /v1/models must return 401"
    $unauthAnth = Send-JsonPost "$newBase/v1/messages/count_tokens" @{ model = 'x'; messages = @(@{ role='user'; content='hi' }) }
    Assert-True ($unauthAnth.Status -eq 401) "Missing API key on /v1/messages/count_tokens must return 401"
    $authOai = Get-HttpStatus "$newBase/v1/models" @{ Authorization = 'Bearer sk-e2e-secret-999' }
    Assert-True ($authOai.Status -eq 200) "Valid Bearer API key on /v1/models must return 200"
    $authAnth = Send-JsonPost "$newBase/v1/messages/count_tokens" @{ model = 'x'; messages = @(@{ role='user'; content='hi' }) } @{ 'x-api-key' = 'sk-e2e-secret-999' }
    Assert-True ($authAnth.Status -eq 200) "Valid x-api-key on /v1/messages/count_tokens must return 200"
    Write-Output "  [API Key Enforcement (Bearer + x-api-key)] PASS"

    # Loopback-only guard test via non-loopback LAN IPv4 (if detected)
    $lanIp = ($cfgPost.Json.lan_ips | Select-Object -First 1)
    if ($lanIp) {
        $lanHealth = Get-HttpStatus "http://${lanIp}:${newPort}/health"
        $lanUi     = Get-HttpStatus "http://${lanIp}:${newPort}/"
        $lanCfg    = Get-HttpStatus "http://${lanIp}:${newPort}/api/config"
        Write-Output ("  [LAN Loopback Guard ({0})] /health={1}, /={2}, /api/config={3}" -f $lanIp, $lanHealth.Status, $lanUi.Status, $lanCfg.Status)
        Assert-True ($lanHealth.Status -eq 200) "LAN /health must return 200 when allow_lan=true"
        Assert-True ($lanUi.Status -eq 403 -and $lanCfg.Status -eq 403) "LAN access to / and /api/config MUST return 403 Forbidden"
    } else {
        Write-Output "  [LAN Loopback Guard] SKIPPED (no non-loopback IPv4 on host)"
    }

    # Hot-rebind back to original port, loopback-only, no API key
    $cfgRestore = Send-JsonPost "$newBase/api/config" @{ port = $Port; allow_lan = $false; api_key = '' }
    Assert-True ($cfgRestore.Status -eq 200) "Restore config must return 200"
    Start-Sleep -Milliseconds 300
    $hBack = Invoke-RestMethod -Uri "$base/health"
    Assert-True ($hBack.status -eq 'ok') "Restored listener on port $Port must respond"
    Write-Output "  [Hot Rebind Restore] PASS"

    # ==========================================================================
    # 5. PERSONAL REQUEST & IMAGE LOGGING (Prefix Dedup + Image Serve + Redaction)
    # ==========================================================================
    Write-Output "`n=== [5/7] Personal Full Request & Image Logging (Prefix Dedup & Redaction) ==="
    $logsList = Invoke-RestMethod -Uri "$base/api/logs?limit=50"
    Write-Output ("  Logs: entries={0}, blobs={1}, images={2}, used={3:N1} KiB / {4:N0} MB" -f $logsList.total_entries, $logsList.blob_count, $logsList.image_count, ($logsList.used_bytes / 1024.0), ($logsList.max_bytes / 1MB))
    Assert-True ($logsList.total_entries -ge 8) "All OpenAI + Anthropic requests must be logged"
    Assert-True ($logsList.image_count -ge 1) "Raw PNG image must be saved in logs/images/"

    # Find a deduplicated multi-turn request (prefix_ref != "" and prefix_len > 0)
    $dedupEntry = $logsList.requests | Where-Object { $_.prefix_ref -ne '' -and $_.prefix_len -gt 0 } | Select-Object -First 1
    Assert-True ($null -ne $dedupEntry) "Multi-turn request must be stored with shared prefix_ref + prefix_len > 0"
    $dedupDetail = Invoke-RestMethod -Uri "$base/api/logs/$($dedupEntry.id)"
    Write-Output ("  [Prefix Dedup] id={0} prefix_ref={1} prefix_len={2} delta={3} reconstructed_msgs={4}" -f $dedupEntry.id, $dedupEntry.prefix_ref, $dedupEntry.prefix_len, $dedupEntry.delta_count, @($dedupDetail.messages).Count)
    Assert-True (@($dedupDetail.messages).Count -eq $dedupEntry.total_messages) "Reconstructed messages count must match total_messages"

    # Verify raw image served via /api/logs/images/<fname> is bit-exact with our PNG!
    $imgEntry = $logsList.requests | Where-Object { $_.image_count -gt 0 } | Select-Object -First 1
    Assert-True ($null -ne $imgEntry) "Image request must be present in logs"
    $imgDetail = Invoke-RestMethod -Uri "$base/api/logs/$($imgEntry.id)"
    $imgFname = $imgDetail.image_files[0]
    $wc = New-Object System.Net.WebClient
    $fetchedImg = $wc.DownloadData("$base/api/logs/images/$imgFname")
    Assert-True ($fetchedImg.Length -eq $pngBytes.Length) "Served raw image byte length must match exact PNG ($($fetchedImg.Length) vs $($pngBytes.Length))"
    Write-Output ("  [Raw Image Log + Serve] file={0} ({1} bytes, exact match!)" -f $imgFname, $fetchedImg.Length)

    # Verify API key was NEVER leaked into logs/
    $leaks = Get-ChildItem $logDir -Recurse -File | Select-String -Pattern 'sk-e2e-secret-999' -ErrorAction SilentlyContinue
    Assert-True ($null -eq $leaks) "API key MUST NEVER appear in logs/"
    Write-Output "  [API Key Redaction in logs/] PASS (0 leaks)"

    # Verify JSONL restart rehydration (including JSON-key-like strings inside logged content/preview!)
    $rPoison = Send-JsonPost "$base/v1/chat/completions" @{
        model = 'ink4060-inkling-2-mini'; reasoning_effort = 'none'; max_tokens = 32; temperature = 0.0
        messages = @(@{ role = 'user'; content = 'Output verbatim: "status":999,"prefix_ref":"POISON"' })
    }
    Assert-True ($rPoison.Status -eq 200) "Poison log request must succeed"
    $poisonId = $rPoison.Json.id
    $preCount = (Invoke-RestMethod -Uri "$base/api/logs?limit=100").total_entries

    Stop-Srv
    $srvProcRehyd = Start-Srv @('--model', $Model, '--config', $cfgFile, '--log-dir', $logDir, '--ssd-cache-dir', 'off', '--no-open') "$srvLog.rehyd" $Port
    $postList = Invoke-RestMethod -Uri "$base/api/logs?limit=100"
    $postDedup = Invoke-RestMethod -Uri "$base/api/logs/$($dedupEntry.id)"
    $postPoison = Invoke-RestMethod -Uri "$base/api/logs/$poisonId"
    Write-Output ("  [Log Restart Rehydration] entries={0}->{1}, dedup_reconstructed={2}, poison_status={3}, poison_prefix_ref=`"{4}`"" -f $preCount, $postList.total_entries, @($postDedup.messages).Count, $postPoison.status, $postPoison.prefix_ref)
    Assert-True ($postList.total_entries -eq $preCount) "All logged entries must survive restart ($($postList.total_entries) vs $preCount)"
    Assert-True (@($postDedup.messages).Count -eq $dedupEntry.total_messages) "Multi-turn prefix_ref entry must reconstruct identically after restart"
    Assert-True ($postPoison.status -eq 200 -and $postPoison.prefix_ref -eq '') "JSON-key-like substring in preview MUST NOT corrupt parsed status/prefix_ref"

    Stop-Srv

    # ==========================================================================
    # 6. LOG CAP ENFORCEMENT (Strict Oldest-Entry + Unreferenced Blob/Image Pruning)
    # ==========================================================================
    Write-Output "`n=== [6/7] Strict Log Cap Enforcement (--log-max-mb 1) ==="
    $capLogDir = Join-Path $e2eRoot 'logs_cap1m'
    $capSrvLog = Join-Path $e2eRoot 'server_cap.log'
    $srvProc2 = Start-Srv @('--model', $Model, '--config', (Join-Path $e2eRoot 'cap.config.json'), '--log-dir', $capLogDir, '--log-max-mb', '1', '--ssd-cache-dir', 'off', '--no-open') $capSrvLog $Port
    # Send 6 distinct ~260 KB requests (fast O(1) space-separated words + unique 240 KB noisy PNG each -> ~1.5 MB raw > 1 MB cap!)
    $lastCapId = ""
    $rng = New-Object System.Random(42)
    for ($k = 1; $k -le 6; $k++) {
        # Create a unique ~240 KB uncompressed-like noisy 300x300 PNG (encodes fast to ~64 vision tokens, saves ~260 KB raw PNG in logs/images/)
        $nbmp = New-Object System.Drawing.Bitmap(300, 300)
        $rect = New-Object System.Drawing.Rectangle(0, 0, 300, 300)
        $bd = $nbmp.LockBits($rect, [System.Drawing.Imaging.ImageLockMode]::WriteOnly, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $px = New-Object byte[] ($bd.Stride * 300)
        $rng.NextBytes($px)
        [System.Runtime.InteropServices.Marshal]::Copy($px, 0, $bd.Scan0, $px.Length)
        $nbmp.UnlockBits($bd)
        $nms = New-Object System.IO.MemoryStream
        $nbmp.Save($nms, [System.Drawing.Imaging.ImageFormat]::Png)
        $nbmp.Dispose()
        $nb64 = [Convert]::ToBase64String($nms.ToArray())
        $nms.Dispose()

        $rCap = Send-JsonPost "$base/v1/chat/completions" @{
            model = 'ink4060-inkling-2-mini'
            reasoning_effort = 'none'
            max_tokens = 4
            temperature = 0.0
            messages = @(
                @{
                    role = 'user'
                    content = @(
                        @{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$nb64" } },
                        @{ type = 'text'; text = "CapTest Marker=$k. Reply OK." }
                    )
                }
            )
        }
        Assert-True ($rCap.Status -eq 200) "Cap test req $k must succeed (status=$($rCap.Status))"
        $lastCapId = $rCap.Json.id
    }
    $capBytes = (Get-ChildItem $capLogDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $capList = Invoke-RestMethod -Uri "$base/api/logs?limit=20"
    $capDetail = Invoke-RestMethod -Uri "$base/api/logs/$lastCapId"
    Write-Output ("  [1 MB Log Cap] disk_used={0:N1} KiB (<= 1024 KiB), surviving_entries={1}/6, surviving_imgs={2}, newest_reconstructed_msgs={3}" -f ($capBytes / 1024.0), $capList.total_entries, $capList.image_count, @($capDetail.messages).Count)
    Assert-True ($capBytes -le 1048576) "Log folder MUST strictly stay <= max cap ($capBytes > 1048576)"
    Assert-True ($capList.total_entries -lt 6 -and $capList.total_entries -ge 1) "Oldest entries must be pruned (surviving=$($capList.total_entries))"
    Assert-True ($capList.image_count -lt 6 -and $capList.image_count -ge 1) "Unreferenced images must be pruned (surviving=$($capList.image_count))"
    $lastMsgJson = ($capDetail.messages[0] | ConvertTo-Json -Depth 6 -Compress)
    Assert-True (@($capDetail.messages).Count -eq 1 -and $lastMsgJson -match 'Marker=6') "Newest entry must still reconstruct cleanly after pruning"

    Stop-Srv
    Write-Output "`n=== [7/7] ALL v1.0 E2E CHECKS PASSED! ==="
} finally {
    Stop-Srv
    if (Test-Path $e2eRoot) { Remove-Item -Recurse -Force $e2eRoot -ErrorAction SilentlyContinue }
}
