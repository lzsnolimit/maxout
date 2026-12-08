param(
  [string]$Url = "http://127.0.0.1:18088",
  [int]$MaxTokens = 256
)
$ErrorActionPreference = 'Stop'

Write-Output "=== 1. /health & /v1/models ==="
$health = Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 10
$health | ConvertTo-Json -Compress
$models = Invoke-RestMethod -Uri "$Url/v1/models" -TimeoutSec 10
$Model = $models.data[0].id
Write-Output "Discovered model: $Model"

function Invoke-Chat([string]$Name, [array]$Messages, [int]$MaxTok, [bool]$Draft = $true) {
  $bodyObj = @{
    model = $Model
    messages = $Messages
    temperature = 0.0
    max_tokens = $MaxTok
    stream = $false
    draft = $Draft
  }
  $body = $bodyObj | ConvertTo-Json -Depth 6 -Compress
  $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $resp = Invoke-RestMethod -Uri "$Url/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Body $bytes -TimeoutSec 600
  $sw.Stop()
  $tim = $resp.timings
  $txt = ($resp.choices[0].message.content -replace '\s+', ' ').Trim()
  if ($txt.Length -gt 110) { $txt = $txt.Substring(0, 110) + "..." }
  [pscustomobject]@{
    Test = $Name
    Draft = $Draft
    PromptTok = $resp.usage.prompt_tokens
    Reused = $tim.cache_n
    GenTok = $resp.usage.completion_tokens
    WallSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    Prefill_TPS = [math]::Round([double]$tim.prompt_per_second, 1)
    Decode_TPS = [math]::Round([double]$tim.predicted_per_second, 1)
    DraftAcc = if ($tim.draft_proposed -gt 0) { "$([math]::Round(100.0 * $tim.draft_accepted / $tim.draft_proposed, 1))%" } else { "-" }
    Sample = $txt
  }
}

Write-Output "`n=== 2. Head-to-Head bench-inkling.ps1 Suite (DSpark ON vs OFF) ==="
$null = Invoke-Chat "warmup" @(@{ role = "user"; content = "Reply with OK only." }) 16 $true

$pCode = "Write a concise Python function implementing binary search with edge-case handling and type hints. Output code and brief explanation."
$pMath = "Solve step by step: A train leaves at 60 km/h and another 90 km away approaches at 90 km/h. When do they meet and how far did the first train travel?"
$pLong2k = (("The quick brown fox jumps over the lazy dog in an agentic workflow benchmark test. " * 120).Trim()) + "`nSummarize the repeating sentence above in one short sentence."

$r_code_d = Invoke-Chat "code_dspark" @(@{ role = "user"; content = $pCode }) $MaxTokens $true
$r_math_d = Invoke-Chat "math_dspark" @(@{ role = "user"; content = $pMath }) $MaxTokens $true
$r_2k_d   = Invoke-Chat "prefill_2k_dspark" @(@{ role = "user"; content = $pLong2k }) 64 $true

$r_code_p = Invoke-Chat "code_plain" @(@{ role = "user"; content = $pCode }) $MaxTokens $false
$r_math_p = Invoke-Chat "math_plain" @(@{ role = "user"; content = $pMath }) $MaxTokens $false

@($r_code_d, $r_math_d, $r_2k_d, $r_code_p, $r_math_p) | Format-Table Test, Draft, PromptTok, Reused, GenTok, WallSec, Prefill_TPS, Decode_TPS, DraftAcc -AutoSize

Write-Output "`n=== 3. Priority B.3: Cross-Request Independent System Prompt Reuse (2K System Prompt) ==="
$sys2k = "You are a senior systems engineer reviewing a distributed KV cache architecture.`n" + (("Rule: Always verify refcounts, alignment, and zero-copy semantics before committing pages. " * 120).Trim())
$s1 = Invoke-Chat "sys_req1_cold" @(@{ role = "system"; content = $sys2k }, @{ role = "user"; content = "List 3 key invariants in one sentence." }) 48 $true
$s2 = Invoke-Chat "sys_req2_warm" @(@{ role = "system"; content = $sys2k }, @{ role = "user"; content = "Why does copy-on-write help shared system prompts? Answer briefly." }) 48 $true
$s3 = Invoke-Chat "sys_req3_warm" @(@{ role = "system"; content = $sys2k }, @{ role = "user"; content = "What prevents memory leaks on eviction? Answer briefly." }) 48 $true
@($s1, $s2, $s3) | Format-Table Test, PromptTok, Reused, GenTok, WallSec, Prefill_TPS, Decode_TPS, DraftAcc -AutoSize

Write-Output "`n=== 4. Priority B.1: 8 Concurrent Mixed-Length Requests Sharing Total Context Pool (ZERO --parallel cap!) ==="
$jobs = @()
$tConc0 = [System.Diagnostics.Stopwatch]::StartNew()
for ($i = 1; $i -le 8; $i++) {
  $rep = 5 * $i
  $uPrompt = (("Explain CUDA warp shuffles and memory coalescing. " * $rep).Trim()) + "`nGive a 2-sentence summary (request #$i)."
  $jobs += Start-Job -ScriptBlock {
    param($u, $m, $p, $idx)
    $body = @{
      model = $m
      messages = @(@{ role = "user"; content = $p })
      temperature = 0.0
      max_tokens = 48
      stream = $false
      draft = $true
    } | ConvertTo-Json -Depth 5 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-RestMethod -Uri "$u/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Body $bytes -TimeoutSec 300
    $sw.Stop()
    [pscustomobject]@{
      Req = "conc_$idx"
      PromptTok = $resp.usage.prompt_tokens
      GenTok = $resp.usage.completion_tokens
      WallSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
      Decode_TPS = [math]::Round([double]$resp.timings.predicted_per_second, 1)
    }
  } -ArgumentList $Url, $Model, $uPrompt, $i
}
$concRes = $jobs | Wait-Job | Receive-Job
$jobs | Remove-Job
$tConc0.Stop()
$concRes | Format-Table Req, PromptTok, GenTok, WallSec, Decode_TPS -AutoSize
$totGen = ($concRes | Measure-Object -Property GenTok -Sum).Sum
Write-Output "8-Way Concurrent Wall=$($tConc0.Elapsed.TotalSeconds.ToString('F2'))s | Aggregate GenTok=$totGen | Aggregate TPS=$([math]::Round($totGen / $tConc0.Elapsed.TotalSeconds, 1)) tok/s"

Write-Output "`n=== 5. SSE Streaming Verification (stream=true) ==="
$sseBody = (@{
  model = $Model
  messages = @(@{ role = "user"; content = "Count from 1 to 5 separated by commas." })
  temperature = 0.0
  max_tokens = 32
  stream = $true
  draft = $true
} | ConvertTo-Json -Depth 5 -Compress)
$sseResp = Invoke-WebRequest -Uri "$Url/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($sseBody)) -TimeoutSec 60 -UseBasicParsing
$sseLines = ($sseResp.Content -split "`n") | Where-Object { $_ -match '^data: ' }
Write-Output "SSE chunks received: $($sseLines.Count) | Ends with [DONE]: $($sseLines[-1].Trim() -eq 'data: [DONE]')"

Write-Output "`n=== 5b. Long-Context Codebase Suite via HTTP (16K / 32K / 64K Cold T1 + Cached T2) ==="
$codeBlock = @"
// Module: distributed paged KV pool with reference-counted copy-on-write radix tree.
// Handles variable-length sequences sharing a single VRAM+RAM dynamic context budget.
struct KvBlock { uint32_t phys_id; uint32_t ref_count; uint64_t content_hash; };
bool acquire_prefix(const std::vector<int32_t>& tokens, SequenceKvState& seq) {
    return match_longest_aligned_prefix(tokens, seq.global_blocks, seq.num_tokens);
}
"@
$longRows = @()
foreach ($targetK in @(16, 32, 64)) {
  # ~138 tokens per chunk (header + codeBlock) -> ~targetK * 1024 tokens cleanly inside 102K auto-VRAM pool
  $reps = [int]($targetK * 7.4)
  $sb = New-Object System.Text.StringBuilder ($reps * ($codeBlock.Length + 32))
  for ($r = 0; $r -lt $reps; $r++) {
    [void]$sb.Append("// File_${targetK}k_Chunk_${r}.hpp`n")
    [void]$sb.Append($codeBlock)
  }
  $doc = $sb.ToString()
  $t1 = Invoke-Chat "ctx_${targetK}k_T1_cold" @(@{ role = "system"; content = $doc }, @{ role = "user"; content = "What data structure manages KV blocks in this codebase? Answer in one short sentence." }) 32 $true
  $t2 = Invoke-Chat "ctx_${targetK}k_T2_warm" @(@{ role = "system"; content = $doc }, @{ role = "user"; content = "How does acquire_prefix handle aligned prefixes? Answer in one short sentence." }) 32 $true
  $longRows += $t1
  $longRows += $t2
}
$longRows | Format-Table Test, PromptTok, Reused, GenTok, WallSec, Prefill_TPS, Decode_TPS, DraftAcc -AutoSize

Write-Output "`n=== 5c. Over-Capacity Dynamic Pool Guard Test ==="
try {
  $huge = "token " * 115000
  $null = Invoke-Chat "over_capacity" @(@{ role = "user"; content = $huge }) 8 $false
  throw "UNEXPECTED: over-capacity prompt succeeded"
} catch {
  $status = $null
  if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
    $status = [int]$_.Exception.Response.StatusCode
  }
  if ($status -ne 400) {
    throw "FAIL: Expected HTTP 400 for over-capacity prompt, got HTTP $status ($($_.Exception.Message))"
  }
  Write-Output "PASS: Over-capacity prompt cleanly rejected with exact HTTP 400 JSON (zero OOM!)"
}

Write-Output "`n=== 6. /metrics ==="
Invoke-RestMethod -Uri "$Url/metrics" -TimeoutSec 10
