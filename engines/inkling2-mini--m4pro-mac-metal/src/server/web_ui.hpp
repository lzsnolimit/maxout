#pragma once

#include <string>

namespace ink4060 {

inline const std::string& management_web_ui_html() {
    static const std::string kHtml = std::string(R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ink4060 -- Personal Local LLM Server</title>
<style>
:root{--bg:#0d1016;--card:#141923;--card2:#1a2130;--border:#252f42;--text:#e6edf7;--muted:#8b98b0;--accent:#5b8cff;--green:#34d399;--amber:#fbbf24;--red:#f87171;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:14px;line-height:1.45;padding:20px;max-width:1180px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;padding-bottom:14px;border-bottom:1px solid var(--border);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px}
.brand h1{font-size:20px;font-weight:700;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#15271f;color:var(--green);border:1px solid #224436}
.pill.busy{background:#2a2212;color:var(--amber);border-color:#4d3c19}
.pill.err{background:#2c1518;color:var(--red);border-color:#532328}
.sub{color:var(--muted);font-size:12px;font-family:var(--mono)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:15px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:10px;display:flex;justify-content:space-between;align-items:center}
.big{font-size:22px;font-weight:700;font-family:var(--mono);margin-bottom:6px}
.bar{height:8px;background:#0a0d12;border-radius:4px;overflow:hidden;border:1px solid var(--border);margin:6px 0 8px}
.bar>div{height:100%;background:linear-gradient(90deg,var(--accent),#7aa5ff);transition:width .35s}
.bar.green>div{background:linear-gradient(90deg,#10b981,var(--green))}
.bar.amber>div{background:linear-gradient(90deg,#d97706,var(--amber))}
.kv{display:flex;justify-content:space-between;gap:8px;font-size:12.5px;padding:2.5px 0;color:var(--muted)}
.kv b{color:var(--text);font-family:var(--mono);font-weight:600}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:16px}
@media(max-width:860px){.two{grid-template-columns:1fr}}
label{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}
input[type=text],input[type=number],input[type=password]{width:100%;background:#0a0d12;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:8px 10px;font-family:var(--mono);font-size:13px;outline:none}
input:focus{border-color:var(--accent)}
.row{display:flex;gap:8px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
.row>*{flex:1}
.row .fit{flex:0 0 auto}
.chk{display:flex;align-items:center;gap:8px;margin:8px 0 10px;cursor:pointer;color:var(--text);font-size:13px}
.chk input{width:16px;height:16px;accent-color:var(--accent)}
button{background:var(--accent);color:#fff;border:none;border-radius:6px;padding:8px 13px;font-size:13px;font-weight:600;cursor:pointer}
button:hover{filter:brightness(1.1)}
button.sec{background:var(--card2);color:var(--text);border:1px solid var(--border)}
button.sm{padding:4px 8px;font-size:11.5px}
.urlbox{display:flex;align-items:center;gap:6px;background:#0a0d12;border:1px solid var(--border);border-radius:6px;padding:6px 8px;margin-top:5px;font-family:var(--mono);font-size:12px}
.urlbox span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.msg-status{font-size:12px;margin-left:8px;color:var(--green)}
.msg-status.err{color:var(--red)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:8px 8px;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase}
tr.req-row{cursor:pointer}
tr.req-row:hover{background:var(--card2)}
.tag{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;font-family:var(--mono);background:#1b263b;color:#93c5fd}
.tag.anth{background:#291f38;color:#d8b4fe}
.tag.err{background:#34181c;color:var(--red)}
.detail-box{background:#0b0e14;border:1px solid var(--border);border-radius:8px;padding:12px;margin:6px 0 10px}
.msg-item{border-left:3px solid var(--border);padding:6px 10px;margin:8px 0;background:var(--card)}
.msg-item.user{border-color:var(--accent)}
.msg-item.assistant{border-color:var(--green)}
.msg-item.thinking{border-color:var(--amber)}
.msg-item.tool{border-color:#c084fc}
.msg-role{font-size:11px;font-weight:700;text-transform:uppercase;color:var(--muted);margin-bottom:4px;font-family:var(--mono)}
pre{white-space:pre-wrap;word-break:break-word;font-family:var(--mono);font-size:12px;color:var(--text);max-height:360px;overflow:auto}
.thumb{max-width:280px;max-height:220px;border-radius:6px;border:1px solid var(--border);margin-top:6px;display:block}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>ink4060</h1>
    <span id="statusPill" class="pill">READY</span>
    <span id="modelSub" class="sub">loading...</span>
  </div>
  <div id="gpuSub" class="sub"></div>
</header>

<div class="grid">
  <div class="card">
    <h2>GPU VRAM &amp; Telemetry <span id="vramPct" class="sub">0%</span></h2>
    <div id="vramVal" class="big">-</div>
    <div class="bar"><div id="vramBar" style="width:0%"></div></div>
    <div class="kv"><span>GPU Load / Temp</span><b id="gpuLoadTemp">-</b></div>
    <div class="bar green"><div id="gpuUtilBar" style="width:0%"></div></div>
    <div class="kv"><span>Power / Clocks</span><b id="gpuPwrClk">-</b></div>
    <div class="kv"><span>KV Pool / Vision</span><b id="kvMode">-</b></div>
  </div>
  <div class="card">
    <h2>Dynamic Context Pool <span id="ctxPct" class="sub">0%</span></h2>
    <div id="ctxVal" class="big">-</div>
    <div class="bar green"><div id="ctxBar" style="width:0%"></div></div>
    <div class="kv"><span>Active / Queued</span><b id="actQ">-</b></div>
    <div class="kv"><span>Completed / Failed</span><b id="compFail">-</b></div>
  </div>
  <div class="card">
    <h2>Inference &amp; DSpark <span id="batchWays" class="sub">1~4 Way Adaptive</span></h2>
    <div id="spdVal" class="big">-</div>
    <div class="kv"><span>Total / Per-Stream Decode</span><b id="totStreamSpd">-</b></div>
    <div class="kv"><span>Last Prefill Speed</span><b id="lastSpd">-</b></div>
    <div class="kv"><span>DSpark Accept Rate</span><b id="dsparkAcc">-</b></div>
    <div class="kv"><span>Avg Tokens / Round</span><b id="dsparkTok">-</b></div>
    <div class="kv"><span>Prefix Reused Total</span><b id="reuseTot">-</b></div>
  </div>
  <div class="card">
    <h2>3-Tier Prompt Cache</h2>
    <div class="kv"><span>Tier-0 VRAM KV Blocks</span><b id="t0Stat">-</b></div>
    <div class="kv"><span>Tier-1 RAM Cache (25%)</span><b id="t1Stat">-</b></div>
    <div class="bar amber"><div id="t1Bar" style="width:0%"></div></div>
    <div class="kv"><span>Tier-2 SSD Cache (200G)</span><b id="t2Stat">-</b></div>
    <div class="bar"><div id="t2Bar" style="width:0%"></div></div>
    <div class="kv"><span>SSD Hits / Offloads</span><b id="t2Hits">-</b></div>
  </div>
</div>

<div class="two">
  <div class="card">
    <h2>Server Settings <span class="sub">ink4060.config.json (hot-apply)</span></h2>
    <div class="row">
      <div>
        <label for="cfgPort">Port</label>
        <input id="cfgPort" type="number" min="1024" max="65535" value="18088">
      </div>
      <div>
        <label for="cfgMaxActive">Max Concurrency (1-4 Way)</label>
        <input id="cfgMaxActive" type="number" min="1" max="16" value="4">
      </div>
      <div>
        <label for="cfgKey">API Key (empty = no auth)</label>
        <input id="cfgKey" type="text" placeholder="Leave empty for open local access">
      </div>
    </div>
    <div class="row">
      <label class="chk fit"><input id="cfgLan" type="checkbox"> Allow LAN Access (bind 0.0.0.0)</label>
      <button type="button" class="sec sm fit" onclick="genKey()">Random Key</button>
      <button type="button" class="sec sm fit" onclick="clearKey()">Clear Key</button>
    </div>
    <div class="row" style="margin-bottom:0">
      <button type="button" class="fit" onclick="saveConfig()">Save &amp; Apply</button>
      <span id="cfgMsg" class="msg-status"></span>
    </div>
  </div>
  <div class="card">
    <h2>Client Endpoints <span id="bindMode" class="sub">127.0.0.1</span></h2>
    <label>OpenAI Base URL (Codex / OpenCode / Cline / Continue)</label>
    <div class="urlbox"><span id="oaiUrl">-</span><button type="button" class="sec sm fit" onclick="copyText('oaiUrl', this)">Copy</button></div>
    <label style="margin-top:10px">Anthropic Base URL (Claude Code: ANTHROPIC_BASE_URL)</label>
    <div class="urlbox"><span id="anthUrl">-</span><button type="button" class="sec sm fit" onclick="copyText('anthUrl', this)">Copy</button></div>
    <div class="kv" style="margin-top:10px"><span>LAN IP(s)</span><b id="lanIps">-</b></div>
  </div>
</div>

<div class="card">
  <h2>Recent Requests <span id="logQuota" class="sub">0 / 500 MB</span></h2>
  <div style="overflow-x:auto">
    <table>
      <thead>
        <tr><th>Time</th><th>Protocol</th><th>Tokens (In / Cached / Out)</th><th>Speed</th><th>Status</th><th>Preview</th></tr>
      </thead>
      <tbody id="reqBody"><tr><td colspan="6" style="color:var(--muted)">No requests yet.</td></tr></tbody>
    </table>
  </div>
</div>

<script>
)HTML") + std::string(R"HTML(let cfgLoaded = false;
let expandedId = null;
let detailCache = {};

function fmtMiB(b){ return (b/(1024*1024)).toFixed(1)+' MiB'; }
function fmtGiB(b){ return (b/(1024*1024*1024)).toFixed(2)+' GiB'; }
function esc(s){ return String(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function copyText(id, btn){
  const t = document.getElementById(id).textContent;
  const done = () => {
    if(btn){ const old = btn.textContent; btn.textContent = 'Copied!'; setTimeout(()=>{ btn.textContent = old; }, 1200); }
  };
  if(navigator.clipboard && navigator.clipboard.writeText){
    navigator.clipboard.writeText(t).then(done).catch(()=>{});
  } else {
    const ta = document.createElement('textarea');
    ta.value = t; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try{ document.execCommand('copy'); done(); }catch(e){}
    document.body.removeChild(ta);
  }
}
function genKey(){
  const chars='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
  let k='sk-ink4060-';
  for(let i=0;i<24;i++) k+=chars[Math.floor(Math.random()*chars.length)];
  document.getElementById('cfgKey').value=k;
}
function clearKey(){ document.getElementById('cfgKey').value=''; }

function updateUrls(port, allowLan, lanIps){
  const host = (allowLan && lanIps && lanIps.length) ? lanIps[0] : '127.0.0.1';
  document.getElementById('oaiUrl').textContent = 'http://'+host+':'+port+'/v1';
  document.getElementById('anthUrl').textContent = 'http://'+host+':'+port;
  document.getElementById('bindMode').textContent = allowLan ? ('0.0.0.0:'+port) : ('127.0.0.1:'+port);
  document.getElementById('lanIps').textContent = (lanIps && lanIps.length) ? lanIps.join(', ') : 'none detected';
}

async function loadConfig(){
  try{
    const r = await fetch('/api/config');
    if(!r.ok) return;
    const c = await r.json();
    document.getElementById('cfgPort').value = c.port;
    if(c.max_active_requests !== undefined) document.getElementById('cfgMaxActive').value = c.max_active_requests;
    document.getElementById('cfgLan').checked = !!c.allow_lan;
    document.getElementById('cfgKey').value = c.api_key || '';
    updateUrls(c.port, c.allow_lan, c.lan_ips);
    cfgLoaded = true;
  }catch(e){}
}

async function saveConfig(){
  const msg = document.getElementById('cfgMsg');
  msg.className='msg-status';
  msg.textContent='Applying...';
  const port = parseInt(document.getElementById('cfgPort').value, 10);
  const max_active_requests = parseInt(document.getElementById('cfgMaxActive').value || '4', 10);
  const allow_lan = document.getElementById('cfgLan').checked;
  const api_key = document.getElementById('cfgKey').value.trim();
  const oldPort = parseInt(location.port || '80', 10);
  try{
    const r = await fetch('/api/config', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({port, max_active_requests, allow_lan, api_key})
    });
    const d = await r.json();
    if(!r.ok){
      msg.className='msg-status err';
      msg.textContent = (d.error && d.error.message) ? d.error.message : 'Save failed';
      return;
    }
    updateUrls(d.port, d.allow_lan, d.lan_ips);
    if(d.port !== oldPort){
      msg.textContent='Port changed to '+d.port+' -- redirecting...';
      setTimeout(()=>{ location.href = location.protocol+'//'+location.hostname+':'+d.port+'/'; }, 600);
    } else {
      msg.textContent='Saved & hot-applied!';
      setTimeout(()=>{ msg.textContent=''; }, 3000);
    }
  }catch(e){
    msg.className='msg-status err';
    msg.textContent='Error: '+e.message;
  }
}

async function refreshStatus(){
  try{
    const r = await fetch('/api/status');
    if(!r.ok) return;
    const s = await r.json();
    const pill = document.getElementById('statusPill');
    pill.textContent = s.active_requests > 0 ? ('ACTIVE ('+s.active_requests+')') : 'READY';
    pill.className = s.active_requests > 0 ? 'pill busy' : 'pill';
    document.getElementById('modelSub').textContent = s.model + ' | chunk=' + s.prefill_chunk;
    document.getElementById('gpuSub').textContent = s.gpu_name || '';

    const vp = s.vram_total_mib > 0 ? Math.min(100, s.vram_used_mib*100/s.vram_total_mib) : 0;
    document.getElementById('vramPct').textContent = vp.toFixed(1)+'%';
    document.getElementById('vramVal').textContent = s.vram_used_mib.toFixed(0)+' / '+s.vram_total_mib.toFixed(0)+' MiB';
    document.getElementById('vramBar').style.width = vp.toFixed(1)+'%';
    const gu = s.gpu_util_pct || 0;
    const gt = s.gpu_temp_c || 0;
    const ltEl = document.getElementById('gpuLoadTemp');
    ltEl.textContent = gu + '%  |  ' + gt + '  degC';
    ltEl.style.color = gt >= 78 ? 'var(--red)' : (gt >= 68 ? 'var(--amber)' : 'var(--green)');
    const uBar = document.getElementById('gpuUtilBar');
    uBar.style.width = Math.min(100, gu) + '%';
    uBar.parentElement.className = gt >= 75 ? 'bar amber' : 'bar green';
    const pw = (s.gpu_power_w || 0).toFixed(1);
    const pl = (s.gpu_power_limit_w || 175).toFixed(0);
    const cSm = s.gpu_clock_sm_mhz || 0;
    const cMem = s.gpu_clock_mem_mhz || 0;
    document.getElementById('gpuPwrClk').textContent = pw + '/' + pl + 'W | ' + cSm + '/' + cMem + ' MHz';
    const visTxt = s.vision_available ? ('Vis ON ('+s.total_images_encoded+')') : 'Vis OFF';
    document.getElementById('kvMode').textContent = s.kv_quant + ' | ' + visTxt;

    const cp = s.max_context_tokens > 0 ? Math.min(100, s.active_context_tokens*100/s.max_context_tokens) : 0;
    document.getElementById('ctxPct').textContent = cp.toFixed(1)+'%';
    document.getElementById('ctxVal').textContent = s.active_context_tokens+' / '+s.max_context_tokens+' tok';
    document.getElementById('ctxBar').style.width = cp.toFixed(1)+'%';
    document.getElementById('actQ').textContent = s.active_requests+' / '+s.queued_requests;
    document.getElementById('compFail').textContent = s.completed_requests+' / '+s.failed_requests;

    const totDec = (s.last_total_decode_tps !== undefined) ? s.last_total_decode_tps : (s.last_decode_tps || 0);
    const stDec = (s.last_stream_decode_tps !== undefined && s.last_stream_decode_tps > 0) ? s.last_stream_decode_tps : totDec;
    const ways = s.last_decode_ways || 1;
    const maxAct = s.max_active_requests || 4;
    document.getElementById('batchWays').textContent = ways > 1 ? (ways+'-Way Fused (Max '+maxAct+')') : ('1~'+maxAct+' Way Adaptive');
    document.getElementById('spdVal').textContent = totDec > 0 ? (totDec.toFixed(1)+' tok/s' + (ways > 1 ? (' ('+ways+'-Way)') : '')) : (s.dspark_enabled ? 'DSpark ON' : 'Idle');
    document.getElementById('totStreamSpd').textContent = totDec > 0 ? (totDec.toFixed(1)+' / '+stDec.toFixed(1)+' tok/s ('+ways+'x)') : '-';
    document.getElementById('lastSpd').textContent = s.last_prefill_tps.toFixed(0)+' tok/s';
    document.getElementById('dsparkAcc').textContent = s.dspark_enabled ? ((s.dspark_accept_rate*100).toFixed(1)+'% ('+s.dspark_accepted+'/'+s.dspark_drafted+')') : 'OFF';
    document.getElementById('dsparkTok').textContent = s.dspark_avg_tok_per_round.toFixed(2);
    document.getElementById('reuseTot').textContent = s.total_reused_tokens+' / '+s.total_prompt_tokens+' tok';

    document.getElementById('t0Stat').textContent = s.kv_vram_used_blocks+' / '+s.kv_vram_total_blocks+' blks';
    const rPct = s.ram_budget_bytes > 0 ? Math.min(100, s.ram_used_bytes*100/s.ram_budget_bytes) : 0;
    document.getElementById('t1Stat').textContent = fmtMiB(s.ram_used_bytes)+' / '+fmtGiB(s.ram_budget_bytes)+' ('+s.ram_blocks_parked+' blks)';
    document.getElementById('t1Bar').style.width = rPct.toFixed(1)+'%';
    const sPct = s.ssd_budget_bytes > 0 ? Math.min(100, s.ssd_used_bytes*100/s.ssd_budget_bytes) : 0;
    document.getElementById('t2Stat').textContent = fmtMiB(s.ssd_used_bytes)+' / '+fmtGiB(s.ssd_budget_bytes)+' ('+s.ssd_blocks_stored+' blks)';
    document.getElementById('t2Bar').style.width = sPct.toFixed(1)+'%';
    document.getElementById('t2Hits').textContent = s.ssd_hits+' hits / '+s.ssd_offloads+' offloads';

    if(!cfgLoaded){ loadConfig(); }
    else { updateUrls(s.port, s.allow_lan, s.lan_ips); }
  }catch(e){
    const pill = document.getElementById('statusPill');
    pill.textContent = 'OFFLINE';
    pill.className = 'pill err';
  }
}

function renderMessageBody(m){
  let html = '';
  if(m.reasoning_content){
    html += '<div class="sub" style="margin-bottom:4px;color:var(--amber)">thinking:</div><pre style="margin-bottom:6px;opacity:.9">'+esc(m.reasoning_content)+'</pre>';
  }
  if(typeof m.content === 'string' && m.content.length){
    html += '<pre>'+esc(m.content)+'</pre>';
  } else if(Array.isArray(m.content)){
    for(const p of m.content){
      if(p.type === 'image_ref' && p.file){
        html += '<div><span class="sub">Image: '+esc(p.file)+' ('+(p.width||'?')+'x'+(p.height||'?')+')</span><img class="thumb" src="/api/logs/images/'+encodeURIComponent(p.file)+'"></div>';
      } else if(p.text){
        html += '<pre>'+esc(p.text)+'</pre>';
      } else {
        html += '<pre>'+esc(JSON.stringify(p,null,2))+'</pre>';
      }
    }
  }
  if(m.tool_calls && m.tool_calls.length){
    html += '<pre>'+esc(JSON.stringify(m.tool_calls,null,2))+'</pre>';
  }
  return html || '<pre>(empty)</pre>';
}

function renderDetailHtml(d){
  let h = '<div class="detail-box">';
  h += '<div class="sub" style="margin-bottom:8px">ID: '+esc(d.id)+' | Prefix dedup: '+(d.prefix_ref ? ('ref='+esc(d.prefix_ref)+' ('+d.prefix_len+' shared + '+d.delta_count+' new)') : ('root ('+d.delta_count+' msgs)'))+' | Prefill: '+d.metrics.prefill_tps.toFixed(0)+' tok/s | Decode: '+d.metrics.decode_tps.toFixed(1)+' tok/s</div>';
  for(const m of (d.messages || [])){
    const cls = m.role === 'user' ? 'user' : (m.role === 'assistant' ? 'assistant' : (m.role === 'tool' ? 'tool' : ''));
    h += '<div class="msg-item '+cls+'"><div class="msg-role">'+esc(m.role)+(m.name?(' ('+esc(m.name)+')'):'')+'</div>'+renderMessageBody(m)+'</div>';
  }
  if(d.response && d.response.thinking){
    h += '<div class="msg-item thinking"><div class="msg-role">assistant thinking</div><pre>'+esc(d.response.thinking)+'</pre></div>';
  }
  if(d.response && d.response.content){
    h += '<div class="msg-item assistant"><div class="msg-role">assistant response</div><pre>'+esc(d.response.content)+'</pre></div>';
  }
  if(d.response && d.response.tool_calls && d.response.tool_calls.length){
    h += '<div class="msg-item tool"><div class="msg-role">assistant tool_calls</div><pre>'+esc(JSON.stringify(d.response.tool_calls,null,2))+'</pre></div>';
  }
  if(d.error){
    h += '<div class="msg-item"><div class="msg-role" style="color:var(--red)">error</div><pre>'+esc(d.error)+'</pre></div>';
  }
  h += '</div>';
  return h;
}

async function toggleDetail(id){
  if(expandedId === id){ expandedId = null; refreshLogs(); return; }
  expandedId = id;
  if(!detailCache[id]){
    try{
      const r = await fetch('/api/logs/'+encodeURIComponent(id));
      if(r.ok) detailCache[id] = await r.json();
    }catch(e){}
  }
  refreshLogs();
}

async function refreshLogs(){
  try{
    const r = await fetch('/api/logs?limit=30');
    if(!r.ok) return;
    const data = await r.json();
    document.getElementById('logQuota').textContent =
      (data.used_bytes/(1024*1024)).toFixed(2)+' / '+(data.max_bytes/(1024*1024)).toFixed(0)+' MB ('+data.total_entries+' reqs, '+data.blob_count+' blobs, '+data.image_count+' imgs)';
    const tb = document.getElementById('reqBody');
    if(!data.requests || !data.requests.length){
      tb.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No requests yet.</td></tr>';
      return;
    }
    let rows = '';
    for(const q of data.requests){
      const tm = new Date(q.ts_ms).toLocaleTimeString();
      const ptag = q.protocol === 'anthropic' ? '<span class="tag anth">Anthropic</span>' : '<span class="tag">OpenAI</span>';
      const stag = q.status >= 400 ? '<span class="tag err">'+q.status+'</span>' : esc(q.finish_reason || q.status);
      rows += '<tr class="req-row" onclick="toggleDetail(\''+esc(q.id)+'\')">'
        +'<td class="sub">'+esc(tm)+'</td>'
        +'<td>'+ptag+(q.image_count?(' <span class="tag">'+q.image_count+' img</span>'):'')+'</td>'
        +'<td class="sub">'+q.prompt_tokens+' / '+q.cached_tokens+' / '+q.completion_tokens+'</td>'
        +'<td class="sub">'+q.prefill_tps.toFixed(0)+'p / '+q.decode_tps.toFixed(1)+'d</td>'
        +'<td>'+stag+'</td>'
        +'<td style="max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'+esc(q.preview)+'</td>'
        +'</tr>';
      if(expandedId === q.id && detailCache[q.id]){
        rows += '<tr><td colspan="6">'+renderDetailHtml(detailCache[q.id])+'</td></tr>';
      }
    }
    tb.innerHTML = rows;
  }catch(e){}
}

loadConfig();
refreshStatus();
refreshLogs();
setInterval(refreshStatus, 2000);
setInterval(refreshLogs, 3500);
</script>
</body>
</html>
)HTML");
    return kHtml;
}

}  // namespace ink4060
