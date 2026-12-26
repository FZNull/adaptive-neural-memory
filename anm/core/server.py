"""ANM-v8.1 Pure Universal Local Server: Monochrome Streaming UI + Full Markdown Renderer
(open streaming code fences, tables, headings, copy button, Stop/Continue controls) + OpenAI `/v1/*`.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from anm.core.agent import UniversalAgent

HTML_UI = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ANM-v8.1 Pure Universal — Streaming Local</title>
<style>
  :root { --bg:#fafafa; --fg:#0e0e0e; --muted:#5c5c5c; --line:#e4e4e4; --card:#ffffff; --codebg:#f4f4f4; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.62 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); display:flex; flex-direction:column; height:100vh; }
  header { padding:13px 22px; border-bottom:1px solid var(--line); background:var(--card); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  .brand { font-weight:700; letter-spacing:-0.02em; font-size:16px; }
  .brand span { font-weight:400; color:var(--muted); margin-left:8px; font-size:12.5px; }
  .controls { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  select, button { font:inherit; font-size:13px; border:1px solid #111; background:#fff; color:#111; padding:6px 11px; border-radius:6px; cursor:pointer; }
  button.primary { background:#111; color:#fff; }
  button.danger { background:#fff; color:#111; border:1.5px solid #111; font-weight:600; }
  button.ghost { border-color:#ccc; color:#333; }
  button:disabled, select:disabled { opacity:.45; cursor:wait; }
  label.chk { font-size:12.5px; color:#333; display:flex; align-items:center; gap:5px; user-select:none; }
  .stats { font-family:ui-monospace,Consolas,monospace; font-size:11.8px; color:var(--muted); padding:7px 22px; border-bottom:1px solid var(--line); background:#f2f2f2; display:flex; gap:16px; flex-wrap:wrap; }
  .stats b { color:var(--fg); }
  main { flex:1; overflow-y:auto; padding:22px; max-width:940px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:16px; }
  .msg { padding:15px 19px; border-radius:10px; border:1px solid var(--line); background:var(--card); max-width:98%; }
  .msg.user { align-self:flex-end; background:#111; color:#fff; border-color:#111; white-space:pre-wrap; max-width:85%; }
  .msg.bot { align-self:flex-start; width:100%; }
  .body { word-break:break-word; }
  .body p { margin:0 0 10px 0; }
  .body p:last-child { margin-bottom:0; }
  .body h1, .body h2, .body h3, .body h4 { margin:14px 0 8px 0; line-height:1.3; letter-spacing:-0.015em; }
  .body h1 { font-size:1.28em; } .body h2 { font-size:1.15em; } .body h3 { font-size:1.05em; }
  .body hr { border:0; border-top:1px solid var(--line); margin:14px 0; }
  .body ul, .body ol { margin:6px 0 10px 0; padding-left:22px; }
  .body li { margin:3px 0; }
  .body blockquote { margin:10px 0; padding:6px 12px; border-left:3px solid #111; background:#f7f7f7; color:#333; }
  .body table { border-collapse:collapse; width:100%; margin:12px 0; font-size:13.5px; }
  .body th, .body td { border:1px solid #d8d8d8; padding:7px 10px; text-align:left; vertical-align:top; }
  .body th { background:#f3f3f3; font-weight:600; }
  .body code { font-family:ui-monospace,Consolas,monospace; font-size:12.8px; background:#efefef; padding:1px 5px; border-radius:4px; }
  .body .math { font-family:ui-serif,Georgia,Cambria,serif; font-style:italic; background:#f5f5f5; padding:1px 5px; border-radius:4px; }
  .code-wrap { margin:12px 0; border:1px solid #dcdcdc; border-radius:8px; overflow:hidden; background:var(--codebg); }
  .code-hdr { display:flex; align-items:center; justify-content:space-between; padding:5px 11px; background:#eaeaea; border-bottom:1px solid #dcdcdc; font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:#333; }
  .copy-btn { font-size:11px; padding:2px 8px; border-radius:4px; border:1px solid #999; background:#fff; color:#111; }
  .code-wrap pre { margin:0; padding:12px 14px; overflow-x:auto; font-family:ui-monospace,Consolas,monospace; font-size:12.5px; line-height:1.5; white-space:pre; }
  .code-wrap pre code { background:none; padding:0; font-size:inherit; }
  details.think, details.tool { margin-bottom:10px; border-left:2px solid #999; padding:4px 10px; color:#444; font-size:12.8px; background:#f8f8f8; border-radius:0 6px 6px 0; }
  details.think summary, details.tool summary { cursor:pointer; font-weight:600; color:#222; }
  details .ttext { margin-top:6px; white-space:pre-wrap; font-family:ui-monospace,Consolas,monospace; font-size:12px; }
  .idle-note { margin-top:10px; padding:8px 12px; background:#f5f5f5; border-left:3px solid #111; font-size:12.5px; color:#222; }
  .trunc-bar { margin-top:10px; padding:8px 12px; background:#f5f5f5; border:1px solid #ccc; border-radius:6px; display:flex; align-items:center; justify-content:space-between; gap:10px; font-size:12.5px; }
  .meta { margin-top:10px; padding-top:8px; border-top:1px solid var(--line); font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; }
  .meta b { color:#111; }
  footer { padding:12px 22px; border-top:1px solid var(--line); background:var(--card); }
  form { max-width:940px; margin:0 auto; display:flex; gap:10px; }
  input[type=text] { flex:1; font:inherit; padding:11px 14px; border:1px solid #ccc; border-radius:8px; outline:none; }
  input[type=text]:focus { border-color:#111; }
</style>
</head>
<body>
<header>
  <div class="brand">ANM-v8.2 Pure<span>32K Contexto · Auto-VRAM · Tool Reflexivo · Grafo Hipocampo</span></div>
  <div class="controls">
    <select id="modelSel"></select>
    <select id="ctxSel" title="Ventana de contexto en VRAM">
      <option value="32k">32K Largo</option>
      <option value="16k">16K Mixto</option>
      <option value="8k">8K Turbo</option>
    </select>
    <button id="switchBtn" type="button">Cargar modelo</button>
    <label class="chk"><input type="checkbox" id="thinkChk" /> Pensar profundo</label>
    <button id="clearBtn" class="ghost" type="button">Nuevo chat</button>
  </div>
</header>
<div class="stats" id="stats">Conectando...</div>
<main id="chat"></main>
<footer>
  <form id="f">
    <input id="q" type="text" placeholder="Escribe cualquier pregunta o código (sin atajos, 100% modelo)..." autocomplete="off" />
    <button id="stopBtn" class="danger" type="button" style="display:none">Detener</button>
    <button id="sendBtn" class="primary" type="submit">Enviar</button>
  </form>
</footer>
<script>
const chat = document.getElementById('chat');
const stats = document.getElementById('stats');
const modelSel = document.getElementById('modelSel');
const ctxSel = document.getElementById('ctxSel');
const thinkChk = document.getElementById('thinkChk');
const qIn = document.getElementById('q');
const sendBtn = document.getElementById('sendBtn');
const stopBtn = document.getElementById('stopBtn');
const switchBtn = document.getElementById('switchBtn');
const clearBtn = document.getElementById('clearBtn');
let lastBotDiv = null;

function esc(s){ return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function formatMath(tex) {
  return tex
    .replace(/\\text\{([^}]*)\}/g, '$1')
    .replace(/\\times/g, '×').replace(/\\cdot/g, '·').replace(/\\approx/g, '≈')
    .replace(/\\leq/g, '≤').replace(/\\geq/g, '≥').replace(/\\neq/g, '≠')
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, '($1)/($2)')
    .replace(/\^2/g, '²').replace(/\^3/g, '³')
    .replace(/[{}]/g, '').trim();
}
function inlineMd(s) {
  let t = esc(s);
  t = t.replace(/`([^`]+)`/g, '<code>$1</code>');
  t = t.replace(/\$\$([^$\n]+)\$\$/g, (_, m) => `<span class="math">${formatMath(m)}</span>`);
  t = t.replace(/\$([^$\n]+)\$/g, (_, m) => `<span class="math">${formatMath(m)}</span>`);
  t = t.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
  t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<i>$2</i>');
  return t;
}

function renderProseBlock(txt) {
  const lines = txt.split('\n');
  let out = '', i = 0;
  while (i < lines.length) {
    const ln = lines[i];
    if (!ln.trim()) { i++; continue; }
    if (/^---+$/.test(ln.trim())) { out += '<hr/>'; i++; continue; }
    const hm = ln.match(/^(#{1,4})\s+(.*)$/);
    if (hm) { const lvl = hm[1].length; out += `<h${lvl}>${inlineMd(hm[2])}</h${lvl}>`; i++; continue; }
    if (ln.trim().startsWith('>')) {
      let bq = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) { bq.push(inlineMd(lines[i].replace(/^\s*>\s?/, ''))); i++; }
      out += `<blockquote>${bq.join('<br/>')}</blockquote>`; continue;
    }
    if (ln.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i+1])) {
      const splitRow = r => r.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      const hdr = splitRow(ln); i += 2;
      let rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i++; }
      out += '<table><thead><tr>' + hdr.map(h => `<th>${inlineMd(h)}</th>`).join('') + '</tr></thead><tbody>'
          + rows.map(r => '<tr>' + r.map(c => `<td>${inlineMd(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
      continue;
    }
    if (/^\s*[-*•]\s+/.test(ln)) {
      let items = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) { items.push(`<li>${inlineMd(lines[i].replace(/^\s*[-*•]\s+/, ''))}</li>`); i++; }
      out += `<ul>${items.join('')}</ul>`; continue;
    }
    if (/^\s*\d+\.\s+/.test(ln)) {
      let items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { items.push(`<li>${inlineMd(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`); i++; }
      out += `<ol>${items.join('')}</ol>`; continue;
    }
    let para = [];
    while (i < lines.length && lines[i].trim() && !/^#{1,4}\s+/.test(lines[i]) && !/^---+$/.test(lines[i].trim())
           && !lines[i].trim().startsWith('>') && !/^\s*[-*•]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i])) {
      para.push(inlineMd(lines[i])); i++;
    }
    out += `<p>${para.join('<br/>')}</p>`;
  }
  return out;
}

function renderMd(raw) {
  raw = raw.replace(/\r\n/g, '\n');
  // Streaming-safe fenced code splitter: handles BOTH closed AND still-open/truncated ``` blocks cleanly!
  const segs = [];
  const re = /```([a-zA-Z0-9_+-]*)[ \t]*\n/g;
  let pos = 0, m;
  while ((m = re.exec(raw)) !== null) {
    if (m.index > pos) segs.push({type:'prose', text: raw.slice(pos, m.index)});
    const lang = m[1] || 'text';
    const start = m.index + m[0].length;
    const end = raw.startsWith('```', start) ? start : raw.indexOf('\n```', start);
    if (end === -1) {
      segs.push({type:'code', lang, text: raw.slice(start), open: true});
      pos = raw.length;
      break;
    } else {
      segs.push({type:'code', lang, text: raw.slice(start, end), open: false});
      pos = end + (raw[end] === '\n' ? 4 : 3);
      if (raw[pos] === '\n') pos++;
      re.lastIndex = pos;
    }
  }
  if (pos < raw.length) segs.push({type:'prose', text: raw.slice(pos)});

  return segs.map(s => {
    if (s.type === 'prose') return renderProseBlock(s.text);
    const tag = s.open ? `${esc(s.lang)} · escribiendo…` : esc(s.lang);
    return `<div class="code-wrap"><div class="code-hdr"><span>${tag}</span><button type="button" class="copy-btn" onclick="copyCode(this)">Copiar</button></div><pre><code>${esc(s.text)}</code></pre></div>`;
  }).join('');
}

window.copyCode = (btn) => {
  const code = btn.closest('.code-wrap')?.querySelector('code')?.textContent || '';
  navigator.clipboard.writeText(code);
  btn.textContent = 'Copiado';
  setTimeout(() => btn.textContent = 'Copiar', 1400);
};

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    if (!r.ok || s.error) { stats.textContent = 'Error: ' + (s.error || r.status); return; }
    modelSel.innerHTML = '';
    for (const m of s.available_models) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = `[${m.family}] ${m.name}`;
      if (m.id === s.model_id) opt.selected = true;
      modelSel.appendChild(opt);
    }
    if (s.ctx_mode) ctxSel.value = s.ctx_mode;
    const g = s.graph || {nodes:0, edges:0};
    const cacheTag = s.effective_moe_cache_mib ? ` · Cache MoE: <b>${s.effective_moe_cache_mib} MiB</b>` : '';
    stats.innerHTML = `Modelo: <b>${s.model_id}</b> · Ctx: <b>${Math.round((s.ctx_size||0)/1024)}K</b>${cacheTag} · VRAM: <b>${s.vram_mib}/8188 MiB</b> (${s.free_vram_mib} libres) · Turnos: <b>${s.history_turns}</b> · Grafo: <b>${g.nodes}n/${g.edges}e</b>`;
    if (s.idle_note && lastBotDiv && !lastBotDiv.querySelector('.idle-note')) {
      const n = document.createElement('div');
      n.className = 'idle-note';
      n.textContent = 'Revisión en tiempo muerto (Hipocampo): ' + s.idle_note;
      lastBotDiv.appendChild(n);
    }
  } catch (e) { stats.textContent = 'Sin conexión: ' + e; }
}

function setBusy(b) {
  sendBtn.disabled = switchBtn.disabled = modelSel.disabled = ctxSel.disabled = b;
  stopBtn.style.display = b ? 'inline-block' : 'none';
}

stopBtn.onclick = async () => {
  stopBtn.disabled = true;
  try { await fetch('/api/abort', { method:'POST' }); } finally { stopBtn.disabled = false; }
};

switchBtn.onclick = async () => {
  setBusy(true);
  stats.textContent = `Liberando VRAM y pre-calentando ${modelSel.value} (${ctxSel.value.toUpperCase()})...`;
  try {
    const r = await fetch('/api/switch', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({model_id: modelSel.value, ctx_mode: ctxSel.value}) });
    const d = await r.json();
    if (!r.ok || d.error) alert('Error al cargar modelo: ' + (d.error || r.status));
    await refreshStatus();
  } finally { setBusy(false); }
};

clearBtn.onclick = async () => {
  await fetch('/api/clear', { method:'POST' });
  chat.innerHTML = '';
  lastBotDiv = null;
  await refreshStatus();
};

async function sendPrompt(q, continueTarget = null) {
  if (!q) return;
  let bDiv, thinkDet, toolDet, bodyDiv, metaDiv, rawText = '', rawThink = '';
  const isCont = Boolean(continueTarget);

  if (isCont) {
    ({ bDiv, thinkDet, toolDet, bodyDiv, metaDiv, rawText, rawThink } = continueTarget);
  } else {
    const uDiv = document.createElement('div'); uDiv.className = 'msg user'; uDiv.textContent = q;
    chat.appendChild(uDiv);
    bDiv = document.createElement('div'); bDiv.className = 'msg bot';
    lastBotDiv = bDiv;
    thinkDet = document.createElement('details'); thinkDet.className = 'think'; thinkDet.style.display = 'none';
    thinkDet.innerHTML = '<summary>Razonamiento interno</summary><div class="ttext"></div>';
    toolDet = document.createElement('details'); toolDet.className = 'tool'; toolDet.style.display = 'none';
    toolDet.innerHTML = '<summary>Verificación en Python</summary><div class="ttext"></div>';
    bodyDiv = document.createElement('div'); bodyDiv.className = 'body'; bodyDiv.textContent = '…';
    metaDiv = document.createElement('div'); metaDiv.className = 'meta';
    bDiv.appendChild(thinkDet); bDiv.appendChild(toolDet); bDiv.appendChild(bodyDiv); bDiv.appendChild(metaDiv);
    chat.appendChild(bDiv); chat.scrollTop = chat.scrollHeight;
  }

  setBusy(true);
  let contChunk = '';
  try {
    const resp = await fetch('/api/chat_stream', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({prompt: q, force_thinking: thinkChk.checked ? true : null, is_continue: isCont})
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data:')) continue;
        const ev = JSON.parse(ln.slice(5).trim());
        if (ev.type === 'think') {
          thinkDet.style.display = 'block';
          rawThink += ev.text;
          thinkDet.querySelector('.ttext').textContent = rawThink;
        } else if (ev.type === 'tool') {
          toolDet.style.display = 'block';
          toolDet.querySelector('summary').textContent = `Herramienta Python (${ev.ok ? 'OK' : 'Error'} · ${ev.ms} ms)`;
          toolDet.querySelector('.ttext').textContent = `Código:\n${ev.code}\n\nSalida:\n${ev.stdout}`;
        } else if (ev.type === 'replace_start') {
          rawText = '';
          bodyDiv.textContent = '…';
        } else if (ev.type === 'token') {
          if (isCont) {
            contChunk += ev.text;
            const cleaned = contChunk.replace(/^\s*```[a-zA-Z0-9_+-]*\n/, '');
            bodyDiv.innerHTML = renderMd(rawText + cleaned);
          } else {
            rawText += ev.text;
            bodyDiv.innerHTML = renderMd(rawText);
          }
        } else if (ev.type === 'done') {
          if (isCont) rawText = rawText + contChunk.replace(/^\s*```[a-zA-Z0-9_+-]*\n/, '');
          const r = ev.record;
          metaDiv.innerHTML = `<span><b>${r.decode_tps} tok/s</b></span><span>TTFT: <b>${r.ttft_ms} ms</b></span><span>Tokens: <b>${r.tokens}</b></span><span>Total: <b>${r.wall_ms} ms</b></span><span>Confianza: <b>${r.confidence}</b></span><span>VRAM: <b>${r.vram_mib} MiB</b></span>` + (r.cached_tokens ? `<span>KV hit: <b>${r.cached_tokens}</b></span>` : '') + (r.aborted ? `<span><b>Detenido</b></span>` : '');
          if (r.truncated) {
            const tb = document.createElement('div');
            tb.className = 'trunc-bar';
            tb.innerHTML = '<span>Respuesta cortada por límite de tokens.</span><button type="button" class="primary">Continuar en el mismo bloque</button>';
            tb.querySelector('button').onclick = () => {
              tb.remove();
              sendPrompt('Continúa exactamente desde donde te quedaste.', { bDiv, thinkDet, toolDet, bodyDiv, metaDiv, rawText, rawThink });
            };
            bDiv.insertBefore(tb, metaDiv);
          }
        } else if (ev.type === 'error') {
          bodyDiv.textContent = 'Error: ' + ev.error;
        }
        chat.scrollTop = chat.scrollHeight;
      }
    }
    await refreshStatus();
    setTimeout(refreshStatus, 2500);
  } catch (err) {
    bodyDiv.textContent = 'Error de conexión: ' + err;
  } finally { setBusy(false); qIn.focus(); }
}

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const q = qIn.value.trim();
  if (!q) return;
  qIn.value = '';
  await sendPrompt(q);
};
refreshStatus();
</script>
</body>
</html>
"""


def serve_v8(port: int = 8765, initial_model: str | None = None, ctx_mode: str = "32k") -> None:
    root = Path(__file__).resolve().parent.parent.parent
    agent = UniversalAgent(root, initial_model=initial_model, enable_idle_worker=True, ctx_mode=ctx_mode)
    print(f"[ANM-v8.2 Pure] READY http://127.0.0.1:{port} | {json.dumps(agent.status())}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:
            try:
                if self.path in ("/", "/index.html"):
                    self._send(200, HTML_UI.encode("utf-8"), "text/html; charset=utf-8")
                elif self.path == "/api/status":
                    self._send(200, json.dumps(agent.status()).encode("utf-8"))
                elif self.path == "/v1/models":
                    st = agent.status()
                    data = [{"id": m["id"], "object": "model", "owned_by": m["family"]} for m in st["available_models"]]
                    self._send(200, json.dumps({"object": "list", "data": data}).encode("utf-8"))
                else:
                    self._send(404, b'{"error":"not_found"}')
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                body = {}
            try:
                if self.path == "/api/switch":
                    st = agent.load_model(str(body.get("model_id", "")), ctx_mode=body.get("ctx_mode"))
                    self._send(200, json.dumps(st).encode("utf-8"))
                elif self.path == "/api/clear":
                    agent.cancel_idle()
                    agent.memory.clear()
                    self._send(200, json.dumps({"ok": True}).encode("utf-8"))
                elif self.path == "/api/abort":
                    agent.abort_active()
                    self._send(200, json.dumps({"ok": True}).encode("utf-8"))
                elif self.path == "/api/chat_stream":
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        self._send(400, b'{"error":"empty prompt"}')
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    for ev in agent.stream_turn(
                        prompt,
                        force_thinking=body.get("force_thinking"),
                        is_continue=bool(body.get("is_continue", False)),
                    ):
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                elif self.path == "/v1/chat/completions":
                    msgs = body.get("messages") or []
                    user_prompt = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
                    stream = bool(body.get("stream", False))
                    cid = f"chatcmpl-anm-{int(time.time() * 1000)}"
                    mid = agent.engine.profile.model_id if agent.engine else "anm"
                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        for ev in agent.stream_turn(user_prompt, use_history=False):
                            if ev["type"] == "token":
                                chunk = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": mid,
                                    "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                                }
                                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                        end_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "model": mid,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        self.wfile.write(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    else:
                        rec: dict[str, Any] = {}
                        for ev in agent.stream_turn(user_prompt, use_history=False):
                            if ev["type"] == "done":
                                rec = ev["record"]
                        resp_obj = {
                            "id": cid,
                            "object": "chat.completion",
                            "model": mid,
                            "choices": [
                                {"index": 0, "message": {"role": "assistant", "content": rec.get("answer", "")}, "finish_reason": rec.get("finish_reason", "stop")}
                            ],
                            "usage": {"completion_tokens": rec.get("tokens", 0)},
                        }
                        self._send(200, json.dumps(resp_obj, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(404, b'{"error":"not_found"}')
            except Exception as exc:
                if self.path == "/api/chat_stream":
                    try:
                        self.wfile.write(f"data: {json.dumps({'type':'error','error':str(exc)})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except Exception:
                        pass
                else:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        agent.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ANM-v8.2 Pure Universal Streaming & OpenAI Server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--ctx", type=str, default="32k", choices=("8k", "16k", "32k"))
    args = ap.parse_args()
    serve_v8(port=args.port, initial_model=args.model, ctx_mode=args.ctx)
