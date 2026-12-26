"""Live interactive test server & minimal monochrome Web UI for ANM-v5/v6.

Starts a single local HTTP server (Python stdlib only, zero extra dependencies) on 127.0.0.1:8765:
- Clean monochrome chat UI so the user can send live messages directly and watch real tok/s, latency & VRAM.
- Strict mutual-exclusion lane switching (frees 100% of VRAM before loading another model):
    * `7b_turbo`  : Qwen2.5-7B + 3 STaR LoRAs + ngram/Coder-0.5B (~111 tok/s, ~5.26 GB VRAM) [default]
    * `4b_dflash` : Qwen3.5-4B (Gated DeltaNet) + DFlash2 (~175 tok/s, ~4.35 GB VRAM)
    * `9b_dflash` : Qwen3.5-9B (Gated DeltaNet) + DFlash2 (~166 tok/s, ~6.60 GB VRAM)
    * `30b_moe`   : Qwen3-30B-A3B + Dynamic MoE Hot-Cache (~40-59 tok/s, ~4.80-6.48 GB VRAM)
- Appends full per-message telemetry to `results/live_telemetry.jsonl` for live inspection.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from anm.cema_runtime import CemaOrchestrator
from anm.engine import Domain, PersistentMemory
from anm.graph_memory import GraphMemory
from anm.llm_backend import LlamaServerBackend, query_vram_used_mib
from experiments.phase2_agent import SHARED_CORE_PREFIX

HTML_UI = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ANM Live — Prueba en Vivo</title>
<style>
  :root { --bg:#fafafa; --fg:#0f0f0f; --muted:#666; --line:#e4e4e4; --card:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); display:flex; flex-direction:column; height:100vh; }
  header { padding:16px 24px; border-bottom:1px solid var(--line); background:var(--card); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
  .brand { font-weight:700; letter-spacing:-0.02em; font-size:17px; }
  .brand span { font-weight:400; color:var(--muted); margin-left:8px; font-size:13px; }
  .controls { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  select, button { font:inherit; font-size:13px; border:1px solid #111; background:#fff; color:#111; padding:6px 12px; border-radius:6px; cursor:pointer; }
  button.primary { background:#111; color:#fff; }
  button:disabled { opacity:.45; cursor:wait; }
  .stats { font-family:ui-monospace,Consolas,monospace; font-size:12px; color:var(--muted); padding:8px 24px; border-bottom:1px solid var(--line); background:#f3f3f3; display:flex; gap:18px; flex-wrap:wrap; }
  .stats b { color:var(--fg); }
  main { flex:1; overflow-y:auto; padding:24px; max-width:860px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:16px; }
  .msg { padding:14px 18px; border-radius:10px; border:1px solid var(--line); background:var(--card); max-width:92%; white-space:pre-wrap; }
  .msg.user { align-self:flex-end; background:#111; color:#fff; border-color:#111; }
  .msg.bot { align-self:flex-start; width:100%; }
  .meta { margin-top:10px; padding-top:8px; border-top:1px solid var(--line); font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; }
  details { margin-top:8px; font-size:12px; color:var(--muted); }
  pre { margin:6px 0 0; padding:10px; background:#f5f5f5; border:1px solid var(--line); border-radius:6px; overflow-x:auto; color:#111; font-size:12px; }
  footer { padding:14px 24px; border-top:1px solid var(--line); background:var(--card); }
  form { max-width:860px; margin:0 auto; display:flex; gap:10px; }
  input[type=text] { flex:1; font:inherit; padding:11px 14px; border:1px solid #ccc; border-radius:8px; outline:none; }
  input[type=text]:focus { border-color:#111; }
</style>
</head>
<body>
<header>
  <div class="brand">ANM Live<span>RTX 4060 8 GB · Prueba Real</span></div>
  <div class="controls">
    <select id="lane">
      <option value="7b_turbo">7B + 3 LoRAs Turbo (~111 tok/s · 5.2 GB)</option>
      <option value="4b_dflash">Qwen3.5-4B + DFlash2 (~175 tok/s · 4.3 GB)</option>
      <option value="9b_dflash">Qwen3.5-9B + DFlash2 (~166 tok/s · 6.6 GB)</option>
      <option value="30b_moe">Qwen3-30B-A3B MoE Hot-Cache (~40-59 tok/s)</option>
    </select>
    <button id="switchBtn" type="button">Cambiar carril</button>
  </div>
</header>
<div class="stats" id="stats">Conectando...</div>
<main id="chat"></main>
<footer>
  <form id="f">
    <input id="q" type="text" placeholder="Escribe un mensaje, problema técnico o pregunta normal..." autocomplete="off" />
    <button id="sendBtn" class="primary" type="submit">Enviar</button>
  </form>
</footer>
<script>
const chat = document.getElementById('chat');
const stats = document.getElementById('stats');
const laneSel = document.getElementById('lane');
const qIn = document.getElementById('q');
const sendBtn = document.getElementById('sendBtn');
const switchBtn = document.getElementById('switchBtn');

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    if (!r.ok || s.error) { stats.textContent = 'Error de estado: ' + (s.error || r.status); return; }
    laneSel.value = s.lane;
    stats.innerHTML = `Carril: <b>${s.lane}</b> · VRAM: <b>${s.vram_mib} / 8188 MiB</b> (${s.free_vram_mib} MiB libres) · Arranque: <b>${s.startup_ms} ms</b> · LoRAs: <b>${s.loras.join(', ') || 'ninguno'}</b> · Grafo: <b>${s.graph.nodes}n/${s.graph.edges}e</b>`;
  } catch (err) {
    stats.textContent = 'No se pudo conectar con /api/status: ' + err;
  }
}

function addMsg(cls, text, metaHtml='', code='') {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  if (metaHtml) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.innerHTML = metaHtml;
    d.appendChild(m);
  }
  if (code) {
    const det = document.createElement('details');
    det.innerHTML = '<summary>Ver código verificado por el oráculo</summary><pre></pre>';
    det.querySelector('pre').textContent = code;
    d.appendChild(det);
  }
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

switchBtn.onclick = async () => {
  switchBtn.disabled = sendBtn.disabled = true;
  stats.textContent = 'Cambiando carril (liberando VRAM primero)...';
  try {
    const r = await fetch('/api/switch', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({lane: laneSel.value}) });
    const d = await r.json();
    if (d.error) addMsg('bot', 'Error: ' + d.error);
    await refreshStatus();
  } finally { switchBtn.disabled = sendBtn.disabled = false; }
};

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const q = qIn.value.trim();
  if (!q) return;
  qIn.value = '';
  addMsg('user', q);
  const pending = addMsg('bot', 'Pensando...');
  sendBtn.disabled = switchBtn.disabled = true;
  try {
    const r = await fetch('/api/chat', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({prompt: q}) });
    const d = await r.json();
    pending.remove();
    if (!r.ok || d.error) { addMsg('bot', 'Error: ' + (d.error || r.status)); return; }
    const meta = `<span><b>${d.decode_tps} tok/s</b></span><span>Tiempo: <b>${d.wall_ms} ms</b></span><span>Dominio: <b>${d.domain}</b> (${d.route_ms} ms)</span><span>Tokens: <b>${d.tokens}</b></span><span>VRAM: <b>${d.vram_mib} MiB</b></span>` + (d.mean_logprob !== null && d.mean_logprob !== undefined ? `<span>mean_lp: <b>${d.mean_logprob}</b></span>` : '');
    addMsg('bot', d.answer, meta, d.code || '');
    await refreshStatus();
  } catch (err) {
    pending.remove();
    addMsg('bot', 'Error de conexión: ' + err);
  } finally { sendBtn.disabled = switchBtn.disabled = false; qIn.focus(); }
};
refreshStatus();
</script>
</body>
</html>
"""


class ANMLiveEngine:
    """Thread-safe single-resident-model live controller with JSONL telemetry."""

    def __init__(self, root: Path, initial_lane: str = "7b_turbo") -> None:
        self.root = root
        self.server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
        self.telemetry_path = root / "results" / "live_telemetry.jsonl"
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self.mem = PersistentMemory(root / "results" / "anm_live_memory.sqlite")
        self.gmem = GraphMemory(root / "results" / "anm_graph_memory.sqlite")
        self.lock = threading.Lock()
        self.lane: str = ""
        self.llm: Optional[LlamaServerBackend] = None
        self.orch: Optional[CemaOrchestrator] = None
        self.lora_map: dict[Domain, int] = {}
        self.load_lane(initial_lane)

    def _discover_loras(self) -> tuple[list[Path], dict[Domain, int]]:
        ld = self.root / "models" / "loras"
        cands: list[tuple[Domain, Path]] = [
            ("systems", ld / "anm_roofline_star_r16.gguf"),
            ("code", ld / "anm_code_star_r8.gguf"),
            ("data", ld / "anm_data_star_r8.gguf"),
        ]
        paths: list[Path] = []
        mp: dict[Domain, int] = {}
        for dom, p in cands:
            if p.exists():
                mp[dom] = len(paths)
                paths.append(p)
        return paths, mp

    def load_lane(self, lane: str) -> dict[str, Any]:
        with self.lock:
            if self.llm is not None:
                self.llm.stop()
                self.llm = None
                self.orch = None
                self.lora_map = {}

            enable_thinking: Optional[bool] = None
            if lane == "7b_turbo":
                loras, lmap = self._discover_loras()
                draft = self.root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
                kw: dict[str, Any] = {
                    "lora_paths": loras,
                    "lora_init_without_apply": True,
                    "spec_type": "ngram-cache,draft-simple" if draft.exists() else "ngram-cache",
                    "lookup_cache_dynamic": self.root / "results" / "anm_ngram_lookup.bin",
                }
                if draft.exists():
                    kw.update({"draft_model_path": draft, "draft_n_max": 10, "draft_ngl": 99, "draft_p_min": 0.4})
                llm = LlamaServerBackend(self.server_bin, self.root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf", **kw)
                self.lora_map = lmap
            elif lane == "4b_dflash":
                llm = LlamaServerBackend(
                    self.server_bin,
                    self.root / "models" / "qwen35" / "Qwen3.5-4B-Q4_K_M.gguf",
                    spec_type="draft-dflash2",
                    draft_model_path=self.root / "models" / "qwen35" / "qwen3.5-4b-dflash2-Q4_K_M.gguf",
                    draft_n_max=16,
                    draft_ngl=99,
                )
                enable_thinking = False
            elif lane == "9b_dflash":
                llm = LlamaServerBackend(
                    self.server_bin,
                    self.root / "models" / "qwen35" / "Qwen3.5-9B-IQ4_XS.gguf",
                    spec_type="draft-dflash2",
                    draft_model_path=self.root / "models" / "qwen35" / "qwen3.5-9b-dflash2-Q4_K_M.gguf",
                    draft_n_max=16,
                    draft_ngl=99,
                )
                enable_thinking = False
            elif lane == "30b_moe":
                llm = LlamaServerBackend(
                    self.server_bin,
                    self.root / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf",
                    ctx_size=3072,
                    cpu_moe=True,
                    moe_cache_mib=3200,
                    moe_cache_cpu_share=0.4,
                )
            else:
                raise ValueError(f"Unknown lane: {lane}")

            llm.start()
            self.llm = llm
            self.lane = lane
            self.orch = CemaOrchestrator(
                fast_llm=llm,
                memory=self.mem,
                deep_llm=None,
                max_repairs=2,
                lora_domain_ids=self.lora_map,
                graph_memory=self.gmem,
                use_logprob_gate=True,
                enable_thinking=enable_thinking,
            )
            return self._status_unlocked()

    def _status_unlocked(self) -> dict[str, Any]:
        vram = query_vram_used_mib() or (self.llm.vram_used_mib if self.llm else 0) or 0
        return {
            "lane": self.lane,
            "vram_mib": vram,
            "free_vram_mib": max(0, 8188 - vram),
            "startup_ms": round(self.llm.startup_ms, 1) if self.llm else 0.0,
            "loras": list(self.lora_map.keys()),
            "graph": self.gmem.stats(),
        }

    def status(self) -> dict[str, Any]:
        with self.lock:
            return self._status_unlocked()

    def ask(self, prompt: str) -> dict[str, Any]:
        with self.lock:
            assert self.llm is not None and self.orch is not None
            t0 = time.perf_counter()
            recalled = self.gmem.multi_hop_retrieve(prompt, top_k=2)
            dom, route_ms = self.orch.router.route(prompt)

            if dom == "general":
                if self.lora_map:
                    self.llm.set_lora_adapters([{"id": i, "scale": 0.0} for i in sorted(self.lora_map.values())])
                hint = (
                    "\nRelevant graph memory:\n" + "\n".join(f"- {r['summary']}" for r in recalled)
                    if recalled
                    else ""
                )
                res = self.llm.chat_complete(
                    messages=[
                        {"role": "system", "content": SHARED_CORE_PREFIX + " Responde claro y directo en el idioma del usuario." + hint},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=512,
                    temperature=0.2,
                    cache_prompt=True,
                    logprobs=True,
                    enable_thinking=self.orch.enable_thinking,
                )
                rec = {
                    "ts": round(time.time(), 2),
                    "lane": self.lane,
                    "domain": "general",
                    "route_ms": round(route_ms, 2),
                    "prompt": prompt,
                    "answer": res.text.strip(),
                    "code": "",
                    "tokens": res.predicted_tokens,
                    "decode_tps": round(res.decode_tps, 2),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "mean_logprob": res.mean_logprob,
                    "min_logprob": res.min_logprob,
                    "draft_n": res.draft_n,
                    "draft_acc": res.draft_n_accepted,
                    "vram_mib": query_vram_used_mib(),
                }
            else:
                tr = self.orch.solve("live", prompt, force_audit=False, allow_deep_escalation=False)
                if tr.final_answer and tr.winning_code:
                    self.gmem.record_experience(
                        exp_id=f"live_{tr.routed_domain}_{abs(hash(prompt)) % 100000}",
                        domain=tr.routed_domain,
                        prompt=prompt,
                        verified_code=tr.winning_code,
                        answer=tr.final_answer,
                        adapter_used=tr.routed_domain if tr.routed_domain in self.lora_map else self.lane,
                    )
                rec = {
                    "ts": round(time.time(), 2),
                    "lane": self.lane,
                    "domain": tr.routed_domain,
                    "route_ms": tr.route_ms,
                    "prompt": prompt,
                    "answer": tr.final_answer,
                    "code": tr.winning_code,
                    "tokens": tr.total_predicted_tokens,
                    "decode_tps": tr.avg_decode_tps,
                    "wall_ms": tr.total_wall_ms,
                    "mean_logprob": tr.mean_logprob,
                    "min_logprob": tr.min_logprob,
                    "audited": tr.audited,
                    "agreed": tr.dual_agreed,
                    "vram_mib": query_vram_used_mib(),
                }

            with open(self.telemetry_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

    def close(self) -> None:
        with self.lock:
            if self.llm is not None:
                self.llm.stop()
                self.llm = None
        self.gmem.close()
        self.mem.close()


def serve(port: int = 8765, initial_lane: str = "7b_turbo") -> None:
    root = Path(__file__).resolve().parent.parent
    engine = ANMLiveEngine(root, initial_lane=initial_lane)
    st = engine.status()
    print(f"[ANM Live] READY http://127.0.0.1:{port} | {json.dumps(st)}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            try:
                if self.path in ("/", "/index.html"):
                    self._send(200, HTML_UI.encode("utf-8"), "text/html; charset=utf-8")
                elif self.path == "/api/status":
                    self._send(200, json.dumps(engine.status()).encode("utf-8"))
                else:
                    self._send(404, b'{"error":"not_found"}')
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
                if self.path == "/api/chat":
                    out = engine.ask(str(data.get("prompt", "")).strip())
                    self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"))
                elif self.path == "/api/switch":
                    out = engine.load_lane(str(data.get("lane", "7b_turbo")))
                    self._send(200, json.dumps(out).encode("utf-8"))
                else:
                    self._send(404, b'{"error":"not_found"}')
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ANM Live Interactive Test Server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lane", type=str, default="7b_turbo", choices=["7b_turbo", "4b_dflash", "9b_dflash", "30b_moe"])
    args = ap.parse_args()
    serve(port=args.port, initial_lane=args.lane)
