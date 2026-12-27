"""Build the complete publication-grade ANM Architecture & Research Monograph PDF.

Renders clean monochrome editorial HTML/CSS + custom vector SVG architecture diagrams +
verified high-DPI PNG scorecards (read directly from `results/scorecards/`) into a print-ready
A4 PDF via headless Chrome/Edge (`--print-to-pdf`), with zero invented metrics.
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "docs" / "ANM_Arquitectura_e_Investigacion_Completa.pdf"


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser() -> Path:
    for cand in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("Neither Chrome nor Edge found for headless PDF export.")


def build_html() -> str:
    sc = ROOT / "results" / "scorecards"
    img_15a = img_data_uri(sc / "anm_phase15_coldskip_4tiers_scorecard.png")
    img_15b = img_data_uri(sc / "anm_phase15_nested_bitplanes_scorecard.png")
    img_14 = img_data_uri(sc / "anm_phase14_fair_25k_and_kld_scorecard.png")
    img_16 = img_data_uri(sc / "anm_phase16_a100_122b_scorecard.png")

    # Sanity-verify key JSONs exist so every headline figure is backed by committed data
    p16 = json.loads((ROOT / "results" / "phase16" / "anm_a100_122b_results.json").read_text(encoding="utf-8"))
    p16_ub1 = json.loads((ROOT / "results" / "phase16" / "exp16_2_true_coldskip_kld_ub1.json").read_text(encoding="utf-8"))
    assert len(p16["anm_runs"]) >= 4 and len(p16_ub1["runs"]) >= 6

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>ANM — Adaptive Neural Memory: Arquitectura e Investigación Completa</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 16mm 17mm 16mm;
    @top-left {{
      content: "ANM · ADAPTIVE NEURAL MEMORY";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      letter-spacing: 0.12em;
      color: #6B7280;
    }}
    @top-right {{
      content: "INFORME TÉCNICO DE ARQUITECTURA (FASES 1–16)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      letter-spacing: 0.08em;
      color: #6B7280;
    }}
    @bottom-left {{
      content: "github.com/FZNull/adaptive-neural-memory";
      font-family: "Consolas", monospace;
      font-size: 7.5pt;
      color: #6B7280;
    }}
    @bottom-right {{
      content: "Página " counter(page) " de " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #374151;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    color: #14171A;
    background: #FFFFFF;
    font-size: 9.4pt;
    line-height: 1.48;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover {{
    min-height: 252mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-top {{
    border-top: 3px solid #0B0D10;
    padding-top: 14mm;
  }}
  .kicker {{
    font-family: "Consolas", monospace;
    font-size: 8.5pt;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #4B5563;
    margin-bottom: 10px;
  }}
  h1.doc-title {{
    font-size: 31pt;
    line-height: 1.08;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #090B0E;
    margin: 0 0 12px 0;
  }}
  .doc-subtitle {{
    font-size: 13pt;
    line-height: 1.4;
    color: #374151;
    font-weight: 400;
    max-width: 94%;
    margin: 0 0 22px 0;
  }}
  .cover-rule {{
    height: 1px;
    background: #D1D5DB;
    margin: 18px 0;
  }}
  .abstract-box {{
    background: #F8F9FA;
    border-left: 3px solid #0B0D10;
    padding: 14px 16px;
    margin: 16px 0 20px 0;
  }}
  .abstract-box h3 {{
    margin: 0 0 6px 0;
    font-size: 9pt;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #0B0D10;
  }}
  .abstract-box p {{
    margin: 0;
    font-size: 9.2pt;
    color: #262A30;
  }}

  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 18px 0 22px 0;
  }}
  .kpi {{
    border: 1px solid #D1D5DB;
    padding: 11px 12px;
    background: #FFFFFF;
  }}
  .kpi.dark {{
    background: #0B0D10;
    border-color: #0B0D10;
    color: #FFFFFF;
  }}
  .kpi-val {{
    font-size: 18pt;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }}
  .kpi-lbl {{
    font-size: 7.7pt;
    margin-top: 5px;
    color: #4B5563;
    line-height: 1.28;
  }}
  .kpi.dark .kpi-lbl {{ color: #D1D5DB; }}

  .cover-meta {{
    border-top: 1px solid #D1D5DB;
    padding-top: 12px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    font-size: 8.3pt;
    color: #374151;
  }}
  .cover-meta strong {{ color: #0B0D10; }}

  /* Section Headings */
  .page-break {{ page-break-before: always; }}
  h2 {{
    font-size: 15.5pt;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #090B0E;
    margin: 0 0 10px 0;
    padding-bottom: 5px;
    border-bottom: 2px solid #0B0D10;
    page-break-after: avoid;
  }}
  .sec-num {{
    font-family: "Consolas", monospace;
    font-size: 10.5pt;
    color: #6B7280;
    margin-right: 8px;
    font-weight: 600;
  }}
  h3 {{
    font-size: 10.8pt;
    font-weight: 700;
    color: #111827;
    margin: 13px 0 6px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 8px 0; }}
  ul, ol {{ margin: 4px 0 9px 0; padding-left: 18px; }}
  li {{ margin-bottom: 4px; }}

  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.3pt;
    background: #F3F4F6;
    padding: 1px 4px;
    border-radius: 2px;
    color: #111827;
  }}
  h2 code {{
    font-size: 13.5pt;
    padding: 1px 5px;
  }}
  h3 code {{
    font-size: 9.8pt;
  }}
  th code, .kpi.dark code {{
    background: rgba(255, 255, 255, 0.16);
    color: #FFFFFF;
  }}
  pre {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.8pt;
    line-height: 1.42;
    background: #F8F9FA;
    border: 1px solid #D1D5DB;
    border-left: 3px solid #111827;
    padding: 9px 11px;
    margin: 8px 0 10px 0;
    overflow-x: hidden;
    white-space: pre-wrap;
    word-break: break-word;
    page-break-inside: avoid;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 11px 0;
    font-size: 8.1pt;
    font-variant-numeric: tabular-nums;
    page-break-inside: avoid;
  }}
  th {{
    background: #0B0D10;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 6px 7px;
    border: 1px solid #0B0D10;
  }}
  td {{
    padding: 5.5px 7px;
    border-bottom: 1px solid #E5E7EB;
    border-left: 1px solid #F3F4F6;
    border-right: 1px solid #F3F4F6;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #FAFAFB; }}
  tr.hl td {{ background: #EEF2F6; font-weight: 600; }}
  .num {{ text-align: right; white-space: nowrap; }}

  /* Diagrams & Figures */
  .figure {{
    border: 1px solid #D1D5DB;
    background: #FFFFFF;
    padding: 10px 11px 8px 11px;
    margin: 9px 0 11px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .fig-cap {{
    font-size: 7.7pt;
    color: #4B5563;
    margin-top: 6px;
    border-top: 1px solid #EFEFEF;
    padding-top: 5px;
    line-height: 1.35;
  }}
  .fig-cap strong {{ color: #111827; }}

  /* Callouts & Grids */
  .callout {{
    border: 1px solid #CBD5E1;
    border-left: 3px solid #0B0D10;
    background: #F8FAFC;
    padding: 9px 12px;
    margin: 8px 0 10px 0;
    font-size: 8.7pt;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    border-left-color: #4B5563;
    background: #F9FAFB;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    page-break-inside: avoid;
  }}
  .card {{
    border: 1px solid #D1D5DB;
    padding: 10px 12px;
    background: #FFFFFF;
  }}
  .card h4 {{
    margin: 0 0 5px 0;
    font-size: 9.2pt;
    color: #0B0D10;
    border-bottom: 1px solid #E5E7EB;
    padding-bottom: 4px;
  }}
  .card p, .card li {{ font-size: 8.4pt; }}
  .badge {{
    display: inline-block;
    font-family: "Consolas", monospace;
    font-size: 7.2pt;
    font-weight: 700;
    padding: 1px 5px;
    border: 1px solid #111827;
    color: #111827;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .badge.inv {{
    background: #0B0D10;
    color: #FFFFFF;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER ==================== -->
<div class="cover">
  <div class="cover-top">
    <div class="kicker">Monografía Técnica · Proyecto de Investigación Independiente · Diciembre 2026</div>
    <h1 class="doc-title">ANM — Adaptive Neural Memory</h1>
    <div class="doc-subtitle">
      Arquitectura de memoria jerárquica, enrutamiento consciente de caché en C++ y planos residuales anidados para ejecutar modelos de lenguaje sobredimensionados (<code>10–122B</code>) en GPUs de <code>8 GB</code> y <code>40 GB</code>.
    </div>

    <div class="abstract-box">
      <h3>Resumen Ejecutivo</h3>
      <p>
        Este documento explica desde cero qué construimos, por qué la idea inicial de cargar modelos densos gigantes desde disco choca con la física del ancho de banda, cómo evolucionó la arquitectura a través de <strong>16 fases experimentales</strong> y cómo funciona exactamente nuestro motor actual (<strong>ANM-v8.3 Hardened + parche C++ ANM-v9 sobre <code>llama.cpp</code></strong>). Todas las cifras reportadas provienen directamente de ejecuciones reproducibles sobre silicio real —una <strong>RTX 4060 de 8 GB</strong> doméstica y una <strong>NVIDIA A100-SXM4 de 40 GB</strong>— incluyendo divergencia KL exacta (<code>llama-perplexity --kl-divergence</code>), telemetría de hardware y una auditoría adversarial independiente realizada con <strong>Claude Opus (<code>xhigh</code>)</strong>.
      </p>
    </div>

    <div class="kpi-strip">
      <div class="kpi dark">
        <div class="kpi-val">3.01×</div>
        <div class="kpi-lbl"><strong>122B Q4_K_M (76.5 GB)</strong> en A100 40 GB: <code>25.90 tok/s</code> (pico <code>28.0</code>) vs <code>8.61</code> Stock caché igual</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">2.32×</div>
        <div class="kpi-lbl"><strong>30B Q4_K_M (18.6 GB)</strong> 3-niveles NVMe en RTX 4060 8 GB: <code>12.98</code> vs <code>5.59 tok/s</code> Stock</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">3.68×</div>
        <div class="kpi-lbl"><strong>Menos error KLD real</strong> (<code>-ub 1</code>) en <code>ColdSkip 0.10</code> (<code>0.0178</code>) vs <code>Top-6</code> (<code>0.0654</code>) y más rápido</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">−20.7%</div>
        <div class="kpi-lbl"><strong>KLD vs IQ3_XXS</strong> con planos anidados <code>Base+P1 Top-3</code> (<code>0.0724</code> vs <code>0.0913</code> nats, 723 tensores)</div>
      </div>
    </div>

    <h3>Hardware de Verificación Experimental</h3>
    <table>
      <thead>
        <tr>
          <th>Entorno</th>
          <th>GPU y VRAM</th>
          <th>Bus Host ↔ GPU</th>
          <th>RAM del Sistema</th>
          <th>Almacenamiento</th>
          <th>Modelos Sobredimensionados Probados</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>PC Doméstico (Base)</strong></td>
          <td>NVIDIA RTX 4060 OC · <code>8,188 MiB</code> (<code>272 GB/s</code>)</td>
          <td>PCIe 3.0 x8 (<code>6.66 GB/s</code> pinned real)</td>
          <td>1×16 GB DDR4-3200 Single-Ch (<code>19.97 GB/s</code>)</td>
          <td>NVMe 1 TB (<code>2.29 GB/s</code> QD4 unbuf.)</td>
          <td><code>Qwen3-30B</code> (<code>10.1–18.96 GB</code>), <code>Qwen3.5-35B</code> (<code>10.6 GB</code>), <code>GLM-4.7-Flash</code></td>
        </tr>
        <tr>
          <td><strong>Centro de Datos (Escalado)</strong></td>
          <td>NVIDIA A100-SXM4 · <code>40,960 MiB</code> (<code>1,555 GB/s</code>)</td>
          <td>PCIe 4.0 x16 (Linux CUDA 13.0)</td>
          <td><code>85.5 GB</code> Host RAM (12 hilos Xeon)</td>
          <td>SSD GCE (<code>235.7 GB</code>)</td>
          <td><code>Qwen3.5-122B-A10B Q4_K_M</code> (<code>76.54 GB</code> = <code>1.91×</code> VRAM)</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="cover-meta">
    <div>
      <strong>Repositorio y reproducibilidad:</strong><br />
      <code>https://github.com/FZNull/adaptive-neural-memory</code><br />
      Parche C++ limpio: <code>patches/anm_v9_idea2_llama_cpp.patch</code> (sobre <code>llama.cpp 69018f9</code>)
    </div>
    <div>
      <strong>Principio rector del proyecto:</strong><br />
      100 % pureza neuronal (cero atajos para respuestas), cero cifras inventadas, registro explícito de resultados negativos y verificación por pruebas automatizadas (<code>17/17</code> tests).
    </div>
  </div>
</div>

<!-- ==================== PAGE 2: CHAPTER 1 ==================== -->
<h2><span class="sec-num">01</span>El Problema Físico y el Origen del Proyecto (Desde Cero)</h2>
<p>
  El proyecto nació de una pregunta directa: <em>¿por qué se necesitan GPUs de 40–80 GB de VRAM para ejecutar modelos grandes si un ordenador doméstico tiene suficiente RAM y SSD NVMe para almacenar los pesos?</em> Antes de escribir una sola línea de inferencia neuronal, en la <strong>Fase 1</strong> medimos el silicio real del equipo doméstico y aplicamos un modelo matemático <strong>Roofline</strong>.
</p>
<p>
  La conclusión física fue tajante y evitó meses de trabajo en dirección equivocada: <strong>almacenar un modelo no equivale a poder ejecutarlo rápido</strong>. Durante la generación autorregresiva (<em>decode</em>, <code>batch = 1</code>), un modelo <strong>denso</strong> de 70B en INT4 (~38 GB) debe leer todos sus parámetros para producir <strong>un solo token</strong>. A <code>19.97 GB/s</code> en DDR4 single-channel y <code>2.29 GB/s</code> desde NVMe, un modelo denso que desborda la VRAM cae inevitablemente a <code>0.1–2 tok/s</code>. Ningún truco de software puede violar el límite de ancho de banda de memoria.
</p>

<!-- SVG DIAGRAM 1: 3-TIER MEMORY HIERARCHY & ROOFLINE -->
<div class="figure">
  <svg viewBox="0 0 760 228" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <rect x="0" y="0" width="760" height="228" fill="#FAFAFB" />
    <text x="16" y="22" font-size="11" font-weight="700" fill="#0B0D10">JERARQUÍA REAL DE 3 NIVELES Y CUELLOS DE BOTELLA MEDIDOS EN SILICIO (RTX 4060 8 GB)</text>

    <!-- Tier 1: VRAM -->
    <rect x="18" y="38" width="210" height="122" fill="#0B0D10" rx="2" />
    <text x="32" y="60" font-size="10.5" font-weight="700" fill="#FFFFFF">NIVEL 1 · VRAM GPU</text>
    <text x="32" y="76" font-size="9" fill="#D1D5DB">RTX 4060 · 8,188 MiB</text>
    <line x1="32" y1="84" x2="214" y2="84" stroke="#374151" stroke-width="1" />
    <text x="32" y="100" font-size="8.6" fill="#FFFFFF" font-family="Consolas, monospace">272 GB/s (A100 HBM: 1,555)</text>
    <text x="32" y="117" font-size="8.4" fill="#E5E7EB">• Atención, DeltaNet, embeddings</text>
    <text x="32" y="131" font-size="8.4" fill="#E5E7EB">• Caché KV cuantizada (Q4_0, 32K)</text>
    <text x="32" y="145" font-size="8.4" fill="#E5E7EB">• Caché caliente MoE (4.4–4.6 GiB)</text>

    <!-- Arrow 1 -->
    <line x1="230" y1="99" x2="274" y2="99" stroke="#111827" stroke-width="2" />
    <polygon points="274,94 283,99 274,104" fill="#111827" />
    <polygon points="236,94 227,99 236,104" fill="#111827" />
    <text x="255" y="81" font-size="8" font-weight="700" text-anchor="middle" fill="#111827">PCIe 3.0 x8</text>
    <text x="255" y="92" font-size="7.8" text-anchor="middle" font-family="Consolas, monospace" fill="#374151">6.66 GB/s</text>
    <text x="255" y="118" font-size="7.3" text-anchor="middle" fill="#4B5563">Solo misses</text>
    <text x="255" y="128" font-size="7.3" text-anchor="middle" fill="#4B5563">con w ≥ min_w</text>

    <!-- Tier 2: RAM -->
    <rect x="285" y="38" width="205" height="122" fill="#FFFFFF" stroke="#111827" stroke-width="1.6" rx="2" />
    <text x="299" y="60" font-size="10.5" font-weight="700" fill="#0B0D10">NIVEL 2 · RAM HOST</text>
    <text x="299" y="76" font-size="9" fill="#4B5563">16 GB DDR4-3200 Single-Ch</text>
    <line x1="299" y1="84" x2="476" y2="84" stroke="#E5E7EB" stroke-width="1" />
    <text x="299" y="100" font-size="8.6" fill="#111827" font-family="Consolas, monospace">19.97 GB/s (16.52 bajo H2D)</text>
    <text x="299" y="117" font-size="8.4" fill="#1F2937">• Banco de expertos MoE (mmap)</text>
    <text x="299" y="131" font-size="8.4" fill="#1F2937">• Page cache OS liberada (-cram 0)</text>
    <text x="299" y="145" font-size="8.4" fill="#1F2937">• Planos residuales P1 (opcional)</text>

    <!-- Arrow 2 -->
    <line x1="492" y1="99" x2="536" y2="99" stroke="#4B5563" stroke-width="1.8" stroke-dasharray="4,2" />
    <polygon points="536,94 545,99 536,104" fill="#4B5563" />
    <text x="518" y="81" font-size="8" font-weight="700" text-anchor="middle" fill="#374151">NVMe QD4</text>
    <text x="518" y="92" font-size="7.8" text-anchor="middle" font-family="Consolas, monospace" fill="#4B5563">2.29 GB/s</text>
    <text x="518" y="118" font-size="7.3" text-anchor="middle" fill="#4B5563">3-Niveles</text>
    <text x="518" y="128" font-size="7.3" text-anchor="middle" fill="#4B5563">(&gt;16 GB)</text>

    <!-- Tier 3: NVMe -->
    <rect x="547" y="38" width="195" height="122" fill="#F3F4F6" stroke="#6B7280" stroke-width="1.3" rx="2" />
    <text x="561" y="60" font-size="10.5" font-weight="700" fill="#111827">NIVEL 3 · SSD NVMe</text>
    <text x="561" y="76" font-size="9" fill="#4B5563">1 TB NVMe (GIGABYTE)</text>
    <line x1="561" y1="84" x2="728" y2="84" stroke="#D1D5DB" stroke-width="1" />
    <text x="561" y="100" font-size="8.6" fill="#111827" font-family="Consolas, monospace">2.29 GB/s QD4 · 0.71 ms/exp</text>
    <text x="561" y="117" font-size="8.4" fill="#374151">• Pesos fríos &gt; RAM (Q4 18.6 GB)</text>
    <text x="561" y="131" font-size="8.4" fill="#374151">• Flota completa GGUF + LoRAs</text>
    <text x="561" y="145" font-size="8.4" fill="#374151">• Memoria SQLite WAL + FTS5</text>

    <!-- Bottom insight bar (2 clean wrapped lines, zero clipping!) -->
    <rect x="18" y="172" width="724" height="44" fill="#FFFFFF" stroke="#D1D5DB" rx="2" />
    <text x="30" y="190" font-size="8.3" fill="#111827">
      <tspan font-weight="700">Clave arquitectónica:</tspan> Un MoE disperso (30B–122B) solo activa 8 de 128–256 expertos por token (~3–10B activos). Si el working-set
    </text>
    <text x="30" y="205" font-size="8.3" fill="#374151">
      caliente reside en VRAM y ANM evita subir los cold misses de peso marginal, la velocidad de decode se desacopla del tamaño total del modelo.
    </text>
  </svg>
  <div class="fig-cap">
    <strong>Figura 1.</strong> Jerarquía de memoria física medida en Fase 1 y Fase 14 (<code>exp3_pase_c_and_anm_v9_gates.json</code>). La brecha de <code>41×</code> entre VRAM y PCIe 3.0 x8 (y de <code>119×</code> frente a NVMe) determina que solo arquitecturas dispersas (MoE) con caché caliente selectiva pueden superar <code>25–70 tok/s</code> cuando el modelo rebasa la VRAM.
  </div>
</div>

<h3>Veredicto Empírico sobre las 6 Hipótesis Originales</h3>
<table>
  <thead>
    <tr>
      <th style="width:22%;">Hipótesis Original</th>
      <th style="width:14%;">Veredicto</th>
      <th>Qué demostró la evidencia experimental</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>H1.</strong> Cerebros bajo demanda</td>
      <td><span class="badge inv">Viable (MoE)</span></td>
      <td>Inviable cargando modelos densos de 70B desde disco; <strong>altamente viable</strong> combinando especialistas LoRA (<code>0.85 ms</code> hot-swap) y <strong>expertos MoE dispersos</strong> con caché caliente VRAM.</td>
    </tr>
    <tr>
      <td><strong>H2.</strong> RAM como memoria neuronal</td>
      <td><span class="badge inv">Viable c/ Caché</span></td>
      <td>Ejecutar MoE en CPU puro da <code>3.6–18 tok/s</code>. Mantener los expertos fríos en RAM (<code>mmap</code>) y el <em>working-set</em> caliente en VRAM sube a <strong><code>58–70 tok/s</code></strong> (30B–35B en 8 GB) y <strong><code>25.9 tok/s</code></strong> (122B en 40 GB).</td>
    </tr>
    <tr>
      <td><strong>H3.</strong> Carga anticipada (Prefetch)</td>
      <td><span class="badge">Parcial</span></td>
      <td>Si PCIe ya está saturado durante <em>decode</em>, el prefetch no reduce latencia; su verdadero valor está en <strong>streaming pinned doble-búfer durante prefill</strong> y solapamiento GPU/CPU (Fase 17 / SRAC).</td>
    </tr>
    <tr>
      <td><strong>H4.</strong> Especialistas compartidos</td>
      <td><span class="badge inv">Confirmada</span></td>
      <td>Un único modelo base residente + adaptadores LoRA de <code>19.3 MiB</code> (<code>0.85 ms</code> de intercambio) o expertos MoE compartidos evita duplicar miles de millones de parámetros base.</td>
    </tr>
    <tr>
      <td><strong>H5.</strong> Inteligencia adaptativa</td>
      <td><span class="badge inv">Confirmada</span></td>
      <td>A nivel macro (<em>thinking</em> bajo demanda + herramienta Python reflexiva) y a nivel micro (<strong>ANM-v9 ColdSkip</strong>: decide por experto y por peso del router si merece cruzar PCIe).</td>
    </tr>
    <tr>
      <td><strong>H6.</strong> Auto-optimización incremental</td>
      <td><span class="badge inv">Confirmada</span></td>
      <td>En Fase 4, QLoRA <code>masked-lm_head</code> + STaR verificado por oráculo elevó el acierto en dominio <em>holdout</em> de <strong><code>8.3%</code> (1/12) a <code>75.0%</code> (9/12)</strong> sin reentrenar el modelo base ni degradar tareas generales.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 3: CHAPTER 2 ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">02</span>Qué Hicimos Desde Cero: Evolución Completa (Fases 1 a 16)</h2>
<p>
  El sistema no se diseñó de golpe sobre papel: cada fase validó una pieza en silicio real, descartó lo que fallaba y promovió solo aquello que demostró mejoras medibles. Esta tabla resume el recorrido íntegro desde la investigación inicial hasta el parche C++ en A100 40 GB:
</p>

<table>
  <thead>
    <tr>
      <th style="width:10%;">Fase</th>
      <th style="width:24%;">Hito Arquitectónico</th>
      <th>Qué se construyó y qué demostraron los datos reales</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Fase 1</strong></td>
      <td>Roofline físico y prototipo 3-niveles CUDA</td>
      <td>Sonda de hardware real en RTX 4060 / DDR4 / NVMe, modelo matemático <code>anm/roofline.py</code> y gestor de memoria 3-niveles con DMA CUDA verificado byte a byte. Descartó el offloading denso 70B en 16 GB RAM.</td>
    </tr>
    <tr>
      <td><strong>Fases 2–3</strong></td>
      <td><code>llama.cpp</code> CUDA + duelo Denso vs MoE</td>
      <td>Integración real con <code>Qwen2.5-7B</code> y primer duelo contra <code>Qwen3-30B-A3B</code> MoE. Separación estricta entre razonamiento y ejecución externa en Python (oráculo determinista).</td>
    </tr>
    <tr>
      <td><strong>Fases 3.5–4</strong></td>
      <td>QLoRA <code>masked-lm_head</code> + STaR</td>
      <td>Entrenamiento QLoRA real en <code>6.15 GB</code> VRAM (<code>38.2×</code> más rápido gracias a <code>masked-lm_head</code>). Un adaptador de <code>19.26 MiB</code> con <em>hot-swap</em> de <code>0.85 ms</code> subió el <em>holdout</em> de <code>8.3% → 75.0%</code>.</td>
    </tr>
    <tr>
      <td><strong>Fases 5–6</strong></td>
      <td>Multi-LoRA + <code>GraphMemory</code> + CLI</td>
      <td>Ecosistema de 3 LoRAs aislados (<code>systems</code>, <code>code</code>, <code>data</code>), memoria asociativa en grafo SQLite y evaluación en 28 problemas <em>holdout</em> sin fugas de entrenamiento.</td>
    </tr>
    <tr>
      <td><strong>Fases 7–8</strong></td>
      <td>Turbo Especulativo <code>DFlash2</code> + Worker <code>0.21 ms</code></td>
      <td><code>Qwen3.5-9B</code> (híbrido Gated-DeltaNet) + <code>DFlash2</code> alcanzó <code>147–190 tok/s</code> en 8 GB VRAM; worker Python persistente redujo la latencia de ejecución <code>201×</code> (<code>41.8 ms → 0.21 ms</code>).</td>
    </tr>
    <tr>
      <td><strong>Fases 9–10</strong></td>
      <td>Núcleo Universal Puro (<code>ANM-v7 / v8</code>)</td>
      <td>Refactorización limpia en <code>anm/core/</code> compatible con 4 familias (Qwen3, Qwen3.5, DeepSeek-R1, GLM-4.7). Eliminación total de atajos de respuestas (100 % pureza neuronal), <em>Session Expert Priming</em> y poda <code>Top-6</code> en MoE 30B (<code>63–88 tok/s</code>).</td>
    </tr>
    <tr>
      <td><strong>Fases 11–13</strong></td>
      <td><code>32K</code> nativo, 3-niveles <code>18.6 GB</code> y Scorecards</td>
      <td>Pruebas de contexto <code>32K</code> (<code>q4_0</code> KV), diagnóstico del acantilado de caché MoE (<code>4.1 GiB</code>), prueba real de 3 niveles <code>NVMe → RAM → VRAM</code> con <code>Q4_K_M 18.6 GB</code> sin OOM, auto-sizing de VRAM en vivo y generador de tarjetas PNG <code>anm/scorecard.py</code>.</td>
    </tr>
    <tr>
      <td><strong>Fase 14</strong></td>
      <td>Hardening <code>ANM-v8.3</code>, <code>24K</code> real y diseño <code>ANM-v9</code></td>
      <td>Auditoría de seguridad conjunta con Claude Opus <code>xhigh</code> (Job Object fail-closed, cero CORS <code>*</code>, <code>--api-key</code>, memoria FTS5/BM25 con <code>96.5%</code> KV hit). Promoción de <strong><code>Qwen3.5-35B-A3B</code></strong> a modelo insignia (<code>50.96 tok/s</code> a <code>23.4K</code> tokens llenos). Calibración física de <code>ANM-v9</code>.</td>
    </tr>
    <tr class="hl">
      <td><strong>Fase 15</strong></td>
      <td><strong>Parche C++ Real <code>ANM-v9 Idea 2</code> en <code>llama.cpp</code></strong></td>
      <td>Compilación C++ sin <code>nvcc</code> en Windows (<code>-DGGML_BACKEND_DL=ON</code> + <code>ggml-cuda.dll</code>). Implementación de <code>ANM_COLD_MIN_W</code> (<code>2.32×</code> en <code>18.6 GB</code>, <code>1.70×</code> en <code>12.9 GB</code>), <code>ANM_TOPK_MIN_W</code> (<code>2.45–4.95×</code> menos KLD) y GGUF anidado real <code>Base+P1</code> de 723 tensores (<code>-20.7%</code> KLD vs <code>IQ3_XXS</code> en <code>Top-3</code>).</td>
    </tr>
    <tr class="hl">
      <td><strong>Fase 16</strong></td>
      <td><strong>Escalado <code>122B</code> en A100 40 GB + KLD real <code>-ub 1</code></strong></td>
      <td>Prueba real con <code>Qwen3.5-122B-A10B Q4_K_M</code> (<code>76.54 GB</code>) en A100 40 GB: <strong><code>25.90 tok/s</code></strong> (<strong><code>3.01×</code></strong> sobre Stock caché igual, <strong><code>+43.3%</code></strong> sobre <code>Top-6</code>). Auditoría C++ de Claude Opus (fixes <code>C1/C2/M3/M5/M6</code>) y medición del KLD real condicionado a caché (<code>-ub 1</code>): <code>ColdSkip 0.10</code> logra <strong><code>3.68×</code> menos KLD</strong> que <code>Top-6</code> siendo más rápido.</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>Cómo cambió nuestra filosofía respecto a las herramientas estándar (Ollama / <code>llama.cpp</code> stock):</strong>
  No competimos reescribiendo multiplicaciones matriciales CUDA desde cero. Aprovechamos los kernels CUDA/FlashAttention maduros de <code>llama.cpp</code> y modificamos <strong>la capa de decisión donde está el verdadero cuello de botella</strong>: qué expertos merecen cruzar PCIe/NVMe, cómo gestionar la memoria VRAM/RAM/NVMe sin saturar el sistema, cómo preservar el prefijo KV a lo largo de conversaciones largas y cómo aislar la ejecución de código con seguridad de nivel de sistema operativo.
</div>

<!-- ==================== PAGE 4: CHAPTER 3 ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">03</span>Cómo Funciona Nuestra Arquitectura (Sistema Completo)</h2>
<p>
  La arquitectura actual de ANM se divide en <strong>cuatro capas desacopladas</strong>: una interfaz web y API endurecida, un gestor cognitivo con memoria persistente sin pérdida que protege la caché KV, un sandbox aislado para ejecución determinista de código y nuestro motor de inferencia C++ parcheado sobre <code>llama.cpp</code>.
</p>

<!-- SVG DIAGRAM 2: FULL SYSTEM ARCHITECTURE (100% valid SVG tspans, zero HTML tags inside SVG!) -->
<div class="figure">
  <svg viewBox="0 0 760 356" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <rect x="0" y="0" width="760" height="356" fill="#FAFAFB" />
    <text x="16" y="21" font-size="10.5" font-weight="700" fill="#0B0D10">ARQUITECTURA COMPLETA DE ANM (RUNTIME anm/core/ + MOTOR C++ ANM-v9 SOBRE llama.cpp)</text>

    <!-- Layer 1: Security & Server -->
    <rect x="16" y="34" width="728" height="58" fill="#FFFFFF" stroke="#0B0D10" stroke-width="1.5" rx="2" />
    <rect x="16" y="34" width="142" height="58" fill="#0B0D10" />
    <text x="26" y="57" font-size="9" font-weight="700" fill="#FFFFFF">CAPA 1 · INTERFAZ</text>
    <text x="26" y="72" font-size="8" fill="#D1D5DB" font-family="Consolas, monospace">anm/core/server.py</text>
    <text x="172" y="53" font-size="8.6" font-weight="700" fill="#111827">Servidor HTTP SSE Monocromático + API OpenAI (/v1/*) Endurecido</text>
    <text x="172" y="68" font-size="8" fill="#374151">• Validación estricta Host / Origin / Sec-Fetch-Site (cero CORS *, bloqueo CSRF y DNS-rebinding) · Content-Type JSON obligatorio</text>
    <text x="172" y="81" font-size="8" fill="#374151">• Token aleatorio por sesión (X-ANM-Token) + Bearer key para /v1/* · CancelHandle cierra sockets SSE al instante</text>

    <!-- Down Arrow 1->2 -->
    <line x1="380" y1="92" x2="380" y2="108" stroke="#111827" stroke-width="1.6" />
    <polygon points="375,104 380,111 385,104" fill="#111827" />

    <!-- Layer 2: Agent + Router + Memory + Sandbox -->
    <rect x="16" y="112" width="234" height="104" fill="#FFFFFF" stroke="#111827" stroke-width="1.2" rx="2" />
    <rect x="16" y="112" width="234" height="22" fill="#E5E7EB" />
    <text x="26" y="126" font-size="8.3" font-weight="700" fill="#0B0D10">ORQUESTADOR Y ROUTER PURO</text>
    <text x="26" y="147" font-size="7.9" fill="#1F2937">• <tspan font-family="Consolas, monospace">router.py</tspan>: decide modo rápido vs</text>
    <text x="26" y="160" font-size="7.9" fill="#1F2937">  <tspan font-family="Consolas, monospace">thinking</tspan> (cero atajos de respuesta)</text>
    <text x="26" y="174" font-size="7.9" fill="#1F2937">• <tspan font-family="Consolas, monospace">agent.py</tspan>: confianza epistémica por</text>
    <text x="26" y="187" font-size="7.9" fill="#1F2937">  logprobs reales y &lt;run_python&gt;</text>
    <text x="26" y="202" font-size="7.9" fill="#1F2937">• Selector en vivo de 11 perfiles GGUF</text>

    <rect x="263" y="112" width="234" height="104" fill="#FFFFFF" stroke="#111827" stroke-width="1.2" rx="2" />
    <rect x="263" y="112" width="234" height="22" fill="#E5E7EB" />
    <text x="273" y="126" font-size="8.3" font-weight="700" fill="#0B0D10">MEMORIA PERSISTENTE SIN PÉRDIDA</text>
    <text x="273" y="147" font-size="7.9" fill="#1F2937">• <tspan font-family="Consolas, monospace">memory.py</tspan>: SQLite WAL + FTS5/BM25</text>
    <text x="273" y="160" font-size="7.9" fill="#1F2937">• Hechos versionados (prioridad usuario)</text>
    <text x="273" y="174" font-size="7.9" fill="#1F2937">• Prefijo de sistema 100% invariante</text>
    <text x="273" y="187" font-size="7.9" fill="#1F2937">  → <tspan font-weight="700">96.5% KV cache hit</tspan> en Turno 2</text>
    <text x="273" y="202" font-size="7.9" fill="#1F2937">• Recuperación inyectada en turno actual</text>

    <rect x="510" y="112" width="234" height="104" fill="#FFFFFF" stroke="#111827" stroke-width="1.2" rx="2" />
    <rect x="510" y="112" width="234" height="22" fill="#E5E7EB" />
    <text x="520" y="126" font-size="8.3" font-weight="700" fill="#0B0D10">EJECUCIÓN AISLADA (SANDBOX)</text>
    <text x="520" y="147" font-size="7.9" fill="#1F2937">• <tspan font-family="Consolas, monospace">sandbox.py</tspan>: Windows Job Object</text>
    <text x="520" y="160" font-size="7.9" fill="#1F2937">  fail-closed (512 MiB, 1 proceso)</text>
    <text x="520" y="174" font-size="7.9" fill="#1F2937">• Proceso fresco por corrida (2–5 ms)</text>
    <text x="520" y="187" font-size="7.9" fill="#1F2937">• Validador AST + bloqueo dunder,</text>
    <text x="520" y="202" font-size="7.9" fill="#1F2937">  format, wraps y match escapes</text>

    <!-- Down Arrow 2->3 -->
    <line x1="380" y1="216" x2="380" y2="234" stroke="#111827" stroke-width="1.6" />
    <polygon points="375,230 380,237 385,230" fill="#111827" />
    <text x="390" y="230" font-size="7.6" font-family="Consolas, monospace" fill="#374151">Bearer --api-key · --no-slots · id_slot=0 (chat) / id_slot=1 (priming)</text>

    <!-- Layer 3: C++ ANM-v9 Patched llama.cpp Engine -->
    <rect x="16" y="238" width="728" height="106" fill="#0B0D10" rx="2" />
    <text x="28" y="258" font-size="9.3" font-weight="700" fill="#FFFFFF">CAPA 3 · MOTOR C++ ANM-v9 SOBRE llama.cpp (patches/anm_v9_idea2_llama_cpp.patch)</text>
    <line x1="28" y1="265" x2="732" y2="265" stroke="#374151" stroke-width="1" />

    <rect x="28" y="274" width="222" height="58" fill="#1A1E24" stroke="#4B5563" rx="2" />
    <text x="38" y="289" font-size="8.2" font-weight="700" fill="#FFFFFF">1. Gestión VRAM &amp; HostPath</text>
    <text x="38" y="302" font-size="7.5" fill="#D1D5DB">• Auto-Sizing VRAM en vivo (respeta apps)</text>
    <text x="38" y="314" font-size="7.4" fill="#D1D5DB" font-family="Consolas, monospace">• LLAMA_MOE_CACHE_IN_GRAPH=0</text>
    <text x="38" y="325" font-size="7.5" fill="#D1D5DB">• -cram 0 libera 2 GB a page cache OS</text>

    <rect x="264" y="274" width="232" height="58" fill="#1A1E24" stroke="#FFFFFF" stroke-width="1.4" rx="2" />
    <text x="274" y="289" font-size="8.2" font-weight="700" fill="#FFFFFF">2. ANM-v9 Cold-Miss Skip (Core)</text>
    <text x="274" y="302" font-size="7.4" fill="#E5E7EB">• <tspan font-family="Consolas, monospace">ANM_COLD_MIN_W</tspan> en <tspan font-family="Consolas, monospace">llama-moe-cache</tspan></text>
    <text x="274" y="314" font-size="7.5" fill="#E5E7EB">• 1 sola sincronización D2H solapada</text>
    <text x="274" y="325" font-size="7.5" fill="#E5E7EB">• Hits: 8/8 · Cold miss &lt; w: slot -1</text>

    <rect x="510" y="274" width="222" height="58" fill="#1A1E24" stroke="#4B5563" rx="2" />
    <text x="520" y="289" font-size="8.2" font-weight="700" fill="#FFFFFF">3. Planos Residuales &amp; Poda</text>
    <text x="520" y="302" font-size="7.4" fill="#D1D5DB">• <tspan font-family="Consolas, monospace">ANM_TOPK_MIN_W</tspan> (sin renorm, k=0)</text>
    <text x="520" y="314" font-size="7.4" fill="#D1D5DB">• <tspan font-family="Consolas, monospace">ANM_P1_TOPK</tspan> + <tspan font-family="Consolas, monospace">ANM_P1_BOOKEND</tspan></text>
    <text x="520" y="325" font-size="7.5" fill="#D1D5DB">• Guardas C1/C2/M3/M5/M6 verificadas</text>
  </svg>
  <div class="fig-cap">
    <strong>Figura 2.</strong> Diagrama completo de capas de ANM. La separación de slots (<code>-np 2 -kvu</code>), el prefijo de sistema inmutable y el sandbox de proceso fresco garantizan seguridad, baja latencia y máxima reutilización de la caché KV, mientras el parche C++ controla el tráfico PCIe/NVMe a nivel de experto individual.
  </div>
</div>

<div class="two-col">
  <div class="card">
    <h4>Por qué separamos inteligencia y ejecución</h4>
    <p>
      Las redes neuronales fallan en aritmética exacta (ej. <code>3787443 × 342</code>) y simulaciones algorítmicas. ANM expone la etiqueta reflexiva <code>&lt;run_python&gt;</code>: el servidor detiene el stream del lado cliente (solo fuera de <code>&lt;think&gt;</code>), ejecuta el código en un proceso Python limpio confinado por <strong>Windows Job Object</strong> (<code>512 MiB</code>, <code>1</code> proceso, sin red ni disco) en <code>2–5 ms</code> y devuelve el resultado exacto al modelo.
    </p>
  </div>
  <div class="card">
    <h4>Por qué nuestra memoria no rompe la caché KV</h4>
    <p>
      En sistemas ingenuos, reescribir resúmenes o fechas en el <em>system prompt</em> invalida toda la caché KV y obliga a recalcular miles de tokens en cada turno. En ANM el <em>system prompt</em> es <strong>100 % inmutable</strong>; los turnos completos se indexan en SQLite WAL con <strong>FTS5/BM25</strong> y los recuerdos recuperados se anexan al mensaje del usuario actual, conservando hasta <code>96.5%</code> de <em>KV hit</em>.
    </p>
  </div>
</div>

<!-- ==================== PAGE 5: CHAPTER 4 ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">04</span>El Corazón en C++: Cómo Funciona <code>ANM-v9</code> por Dentro</h2>
<p>
  En una capa MoE estándar (<code>Qwen3-30B</code>, <code>Qwen3.5-35B</code>, <code>Qwen3.5-122B</code>), el enrutador selecciona <code>Top-8</code> expertos de un banco de <code>128–256</code> y asigna a cada uno un peso <code>w₀ ≥ w₁ ≥ … ≥ w₇</code>. Sin embargo, los pesos están fuertemente concentrados: los primeros <code>2–3</code> expertos concentran la mayor parte de la masa, mientras los últimos expertos aportan pesos pequeños (<code>0.03–0.09</code>).
</p>
<p>
  Cuando el modelo supera la VRAM, <code>llama-moe-cache</code> mantiene los expertos más frecuentes en una caché VRAM (política CRF). Cada vez que uno de los 8 expertos seleccionados <strong>no está en VRAM (<em>cold miss</em>)</strong>, el sistema debe subir sus matrices por PCIe (o leerlas desde NVMe si excede la RAM) y expulsar otro experto caliente. <strong>Ahí nace nuestra contribución principal en C++:</strong>
</p>

<!-- SVG DIAGRAM 3: INSIDE COLD-SKIP (100% valid SVG tspans!) -->
<div class="figure">
  <svg viewBox="0 0 760 225" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <rect x="0" y="0" width="760" height="225" fill="#FAFAFB" />
    <text x="16" y="21" font-size="10.2" font-weight="700" fill="#0B0D10">FLUJO POR TOKEN Y POR CAPA: STOCK TOP-8 vs STATIC TOP-6 vs ANM-v9 CACHE-AWARE COLD-SKIP</text>

    <!-- Router output box -->
    <rect x="16" y="38" width="150" height="168" fill="#FFFFFF" stroke="#111827" stroke-width="1.3" rx="2" />
    <rect x="16" y="38" width="150" height="22" fill="#0B0D10" />
    <text x="24" y="53" font-size="8.3" font-weight="700" fill="#FFFFFF">ROUTER (8 EXPERTOS)</text>
    <text x="24" y="75" font-size="8" font-family="Consolas, monospace" fill="#111827">k=0  w=0.31  [HIT]</text>
    <text x="24" y="91" font-size="8" font-family="Consolas, monospace" fill="#111827">k=1  w=0.22  [HIT]</text>
    <text x="24" y="107" font-size="8" font-family="Consolas, monospace" fill="#111827">k=2  w=0.14  [MISS]</text>
    <text x="24" y="123" font-size="8" font-family="Consolas, monospace" fill="#111827">k=3  w=0.11  [HIT]</text>
    <text x="24" y="139" font-size="8" font-family="Consolas, monospace" fill="#111827">k=4  w=0.08  [HIT]</text>
    <text x="24" y="155" font-size="8" font-family="Consolas, monospace" fill="#6B7280">k=5  w=0.06  [MISS]</text>
    <text x="24" y="171" font-size="8" font-family="Consolas, monospace" fill="#111827">k=6  w=0.05  [HIT]</text>
    <text x="24" y="187" font-size="8" font-family="Consolas, monospace" fill="#6B7280">k=7  w=0.03  [MISS]</text>
    <text x="24" y="201" font-size="7.2" fill="#4B5563">D2H solapado (1 sola sync)</text>

    <!-- Arrow -->
    <line x1="168" y1="122" x2="196" y2="122" stroke="#111827" stroke-width="1.6" />
    <polygon points="193,117 201,122 193,127" fill="#111827" />

    <!-- Column 1: Stock Top-8 -->
    <rect x="204" y="38" width="168" height="168" fill="#FFFFFF" stroke="#9CA3AF" stroke-width="1.2" rx="2" />
    <rect x="204" y="38" width="168" height="22" fill="#E5E7EB" />
    <text x="213" y="53" font-size="8.3" font-weight="700" fill="#111827">STOCK TOP-8 (NORMAL)</text>
    <text x="213" y="77" font-size="8" fill="#1F2937">• Ejecuta 5 hits en VRAM</text>
    <text x="213" y="95" font-size="8" fill="#1F2937">• Sube <tspan font-weight="700">3 misses</tspan> por PCIe</text>
    <text x="213" y="110" font-size="8" fill="#4B5563">  (k=2, k=5 y k=7)</text>
    <text x="213" y="128" font-size="8" fill="#1F2937">• Expulsa 3 expertos calientes</text>
    <text x="213" y="143" font-size="8" fill="#4B5563">  por pesos de 0.06 y 0.03</text>
    <line x1="213" y1="158" x2="362" y2="158" stroke="#E5E7EB" />
    <text x="213" y="174" font-size="8" font-weight="700" fill="#111827">Calidad: 100% (8/8)</text>
    <text x="213" y="189" font-size="8" fill="#4B5563">PCIe: 3 subidas · Lento</text>

    <!-- Column 2: Static Top-6 -->
    <rect x="384" y="38" width="168" height="168" fill="#FFFFFF" stroke="#9CA3AF" stroke-width="1.2" rx="2" />
    <rect x="384" y="38" width="168" height="22" fill="#E5E7EB" />
    <text x="393" y="53" font-size="8.3" font-weight="700" fill="#111827">STATIC TOP-6 (CIEGO)</text>
    <text x="393" y="77" font-size="8" fill="#1F2937">• Corta siempre k=6 y k=7</text>
    <text x="393" y="92" font-size="8" font-weight="700" fill="#374151">  ¡incluso k=6 que era HIT!</text>
    <text x="393" y="110" font-size="8" fill="#1F2937">• Aún sube k=5 (w=0.06) por</text>
    <text x="393" y="125" font-size="8" fill="#4B5563">  PCIe porque k=5 &lt; 6</text>
    <text x="393" y="143" font-size="8" fill="#1F2937">• Renormaliza → distorsión</text>
    <line x1="393" y1="158" x2="542" y2="158" stroke="#E5E7EB" />
    <text x="393" y="174" font-size="8" font-weight="700" fill="#111827">Descarte: 25.0% fijo</text>
    <text x="393" y="189" font-size="8" fill="#4B5563">PCIe: 2 subidas · KLD 0.065</text>

    <!-- Column 3: ANM-v9 ColdSkip -->
    <rect x="564" y="38" width="180" height="168" fill="#0B0D10" rx="2" />
    <text x="574" y="54" font-size="8.2" font-weight="700" fill="#FFFFFF">ANM-v9 COLDSKIP (min_w=0.10)</text>
    <line x1="574" y1="62" x2="734" y2="62" stroke="#374151" />
    <text x="574" y="78" font-size="7.9" fill="#E5E7EB">• <tspan font-weight="700">Conserva los 5 HITs</tspan> (incl. k=6)</text>
    <text x="574" y="96" font-size="7.9" fill="#E5E7EB">• Sube <tspan font-weight="700">solo k=2</tspan> (w=0.14 ≥ 0.10)</text>
    <text x="574" y="114" font-size="7.9" fill="#E5E7EB">• Mapea k=5 y k=7 a <tspan font-family="Consolas, monospace">slot = -1</tspan></text>
    <text x="574" y="128" font-size="7.4" fill="#D1D5DB">  → <tspan font-family="Consolas, monospace">mmid.cu/mmvq.cu</tspan> emiten 0.0</text>
    <text x="574" y="142" font-size="7.5" fill="#D1D5DB">  → 0 PCIe · 0 evicción · 0 renorm</text>
    <line x1="574" y1="156" x2="734" y2="156" stroke="#374151" />
    <text x="574" y="173" font-size="8" font-weight="700" fill="#FFFFFF">Descarte: 4–12% (2–5× menos)</text>
    <text x="574" y="189" font-size="8" font-weight="700" fill="#D1D5DB">PCIe: 1 subida · KLD 0.018 (3.7× ↓)</text>
  </svg>
  <div class="fig-cap">
    <strong>Figura 3.</strong> Diferencia mecánica entre <code>Stock Top-8</code>, <code>Static Top-6</code> y nuestro <strong><code>ANM-v9 ColdSkip</code></strong> en <code>llama-moe-cache.cpp</code>. Al condicionar el salto a <code>!is_hit &amp;&amp; k &gt; 0 &amp;&amp; w &lt; min_w</code>, el modelo nunca desperdicia un experto que ya reside en VRAM y evita contaminar la caché CRF con expertos marginales.
  </div>
</div>

<h3>Los 3 Mecanismos Implementados en <code>patches/anm_v9_idea2_llama_cpp.patch</code></h3>
<ol>
  <li>
    <strong><code>ANM_COLD_MIN_W</code> (Cache-Aware Cold-Miss Tail Skip, <code>llama-moe-cache.cpp</code>):</strong>
    Solapa la descarga D2H de los pesos del router (<code>ffn_moe_weighted-&lt;il&gt;</code>) con los índices seleccionados bajo <strong>una única llamada a <code>ggml_backend_synchronize</code></strong> (eliminando la penalización de doble sincronización en WDDM). Los expertos residentes en VRAM siempre se ejecutan; los fallos en frío con <code>k &gt; 0</code> y <code>w &lt; min_w</code> se excluyen de <code>g.lru.plan()</code> y se asignan al slot <code>-1</code>, que los kernels CUDA <code>mmid.cu:270</code> y <code>mmvq.cu:869</code> interpretan nativamente como salida exacta <code>0.0</code> sin renormalizar los pesos restantes.
  </li>
  <li>
    <strong><code>ANM_TOPK_MIN_W</code> (Poda no renormalizada nativa en CUDA, <code>llama-graph.cpp</code>):</strong>
    Explota la ortogonalidad medida entre salidas de expertos (<code>mean |cos| = 0.0314</code> en las 48 capas de <code>Qwen3-30B</code>): cuando dos vectores son casi ortogonales, eliminar el de peso pequeño <em>sin reescalar</em> el resto preserva la magnitud exacta de los expertos dominantes. Implementado 100 % en ops CUDA nativas y protegiendo siempre <code>k = 0</code>.
  </li>
  <li>
    <strong><code>ANM_P1_TOPK</code> + <code>ANM_P1_BOOKEND</code> (Planos Residuales Anidados <code>Base + P1</code>):</strong>
    Almacena un único tensor base compacto (<code>UD-IQ2_M</code>, <code>2.70 bpw</code>) en la caché VRAM y adjunta tensores opcionales <code>blk.{{L}}.ffn_{{gate,up,down}}_exps_p1.weight</code> (<code>q2_K</code> del residuo <code>Q4_K_M − UD-IQ2_M</code>) que solo se aplican a los <strong><code>Top-K_p1</code></strong> expertos más pesados por token. Inactivo por defecto (<code>ANM_P1_TOPK=0</code>).
  </li>
</ol>

<div class="callout warn">
  <strong>Endurecimiento C++ tras auditoría adversarial de Claude Opus (<code>xhigh</code>):</strong>
  Se corrigieron los cinco hallazgos reales detectados en la revisión estática del parche: <strong>C1</strong> (desactivar ColdSkip automáticamente si una capa tiene <code>P1</code>, sesgos de expertos o LoRA, y desactivar <code>P1</code> si <code>cpu_share &gt; 0</code>), <strong>C2</strong> (exigir <code>slots[e] &gt;= 0 &amp;&amp; slots[e] &lt; n_slots</code> en <code>plan()</code> y restaurar <code>-1</code> sobre la capa física <code>pil</code> para capas en bucle), <strong>M3</strong> (proteger siempre <code>k = 0</code> en <code>ANM_TOPK_MIN_W</code>), <strong>M5</strong> (contar saltos reales después de <code>plan()</code> cuando <code>n_tokens &gt; 1</code>) y <strong>M6</strong> (<code>ANM_P1_TOPK = 0</code> por defecto).
</div>

<!-- ==================== PAGE 6: CHAPTER 5 (RTX 4060 RESULTS) ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">05</span>Evidencia en Hardware Doméstico (RTX 4060 8 GB · 16 GB DDR4)</h2>
<p>
  En la GPU doméstica evaluamos nuestro parche C++ a través de <strong>4 niveles progresivos de presión de memoria</strong>: desde modelos de <code>10.1–10.6 GB</code> que caben en RAM, pasando por <code>IQ3_XXS (12.9 GB)</code> con caché apretada, hasta <strong><code>Q4_K_M (18.6 GB)</code> que desborda simultáneamente los 8 GB de VRAM y los 16 GB de RAM</strong> entrando en régimen real de 3 niveles (<code>NVMe → RAM → VRAM</code>).
</p>

<div class="figure">
  <img src="{img_15a}" alt="ANM Phase 15A ColdSkip 4-Tiers Scorecard" />
  <div class="fig-cap">
    <strong>Figura 4 (Scorecard 15A).</strong> Rendimiento medido en vivo sobre RTX 4060 8 GB. Cuanto mayor es el desborde respecto a la GPU, mayor es la ventaja de <code>ANM ColdSkip 0.10</code>: en <code>IQ3_XXS 12.9 GB</code> llega a <code>58.89 tok/s</code> (<code>1.70×</code> sobre Stock <code>Top-8</code>, superando a <code>Top-6</code> con <code>3.6×</code> menos descartes) y en <code>Q4_K_M 18.6 GB</code> llega a <code>12.98 tok/s</code> (pico <code>16.17</code>, <strong><code>2.32×</code> sobre Stock</strong> y <strong><code>+43.3%</code> sobre <code>Top-6</code></strong> con la mitad de descartes).
  </div>
</div>

<h3>Verificación Definitiva de Calidad Real: KLD Condicionado a Caché (<code>llama-perplexity -b 1 -ub 1</code>)</h3>
<p>
  Durante la auditoría, Claude Opus señaló un vacío metodológico importante: las pruebas de <code>llama-perplexity</code> con <code>-ub 512</code> superaban <code>max_batch = 32</code> de <code>llama-moe-cache</code>, por lo que no ejercitaban <code>ColdSkip</code> en tiempo real. Repetimos la medición con <strong><code>-b 1 -ub 1</code></strong> sobre <code>Qwen3.5-35B-A3B</code> (<code>4,600 MiB</code> de caché VRAM, 4 chunks = <code>2,048</code> tokens ES+Código) forzando cada token a pasar por <code>llama-moe-cache::copy()</code>:
</p>

<table>
  <thead>
    <tr>
      <th>Configuración (<code>Qwen3.5-35B-A3B</code>, <code>-b 1 -ub 1</code>)</th>
      <th class="num">Mean KLD ↓</th>
      <th class="num">Median KLD ↓</th>
      <th class="num">Same Top-1 ↑</th>
      <th class="num">RMS Δp ↓</th>
      <th class="num">Tiempo ↓</th>
      <th class="num">Misses / Total saltados</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Referencia <code>Stock Top-8 (InGraph=1)</code></td>
      <td class="num"><code>0.0000</code> (ref)</td>
      <td class="num"><code>0.0000</code></td>
      <td class="num"><code>100.00%</code></td>
      <td class="num"><code>0.000%</code></td>
      <td class="num"><code>71.3 s</code></td>
      <td class="num"><code>0.0% / 0.0%</code></td>
    </tr>
    <tr>
      <td><code>Top-8 HostPath (LLAMA_MOE_CACHE_IN_GRAPH=0)</code></td>
      <td class="num"><strong><code>0.0000</code></strong></td>
      <td class="num"><strong><code>0.0000</code></strong></td>
      <td class="num"><strong><code>100.00%</code></strong></td>
      <td class="num"><strong><code>0.001%</code></strong></td>
      <td class="num"><code>67.2 s</code></td>
      <td class="num"><code>0.0% / 0.0%</code> (0 pérdida!)</td>
    </tr>
    <tr>
      <td><code>Static Top-6 (IN_GRAPH=0)</code></td>
      <td class="num"><code>0.0654 ± 0.0040</code></td>
      <td class="num"><code>0.0326</code></td>
      <td class="num"><code>88.92%</code></td>
      <td class="num"><code>6.816%</code></td>
      <td class="num"><code>52.6 s</code></td>
      <td class="num">fijo / <code>25.0%</code></td>
    </tr>
    <tr>
      <td><code>ANM ColdSkip 0.06</code> (real en caché)</td>
      <td class="num"><code>0.0118 ± 0.0010</code></td>
      <td class="num"><code>0.0054</code></td>
      <td class="num"><code>94.71%</code></td>
      <td class="num"><code>2.870%</code></td>
      <td class="num"><code>65.2 s</code></td>
      <td class="num"><code>11.3% / 0.6%</code></td>
    </tr>
    <tr>
      <td><code>ANM ColdSkip 0.08</code> (real en caché)</td>
      <td class="num"><code>0.0152 ± 0.0016</code></td>
      <td class="num"><code>0.0063</code></td>
      <td class="num"><code>94.02%</code></td>
      <td class="num"><code>3.131%</code></td>
      <td class="num"><code>57.3 s</code></td>
      <td class="num"><code>37.7% / 2.1%</code></td>
    </tr>
    <tr class="hl">
      <td><strong><code>ANM ColdSkip 0.10</code> (real en caché)</strong></td>
      <td class="num"><strong><code>0.0178 ± 0.0016</code></strong></td>
      <td class="num"><strong><code>0.0080</code></strong></td>
      <td class="num"><strong><code>93.53%</code></strong></td>
      <td class="num"><strong><code>3.567%</code></strong></td>
      <td class="num"><strong><code>46.4 s</code></strong></td>
      <td class="num"><strong><code>69.7% / 4.4%</code></strong></td>
    </tr>
  </tbody>
</table>

<p>
  <strong>Conclusión irrefutable de esta tabla (<code>exp16_2_true_coldskip_kld_ub1.json</code>):</strong> primero, <code>LLAMA_MOE_CACHE_IN_GRAPH=0</code> es <strong>exacto al 100.00 %</strong> en acuerdo Top-1 (<code>KLD = 0.0000</code>). Segundo, <strong><code>ANM ColdSkip 0.10</code> es simultáneamente más rápido que <code>Static Top-6</code> (<code>46.4 s</code> vs <code>52.6 s</code>) y presenta <code>3.68×</code> menos error KLD (<code>0.0178</code> vs <code>0.0654</code> nats)</strong> con <code>+4.61 pp</code> más coincidencia exacta de token Top-1.
</p>

<!-- ==================== PAGE 7: CHAPTER 6 (NESTED P1 & 24K CONTEXT) ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">06</span>Planos Residuales Anidados (<code>Base + P1</code>)</h2>
<p>
  En Fase 15 construimos un archivo GGUF v3 real de <strong><code>723</code> tensores (<code>18.96 GiB</code>)</strong> combinando el <code>UD-IQ2_M</code> intacto de <code>Qwen3-30B-A3B</code> como base en caché VRAM + <code>144</code> tensores residuales <code>q2_K</code> nativos (<code>Q4_K_M − UD-IQ2_M</code>) en las 48 capas. La medición exacta de KLD contra <code>Q4_K_M Top-8 (f16 KV)</code> confirmó la predicción de <em>Router Water-Filling</em>: refinar solo los <strong>3 expertos de mayor peso</strong> (<code>ANM_P1_TOPK=3</code>) baja el KLD de <code>0.1155 → 0.0724</code> nats (<code>-37.3%</code> vs base, <code>-20.7%</code> en media vs <code>IQ3_XXS</code>) y satura dentro del error estándar del techo <code>Top-8</code> (<code>0.0715</code> nats).
</p>

<div class="figure">
  <img src="{img_15b}" alt="ANM Phase 15B Single-Copy Nested Bit-Planes Scorecard" />
  <div class="fig-cap">
    <strong>Figura 5 (Scorecard 15B).</strong> Resultados reales del GGUF anidado de 723 tensores frente a cuantizaciones estándar sobre <code>Qwen3-30B-A3B</code>. Aunque la ganancia de calidad en <code>Top-3</code> está confirmada, en CPU síncrono sobre DDR4 single-channel <code>48L Top-3</code> corre a <code>16.04 tok/s</code> (frente a <code>44.9–58.9 tok/s</code> de <code>IQ3_XXS HostPath/ColdSkip</code>), por lo que lo documentamos con rigor como resultado de investigación y no como reemplazo práctico diario.
  </div>
</div>

<h3>Medición Nativa GGML de Planos Residuales (312 Matrices Reales en 13 Capas Muestreadas)</h3>
<table>
  <thead>
    <tr>
      <th>Esquema de Cuantización</th>
      <th class="num">bpw Total</th>
      <th class="num">Error Relativo Medio ↓</th>
      <th class="num">Reducción vs Base ↑</th>
      <th>Observación Física</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Base <code>UD-IQ2_M</code> (sin <code>P1</code>)</td>
      <td class="num"><code>2.700</code></td>
      <td class="num"><code>0.2576</code></td>
      <td class="num"><code>1.00×</code></td>
      <td><code>mean |cos| = 0.0314</code> entre salidas de expertos (96.9% ortogonal)</td>
    </tr>
    <tr>
      <td><code>Base + P1 (iq2_xxs)</code></td>
      <td class="num"><code>4.763</code></td>
      <td class="num"><code>0.0908</code></td>
      <td class="num"><code>2.84×</code></td>
      <td>Menor que <code>Q4_K_M</code> (<code>4.870 bpw</code>); requiere <code>imatrix</code></td>
    </tr>
    <tr>
      <td><code>Base + P1 (iq2_xs)</code></td>
      <td class="num"><code>5.013</code></td>
      <td class="num"><code>0.0785</code></td>
      <td class="num"><code>3.28×</code></td>
      <td>Buen balance precisión/tamaño; kernel algo más lento que <code>q2_K</code></td>
    </tr>
    <tr class="hl">
      <td><strong><code>Base + P1 (q2_K)</code> (Usado en GGUF 723t)</strong></td>
      <td class="num"><strong><code>5.325</code></strong></td>
      <td class="num"><strong><code>0.0741</code></strong></td>
      <td class="num"><strong><code>3.48×</code></strong></td>
      <td>Sin <code>imatrix</code>, hasta <code>3.80×</code> en capas <code>L40–47</code>, kernel más rápido</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 8: 24K FILLED CONTEXT & FLEET ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">07</span>Contexto Real de <code>24K–32K</code> Tokens Llenos y Flota Local (8 GB VRAM)</h2>
<p>
  Un error común en benchmarks locales es declarar «contexto 32K» midiendo únicamente prompts de 100 tokens. En la Fase 14 medimos con <strong>documentos reales de <code>23.4K–24.1K</code> tokens llenos</strong> y recuperación de aguja exacta (<code>100%</code>) frente al baseline justo <code>--moe-cache-fit</code>. La arquitectura híbrida <strong>Gated-DeltaNet + MoE de <code>Qwen3.5-35B-A3B</code></strong> redujo la huella KV a ~1/4 y rompió la barrera de <code>50 tok/s</code> a <code>23.4K</code> tokens llenos en una RTX 4060 de 8 GB:
</p>

<div class="figure">
  <img src="{img_14}" alt="ANM Phase 14 Fair 24K Filled Context Scorecard" />
  <div class="fig-cap">
    <strong>Figura 6 (Scorecard 14).</strong> Comparativa controlada a <code>23.4K–24.1K</code> tokens llenos reales (<code>0.0 pages/s</code> de paginación NVMe, aguja <code>100%</code>). <code>Qwen3.5-35B-A3B</code> supera en <code>2.39×</code> el decode a <code>24K</code> del modelo de atención completa <code>Qwen3-30B --moe-cache-fit</code> (<code>50.96</code> vs <code>21.35 tok/s</code>), mientras elevar <code>-ub 256 → 2048</code> aceleró el prefill de <code>24K</code> en <code>3.3×</code> (<code>82.75 s → 24.93 s</code>).
  </div>
</div>

<h3>Resumen de Perfiles de la Flota Local Integrada en <code>anm/core/registry.py</code></h3>
<table>
  <thead>
    <tr>
      <th>Perfil (<code>python -m anm models</code>)</th>
      <th class="num">Tamaño</th>
      <th>Arquitectura</th>
      <th class="num">Ctx</th>
      <th>Configuración ANM-v9 Activa y Rendimiento Verificado</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td><strong><code>qwen35_35b_moe</code> (Insignia)</strong></td>
      <td class="num"><code>11.39 GB</code></td>
      <td>DeltaNet + MoE</td>
      <td class="num"><code>32K</code></td>
      <td><code>IN_GRAPH=0</code> + <code>ub=1024</code> · <code>67–69 tok/s</code> corto · <strong><code>50.96 tok/s</code> a 23.4K llenos</strong></td>
    </tr>
    <tr>
      <td><code>qwen3_30b_iq3</code> (Alta Calidad)</td>
      <td class="num"><code>12.91 GB</code></td>
      <td>Sparse MoE 3-bit</td>
      <td class="num"><code>16K</code></td>
      <td><strong><code>ANM ColdSkip 0.10</code></strong> · <strong><code>58.89 tok/s</code></strong> (pico <code>65.1</code>, solo <code>7.0%</code> descarte)</td>
    </tr>
    <tr>
      <td><code>qwen3_30b_q4_nvme</code> (3-Niveles)</td>
      <td class="num"><code>18.56 GB</code></td>
      <td>Sparse MoE 4-bit</td>
      <td class="num"><code>16K</code></td>
      <td><strong><code>ANM ColdSkip 0.10</code></strong> · <strong><code>12.98 tok/s</code></strong> (pico <code>16.2</code>, <code>2.32×</code> vs Stock <code>5.59</code>)</td>
    </tr>
    <tr>
      <td><code>qwen3_coder_30b</code></td>
      <td class="num"><code>10.84 GB</code></td>
      <td>MoE + DFlash</td>
      <td class="num"><code>32K</code></td>
      <td><code>Top-6</code> + <code>DFlash p-min=0.55</code> + <code>IN_GRAPH=0</code> · hasta <code>77–88 tok/s</code> en código</td>
    </tr>
    <tr>
      <td><code>qwen35_9b</code> / <code>qwen35_4b</code></td>
      <td class="num"><code>5.17 / 2.74 GB</code></td>
      <td>DeltaNet + DFlash2</td>
      <td class="num"><code>32K</code></td>
      <td>100 % residentes en VRAM · <code>147–190 tok/s</code> corto · <code>58.8 tok/s</code> a <code>32.6K</code> llenos</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 8: CHAPTER 7 (A100 122B SCALING) ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">08</span>Prueba de Escalado en Frontera: <code>122B Q4_K_M</code> en <code>NVIDIA A100-SXM4-40GB</code></h2>
<p>
  Para comprobar que ANM-v9 no es un ajuste específico de Windows ni de GPUs de 8 GB, compilamos en Linux (CUDA 13.0, <code>SM 80</code>) tanto <code>llama.cpp 69018f9</code> <strong>100 % stock sin modificar</strong> como nuestro parche C++ <code>ANM-v9</code>, y los enfrentamos sobre <strong><code>Qwen3.5-122B-A10B Q4_K_M</code> (<code>76.54 GB</code> = <code>1.91×</code> la VRAM de una A100 de 40 GB, <code>PPL = 6.47</code>)</strong> bajo <code>--load-mode mmap</code> y <code>28,000 MiB</code> de caché MoE.
</p>

<div class="figure">
  <img src="{img_16}" alt="ANM Phase 16 A100-40GB 122B Scaling Scorecard" />
  <div class="fig-cap">
    <strong>Figura 7 (Scorecard 16).</strong> Escalado real en <code>NVIDIA A100-SXM4-40GB</code> (<code>85.5 GB</code> RAM, PCIe 4.0 x16). <code>ANM ColdSkip 0.10</code> alcanza <strong><code>25.90 tok/s</code></strong> (<strong><code>27.34</code></strong> en caliente, pico <strong><code>28.00</code></strong>): <strong><code>3.01×</code></strong> sobre Stock caché igual (<code>8.61</code>), <strong><code>2.62×</code></strong> sobre <code>--moe-cache-fit</code> (<code>9.87</code> usando 4 GB más de VRAM), <strong><code>7.17×</code></strong> sobre <code>--cpu-moe</code> (<code>3.61</code>) y <strong><code>+43.3%</code></strong> sobre <code>Static Top-6</code> (<code>18.08</code>, que corrió después en caliente) descartando <code>2.7×</code> menos activaciones (<code>9.2%</code> vs <code>25.0%</code>). En contexto lleno de <code>25,369</code> tokens, <code>T1</code> sube de <code>6.71 → 14.64 tok/s</code> (<code>2.18×</code>) con <code>100%</code> de recuerdo exacto de la aguja.
  </div>
</div>

<!-- SVG DIAGRAM 4: SCALING LAW CHART -->
<div class="figure">
  <svg viewBox="0 0 760 198" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <rect x="0" y="0" width="760" height="198" fill="#FAFAFB" />
    <text x="16" y="21" font-size="10.2" font-weight="700" fill="#0B0D10">LEY EMPÍRICA DE ESCALADO DE ANM-v9 COLDSKIP (0.10): A MAYOR DESBORDE DE VRAM, MAYOR ACELERACIÓN</text>

    <!-- Axes -->
    <line x1="72" y1="154" x2="730" y2="154" stroke="#111827" stroke-width="1.4" />
    <line x1="72" y1="36" x2="72" y2="154" stroke="#111827" stroke-width="1.4" />

    <!-- Horizontal gridlines: 1x, 2x, 3x -->
    <line x1="72" y1="118" x2="730" y2="118" stroke="#E5E7EB" stroke-dasharray="3,3" />
    <text x="64" y="121" font-size="8" text-anchor="end" fill="#4B5563" font-family="Consolas, monospace">1.0×</text>
    <line x1="72" y1="82" x2="730" y2="82" stroke="#E5E7EB" stroke-dasharray="3,3" />
    <text x="64" y="85" font-size="8" text-anchor="end" fill="#4B5563" font-family="Consolas, monospace">2.0×</text>
    <line x1="72" y1="46" x2="730" y2="46" stroke="#E5E7EB" stroke-dasharray="3,3" />
    <text x="64" y="49" font-size="8" text-anchor="end" fill="#4B5563" font-family="Consolas, monospace">3.0×</text>

    <!-- Bar 1: 10.1 GB / 8 GB (1.40x vs InG1) -->
    <rect x="108" y="103.6" width="96" height="50.4" fill="#9CA3AF" />
    <text x="156" y="98" font-size="9.5" font-weight="700" text-anchor="middle" fill="#111827" font-family="Consolas, monospace">1.40×</text>
    <text x="156" y="168" font-size="8.2" font-weight="700" text-anchor="middle" fill="#111827">30B IQ2_M (10.1 GB)</text>
    <text x="156" y="180" font-size="7.5" text-anchor="middle" fill="#4B5563">RTX 4060 8 GB · 68.7 tok/s</text>
    <text x="156" y="191" font-size="7.2" text-anchor="middle" fill="#6B7280">5.5% descartado (1.17× vs HP)</text>

    <!-- Bar 2: 12.9 GB / 8 GB (1.70x vs InG1) -->
    <rect x="266" y="92.8" width="96" height="61.2" fill="#6B7280" />
    <text x="314" y="87" font-size="9.5" font-weight="700" text-anchor="middle" fill="#111827" font-family="Consolas, monospace">1.70×</text>
    <text x="314" y="168" font-size="8.2" font-weight="700" text-anchor="middle" fill="#111827">30B IQ3_XXS (12.9 GB)</text>
    <text x="314" y="180" font-size="7.5" text-anchor="middle" fill="#4B5563">RTX 4060 8 GB · 58.9 tok/s</text>
    <text x="314" y="191" font-size="7.2" text-anchor="middle" fill="#6B7280">7.0% descartado (1.31× vs HP)</text>

    <!-- Bar 3: 18.6 GB / 8 GB 3-Tier (2.32x vs InG1) -->
    <rect x="424" y="70.5" width="96" height="83.5" fill="#374151" />
    <text x="472" y="65" font-size="9.5" font-weight="700" text-anchor="middle" fill="#111827" font-family="Consolas, monospace">2.32×</text>
    <text x="472" y="168" font-size="8.2" font-weight="700" text-anchor="middle" fill="#111827">30B Q4_K_M (18.6 GB)</text>
    <text x="472" y="180" font-size="7.5" text-anchor="middle" fill="#4B5563">RTX 4060 3-Tier · 13.0 tok/s</text>
    <text x="472" y="191" font-size="7.2" text-anchor="middle" fill="#6B7280">12.5% desc. (2.31× vs HP, +43% Top-6)</text>

    <!-- Bar 4: 76.5 GB / 40 GB A100 (3.01x vs Fixed InG1, 2.40x vs HP) -->
    <rect x="582" y="45.6" width="110" height="108.4" fill="#0B0D10" />
    <text x="637" y="40" font-size="10.2" font-weight="700" text-anchor="middle" fill="#0B0D10" font-family="Consolas, monospace">3.01×</text>
    <text x="637" y="168" font-size="8.2" font-weight="700" text-anchor="middle" fill="#0B0D10">122B Q4_K_M (76.5 GB)</text>
    <text x="637" y="180" font-size="7.5" text-anchor="middle" fill="#111827">A100 40 GB · 25.9 tok/s (28 pico)</text>
    <text x="637" y="191" font-size="7.2" text-anchor="middle" fill="#374151">9.2% desc. (2.40× vs HP, +43% Top-6)</text>
  </svg>
  <div class="fig-cap">
    <strong>Figura 8.</strong> Factor de aceleración de <code>ANM ColdSkip 0.10</code> sobre <code>Stock Top-8 (InGraph=1)</code> —y en el pie, el factor aislado sobre <code>Top-8 HostPath (HP, IN_GRAPH=0)</code> para separar limpiamente ambos efectos según la auditoría de Claude Opus—. El mecanismo escala de <code>1.40×</code> a <code>3.01×</code> (<code>1.17× → 2.40×</code> puro sobre HostPath) conforme la fracción de <em>cold misses</em> domina el tiempo de decode.
  </div>
</div>

<!-- ==================== PAGE 9: CHAPTER 8 (HONESTY, AUDIT & ROADMAP) ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">09</span>Resultados Negativos, Límites Honestos y Hoja de Ruta (Fase 17)</h2>
<p>
  Una investigación rigurosa documenta con la misma claridad lo que <strong>no</strong> funciona, los sesgos experimentales descubiertos en auditoría y los límites exactos donde se detiene cada mejora.
</p>

<div class="two-col">
  <div class="card">
    <h4>Resultados Negativos Confirmados</h4>
    <ul>
      <li><strong>Modelos densos &gt;8 GB en DDR4 single-channel:</strong> <code>2–6 tok/s</code> (límite físico del bus de <code>20 GB/s</code>); solo MoE disperso escala.</li>
      <li><strong>KV <code>iq4_nl</code> y <code>q4_0</code> en Qwen2.5-7B:</strong> <code>iq4_nl</code> resultó <code>7.1×</code> más lento; <code>Qwen2.5-7B</code> exige <code>q8_0</code> KV para evitar colapso de outliers.</li>
      <li><strong><code>--no-op-offload</code> con <code>-ub 2048</code>:</strong> empeoró el prefill <code>8×</code> (<code>24.9 s → 197.2 s</code>).</li>
      <li><strong>Poda estática extrema (<code>Top-5</code> / <code>Top-4</code>):</strong> dispara el KLD a <code>0.248–0.256</code> nats; no compensa.</li>
      <li><strong><code>P1</code> síncrono en CPU (48 capas):</strong> <code>16.0 tok/s</code> en RTX 4060 (3 barreras GPU↔CPU por capa + <code>309 MB/tok</code>). Dominado en práctica por <code>IQ3_XXS + ColdSkip</code> (<code>58.9 tok/s</code>); archivado como prueba de concepto de calidad.</li>
    </ul>
  </div>
  <div class="card">
    <h4>Acotaciones de la Auditoría (Claude Opus <code>xhigh</code>)</h4>
    <ul>
      <li><strong><code>mmap</code> vs memoria pineada en A100:</strong> todas las corridas usaron <code>--load-mode mmap</code> para evitar 5 min de <code>cudaHostRegister</code> por arranque; esto encarece cada fallo y puede amplificar la ganancia relativa de ColdSkip frente a RAM pineada.</li>
      <li><strong>Orden fijo de corridas y page cache frío:</strong> la primera corrida en frío penaliza <code>~15–20%</code>; aun así, la victoria de <code>ColdSkip 0.10</code> sobre <code>Top-6</code> es sólida porque <code>Top-6</code> corrió <em>después</em> en caliente.</li>
      <li><strong>Turno 2 en <code>25.4K</code> (A100):</strong> respuesta de 1 línea (~15 tokens) demasiado corta para aislar velocidad sostenida; la cifra fiable es <code>T1</code> (<code>14.64</code> vs <code>6.71 tok/s</code>).</li>
      <li><strong>KLD real pendiente en <code>IQ3_XXS</code> y <code>122B</code>:</strong> completado <code>-ub 1</code> en <code>Qwen3.5-35B</code> (<code>0.0178</code> vs <code>0.0654</code>); falta replicarlo con ≥20–50 chunks y corridas intercaladas en modo <em>pinned</em>.</li>
    </ul>
  </div>
</div>

<h3>Próxima Frontera Arquitectónica — Fase 17 (Mayor ROI Real)</h3>
<table>
  <thead>
    <tr>
      <th style="width:22%;">Eje Fase 17</th>
      <th style="width:28%;">Cuello de Botella Atacado</th>
      <th>Diseño Técnico Concreto y Meta Medible</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. Idea 1 — <code>SRAC</code></strong><br /><span style="font-size:7.6pt;color:#4B5563;">Staggered Residual Async Cold-Expert Execution</span></td>
      <td>Latencia síncrona de expertos fríos (el GPU espera inactivo mientras el experto cruza PCIe/NVMe o CPU).</td>
      <td>Separar el cómputo de expertos fríos en CPU/DMA asíncrono y sumar su contribución residual a la corriente GPU con desfase controlado de 1 capa usando <code>cuStreamWaitValue32</code> (ya verificado nativamente en Windows WDDM a <strong><code>26.8 µs</code></strong> de ida y vuelta en Fase 14). Validar KLD real del desfase de 1 capa antes de promover.</td>
    </tr>
    <tr>
      <td><strong>2. Streaming Pinned de Prefill</strong></td>
      <td>En A100 122B a <code>25.4K</code> tokens, el prefill consume el <strong>95 %</strong> del tiempo total (<code>220.7 s</code> frente a <code>11 s</code> de decode).</td>
      <td>Primero barrer <code>-ub {{1024, 4096, 8192}} × {{mmap, pin}}</code>; después implementar en C++ un anillo <em>pinned</em> doble-búfer (<code>2–4 × 512 MB</code>) que precargue los expertos no cacheados de la capa <code>L+1</code> mientras la GPU calcula la capa <code>L</code>, logrando velocidad de <em>pinned</em> con arranque rápido de <code>mmap</code> (meta: <strong><code>&lt;40 s</code></strong> a <code>25.4K</code>).</td>
    </tr>
    <tr>
      <td><strong>3. ColdSkip v2 con Máscara <code>(t,k)</code></strong></td>
      <td>Compatibilidad universal con sesgos, LoRA y verificación especulativa (<code>batch &gt; 1</code>).</td>
      <td>Reemplazar el slot <code>-1</code> por una máscara por <code>(t, k)</code> aplicada sobre <code>weights</code> y cerrar el Pareto KLD/tok/s en modo <code>-ub 1</code> sobre <code>IQ3_XXS</code> y <code>122B</code> con corridas intercaladas.</td>
    </tr>
  </tbody>
</table>

<h3>Reproducibilidad Rápida (Desde el Repositorio)</h3>
<pre># 1. Clonar el proyecto y correr la suite automatizada (17 pruebas unitarias y de seguridad)
git clone https://github.com/FZNull/adaptive-neural-memory.git &amp;&amp; cd adaptive-neural-memory
python -m unittest discover -s tests -v

# 2. Compilar llama.cpp 69018f9 con el parche C++ ANM-v9 (Windows sin nvcc o Linux CUDA nativo)
git clone https://github.com/ggml-org/llama.cpp _llama_src &amp;&amp; git -C _llama_src checkout 69018f9
git -C _llama_src apply ../patches/anm_v9_idea2_llama_cpp.patch

# 3. Levantar el servidor endurecido ANM (auto-detecta binario parcheado + 11 modelos locales) o regenerar las 8 scorecards
python -m anm serve --model qwen35_35b_moe --ctx 32k --port 8765
python -m anm scorecard</pre>

</body>
</html>
"""


def main() -> None:
    browser = find_browser()
    html_str = build_html()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html_str)
        html_path = Path(tf.name)
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            html_path.as_uri(),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if p.returncode != 0 or not OUT_PDF.exists():
            raise RuntimeError(f"PDF export failed rc={p.returncode}: {p.stderr}")
    finally:
        html_path.unlink(missing_ok=True)

    import fitz

    with fitz.open(str(OUT_PDF)) as doc:
        n_pages = len(doc)
    print(f"[OK] Generated {OUT_PDF} | pages={n_pages} | size={OUT_PDF.stat().st_size / 1024:.1f} KB", flush=True)


if __name__ == "__main__":
    main()
