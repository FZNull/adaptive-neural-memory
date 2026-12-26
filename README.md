# ANM — Adaptive Neural Memory (v8.2 Pure Universal Runtime)

Investigación aplicada e ingeniería de sistemas para ejecutar **modelos de lenguaje que superan la VRAM disponible (`10.8–18.6 GB` en una GPU doméstica de `8 GB`)** con **100% pureza neuronal (cero atajos ocultos)**, contexto nativo de **`32K`**, memoria persistente en grafo SQLite e inferencia optimizada.

---

## Hardware de Referencia Verificado
- **CPU:** AMD Ryzen 5 5500 (6C / 12T)
- **GPU:** NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8)
- **RAM:** 1×16 GB DDR4-3200 Single-Channel (`~22.6 GB/s`)
- **Almacenamiento:** GIGABYTE NVMe 1 TB
- **Backend CUDA:** `llama.cpp b13718` CUDA 13.5

---

## Resultados Verificados (Scorecards de Control de Calidad)

> Todas las gráficas se generan automáticamente con `python -m anm scorecard` desde los archivos JSON crudos en `results/`.

### 1. Original en tu PC (Sin ANM) vs ANM con Contexto Real `32K`
![ANM 32K vs Stock Vanilla on RTX 4060](results/scorecards/anm_stock_vs_anm_context_scorecard.png)

### 2. Fase 12 — Prueba Real de 3 Niveles `NVMe → RAM → VRAM` (`10.8` a `18.6 GB`)
![ANM Phase 12 3-Tier NVMe Scaling](results/scorecards/anm_phase12_three_tier_scorecard.png)

### 3. Progresión de Modelos 30B (`>8 GB`) en 8 GB VRAM (Fase 7 → Fase 11A)
![ANM Oversized 30B Progression](results/scorecards/anm_30b_evolution_scorecard.png)

### 4. Flota Completa de IAs Locales Verificadas en 8 GB VRAM
![ANM Local AI Fleet Matrix](results/scorecards/anm_fleet_quality_scorecard.png)

---

## Hallazgos Científicos y de Ingeniería Principales (Fases 1–13)

1. **Modelos `30B` (`10.85 GB`) en 8 GB VRAM hasta `3.8×` más rápidos que stock:** de `17.2–18.9 tok/s` en defaults de Ollama/`llama.cpp` (`8K`) a **`52.9–67.6 tok/s` en `32K` nativos** (`63.5–88.2 tok/s` en `8K Turbo`) mediante **Session Expert Priming** (`12.1×` menos TTFT en Turno 1), poda calibrada **`Top-6`**, caché caliente dinámica `--moe-cache-mib` con `cpu-share=0.0` y especulación filtrada **`DFlash p-min=0.55`** (`33.5% → 77.3%` de aceptación).
2. **Acantilado de Working-Set MoE (`~4.1 GiB`):** la caché 100% dinámica (`--cpu-moe --moe-cache-mib >= 4400`) vence por **`2.7×–3.9×`** al pinning estático de capas (`-ncmoe` y bookend `-ot`) porque fijar capas enteras malgasta VRAM en expertos fríos.
3. **Prueba real de 3 niveles `NVMe → RAM → VRAM` (`18.56 GB Q4_K_M`):** un modelo que supera a la vez los **8 GB de VRAM (`2.3×`)** y los **16 GB de RAM física** corre estable sin OOM (`7,050 MiB` VRAM, `8/10` en probes puros) a **`7.1–10.0 tok/s`**. En este hardware, **`UD-IQ2_M` (`10.85 GB`)** resultó el ganador absoluto en velocidad (`42.6–66.8 tok/s`) y calidad pura (`9/10 = 90%`).
4. **Arquitecturas híbridas a `32K`:** `Qwen3.5-9B` (Gated-DeltaNet + `DFlash2`) alcanza **`147.5` prom / `189.9 tok/s` pico** con aguja 100% exacta en **`32,620` tokens reales (`58.8 tok/s`)** en `7,070 MiB` VRAM.
5. **100% Pureza Neuronal + Hipocampo en Reposo:** cero atajos ocultos; solo ejecución reflexiva iniciada por el modelo (`<run_python>...</run_python>` en sandbox persistente de `0.21 ms` estilo REPL con bloqueo de `input()`), guardia AST `<0.5 ms` contra errores de sintaxis Python, confianza epistémica calibrada por dominio + entropía en dígitos, Auto-Sizing de VRAM en vivo (seguro con navegador/video abierto) y consolidación en reposo conectada a **GraphMemory SQLite**.
6. **Resultados negativos documentados con rigor:** offloading denso `>8 GB` en DDR4 single-channel (`2–6 tok/s`), `iq4_nl` KV en secuencias largas (`7.1×` más lento que `q4_0`), `q4_0` KV en `Qwen2.5-7B` (corrupción por outliers → fijado a `q8_0`), `ngram-cache` en MoEs (`-18%`), `Top-5` uniforme (degrada calidad), y overfit de ORPO época 2 (`REJECT_V3`).

---

## Uso Rápido

```powershell
# Listar modelos GGUF locales descubiertos automáticamente
python -m anm models

# Consultar VRAM libre en vivo (Auto-Sizing seguro con navegador abierto)
python -m anm vram

# Levantar interfaz web monocromática SSE + API OpenAI (/v1/*)
python -m anm serve --model qwen3_coder_30b --ctx 32k --port 8765

# Regenerar las 4 tarjetas PNG de control de calidad desde results/
python -m anm scorecard

# Ejecutar suite completa de pruebas unitarias (15 tests)
python -m unittest discover -s tests -v
```

*(Los pesos `.gguf` y el binario `bin/llama-cpp/llama-server.exe` se excluyen del repositorio por tamaño; colócalos en `models/` y `bin/llama-cpp/` respectivamente.)*

---

## Índice Completo de Fases, Informes y Datos Crudos

| Fase | Tema | Informe Técnico | Datos Crudos |
|---|---|---|---|
| **Fase 1** | Investigación inicial, Roofline físico y prototipo 3-niveles CUDA | [INFORME_INVESTIGACION_ANM.md](docs/INFORME_INVESTIGACION_ANM.md) | [experiment_results.json](results/experiment_results.json) |
| **Fase 2** | Integración real `llama.cpp` CUDA + Agente verificable | [FASE2_RESULTADOS_LLAMA_CUDA.md](docs/FASE2_RESULTADOS_LLAMA_CUDA.md) | [phase2_results.json](results/phase2_results.json) |
| **Fase 3 / 3.5** | Duelo MoE vs Denso + Runtime CEMA con GBNF | [FASE3_DUELO_MOE_Y_CRITICA.md](docs/FASE3_DUELO_MOE_Y_CRITICA.md) | [phase3_results.json](results/phase3_results.json) · [phase35_results.json](results/phase35_results.json) |
| **Fase 4** | QLoRA `masked-lm_head` (`38.2×` más rápido en 6.15 GB VRAM) + STaR | [FASE4_STAR_QLORA_Y_ROADMAP.md](docs/FASE4_STAR_QLORA_Y_ROADMAP.md) | [results/phase4/](results/phase4/regression_gate_results.json) |
| **Fase 5** | Multi-LoRA (`systems`, `code`, `data`) + CLI | [FASE5_MULTILORA_Y_CLI.md](docs/FASE5_MULTILORA_Y_CLI.md) | [results/phase5/](results/phase5/phase5_eval_results.json) |
| **Fase 6** | Optimización general + GraphMemory SQLite + 28 holdouts | [FASE6_OPTIMIZACION_Y_GRAFO.md](docs/FASE6_OPTIMIZACION_Y_GRAFO.md) | [results/phase6/](results/phase6/phase6_results.json) |
| **Fase 7** | Turbo especulativo (`7B + 3 LoRAs`) + `--moe-cache-fit` (`30B`) | [FASE7_TURBO_ESPECULATIVO_Y_MOE_CACHE.md](docs/FASE7_TURBO_ESPECULATIVO_Y_MOE_CACHE.md) | [results/phase7/](results/phase7/phase7_speed_results.json) |
| **Fase 8** | `Qwen3.5` Gated-DeltaNet + `DFlash2`, ORPO-STaR y Worker `0.21 ms` | [FASE8_FRONTERA_DFLASH2_ORPO_Y_CASCADA.md](docs/FASE8_FRONTERA_DFLASH2_ORPO_Y_CASCADA.md) | [results/phase8/](results/phase8/phase8_frontier_results.json) |
| **Fase 9** | ANM-v7 Universal Core (4 familias + KV-prefix lock `23.9×`) | [FASE9_ANM_V7_UNIVERSAL_CORE.md](docs/FASE9_ANM_V7_UNIVERSAL_CORE.md) | [results/phase9/](results/phase9/phase9_universal_results.json) |
| **Fase 10** | ANM-v8 Pure: MoE Extremo (`Top-6` + `DFlash` pico `88.2 tok/s`) e Hipocampo | [FASE10_MOE_EXTREMO_TOPK_DFLASH_Y_HIPOCAMPO.md](docs/FASE10_MOE_EXTREMO_TOPK_DFLASH_Y_HIPOCAMPO.md) | [results/phase10/](results/phase10/phase10_extreme_moe_results.json) |
| **Fase 11A** | `DFlash p-min=0.55` (`77.3%` acc), `q4_0` vs `iq4_nl`, Tool REPL, Scorecards | [FASE11A_SPEC_GATE_GRAFO_Y_SCORECARDS.md](docs/FASE11A_SPEC_GATE_GRAFO_Y_SCORECARDS.md) | [results/phase11/](results/phase11/phase11a_results.json) |
| **Fases 11B–13** | Stock PC vs `32K`, Acantilado `4.1 GiB`, 3-Niveles `18.6 GB` NVMe y Empaquetado | [FASE11B_12_13_PINNING_3NIVELES_Y_EMPAQUETADO.md](docs/FASE11B_12_13_PINNING_3NIVELES_Y_EMPAQUETADO.md) | [phase11b_context_and_stock.json](results/phase11/phase11b_context_and_stock.json) · [phase12_three_tier_nvme.json](results/phase12/phase12_three_tier_nvme.json) |
| **RFC C++** | Parche Layer-Adaptive Top-K para `llama.cpp` | [RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md](docs/RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md) | — |

---

## Estructura del Proyecto
- `anm/core/` — Runtime limpio universal (`registry.py`, `backend.py`, `memory.py`, `sandbox.py`, `router.py`, `agent.py`, `server.py`).
- `anm/` — CLI (`__main__.py`), generador de scorecards (`scorecard.py`), grafo (`graph_memory.py`), física Roofline (`roofline.py`), cuantización y gestor de memoria.
- `experiments/` — Todos los scripts reproducibles de benchmarks y entrenamiento de Fases 1–12.
- `docs/` — Informes científicos completos por fase y RFCs.
- `results/` — Todos los JSON de benchmarks, datasets STaR/ORPO y tarjetas PNG en `results/scorecards/`.
- `tests/` — Suite automatizada `unittest`.
