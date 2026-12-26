# FASE 11A — ANM-v8.1 Pure Core: Especulación Filtrada (`p-min 0.55`), KV `q4_0` vs `iq4_nl`, Tool Reflexivo REPL, Grafo Hipocampo y Scorecards PNG

**Fecha:** 2026-12-26  
**Hardware:** AMD Ryzen 5 5500 · NVIDIA RTX 4060 8 GB (`8,188 MiB`) · 1×16 GB DDR4-3200 · NVMe 1 TB  
**Datos crudos:** [`results/phase11/phase11a_results.json`](../results/phase11/phase11a_results.json)  
**Scorecards PNG:** [`results/scorecards/anm_30b_evolution_scorecard.png`](../results/scorecards/anm_30b_evolution_scorecard.png) · [`results/scorecards/anm_fleet_quality_scorecard.png`](../results/scorecards/anm_fleet_quality_scorecard.png)  
**Pruebas unitarias:** `tests/test_anm.py` — **15/15 OK (`2.147 s`)**

---

## 1. Cambios de Ingeniería Aplicados (ANM-v8.1 Pure)

1. **Techos de generación + Continuación:** `max_tokens` subido a `3072` (código) / `2048` (chat) / `3584` (pensamiento); captura real de `finish_reason` (`length` vs `stop`) con botón **"Continuar"** en la UI.
2. **Eliminación de contaminación del `system_prompt`:** prompt del sistema único, neutro y estable en `anm/core/agent.py` (mantiene KV-prefix cache sin forzar Python en preguntas normales o HTML).
3. **Renderizador Markdown completo en streaming (`anm/core/server.py`):** soporta bloques ` ``` ` abiertos durante el stream o truncados, encabezados, tablas, listas, citas, botón **Copiar** y botón **Detener** (`/api/abort`).
4. **Tool-Calling reflexivo 100% puro (`<run_python>` + sandbox estilo REPL):** si el modelo decide invocar `<run_python>...</run_python>`, `PersistentSandbox` evalúa incluso expresiones finales sin `print()` (como `3787443 * 342` → `1295305506`) y devuelve la salida real para que el modelo redacte una única respuesta sin contradicciones.
5. **Confianza epistémica calibrada por dominio + entropía en dígitos (`digit_min_logprob`):** detecta dígitos alucinados (`-2.12`) sin falsos positivos en prosa abierta en español.
6. **Hipocampo conectado a `GraphMemory` SQLite + `CancelHandle` por socket:** persistencia real de conocimiento entre sesiones (`26` nodos / `49` aristas) y consolidación por turnos o por tamaño en caracteres (`>12,000` chars).
7. **Generador automático de Scorecards PNG (`anm/scorecard.py`):** renderiza tablas editoriales supersampleadas 2× directamente desde los JSON verificados.

---

## 2. Resultados Medidos en GPU Real

### Exp 11.1 — Barrido de `--spec-draft-p-min` + `--spec-draft-n-ubatch 64` en `Qwen3-Coder-30B-A3B` (`10.84 GB`)
| Configuración | Prom. Global `tok/s` (↑) | Código `P1–P3` (↑) | Prosa ES `P4–P6` (↑) | Pico `tok/s` (↑) | Acept. DFlash (↑) | Tiempo `s` (↓) | VRAM `MiB` (↓) | Score Puro (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `5300 MiB`, `K6`, sin DFlash | 57.71 | 49.87 | **65.54** | 70.57 | — | 28.11 | 7,026 | **5/6 (83.3%)** |
| `4900 MiB`, `K6`, DFlash `p=0.00`, `ub=64` | 57.42 | 67.39 | 47.44 | 76.16 | 33.5% | 21.63 | **7,015** | 4/6 (66.7%) |
| `4900 MiB`, `K6`, DFlash `p=0.35`, `ub=64` | 60.30 | 72.30 | 48.31 | **85.02** | 58.3% | 20.89 | 7,029 | 3/6 (50.0%) |
| **`4900 MiB`, `K6`, DFlash `p=0.55`, `ub=64` (GANADOR)** | **64.98** | **73.57** | **56.38** | 83.41 | **77.3%** | **19.71** | 7,018 | 4/6 (66.7%) |

- **`p-min=0.55`** redujo los borradores desperdiciados en prosa española `11.3×` (`664 → 59` en `P4_es_ecuador`), acelerando la prosa en español **`+40.4%`** (`35.9 → 50.5 tok/s`) y elevando la aceptación global de **`33.5% → 77.3%`** con **`1,170 MiB` de VRAM libres** para Windows/navegador.

### Exp 11.2 — `Qwen3-30B-A3B` (`5300 MiB`, `Top-6`): KV `q4_0` vs `iq4_nl` + App HTML 3,072 tokens
| KV Cache | Prom. `tok/s` (↑) | Código (↑) | Prosa ES (↑) | HTML 3,072 tok `tok/s` (↑) | VRAM `MiB` (↓) | Score Puro 6 Probes (↑) |
|---|---:|---:|---:|---:|---:|---:|
| **`q4_0` (GANADOR)** | **54.30** | **58.24** | **50.36** | **72.73** | 7,014 | **6/6 (100.0%)** |
| `iq4_nl` (DESCARTADO) | 32.68 | 33.18 | 32.19 | 10.22 (`7.1×` más lento) | 7,012 | 4/6 (66.7%) |

- **Resultado negativo crítico:** `iq4_nl` pierde el fast-path CUDA de Flash Attention en secuencias largas (`10.22 tok/s` a 3k tokens vs `72.73 tok/s` en `q4_0`) y degrada la calidad (`6/6 → 4/6`). Mantener siempre **`q4_0`**.

### Exp 11.3 — Cancelación por Socket, Grafo Hipocampo y Tool Reflexivo Puro
- **Grafo SQLite persistente:** `0 → 26 nodos, 49 aristas`, recuperación cross-session verificada (`1` hit exacto).
- **Cancelación cooperativa:** bajó de **`410.16 ms → 265.15 ms`** (`-35.4%`; el socket cierra inmediato pero `llama-server` demora ~260 ms en soltar el slot CUDA).
- **Tool reflexivo `<run_python>` (tras fix REPL):** en `3787443 * 342`, el modelo invocó `<run_python>3787443 * 342</run_python>`, recibió `1295305506` en `74.2 ms`, y respondió en una sola frase exacta sin contradicciones (*"El resultado exacto de multiplicar 3787443 por 342 es 1295305506."*, confianza **`Alta`**).

---

## 3. Recordatorio de Próximos Ejes Pendientes (Roadmap Acordado)
1. **Fase 11B (Eje 1.2 + 1.3 — Velocidad pura / Contribución original):** híbrido `-ncmoe` / `-ot` + parche propio **Layer-Adaptive Top-K** en `llama.cpp` (K=8 en capas críticas de entrada/salida, K=4/5 en capas medias).
2. **Fase 12 (Eje 2 — Frontera de Inteligencia y Memoria 3 Niveles):** evaluar `Qwen3-30B-A3B` en `IQ3_XXS`/`Q3_K_S` (~13–14.5 GB) y probar un MoE `>20 GB` desde NVMe (`VRAM ← RAM ← NVMe`) en 8 GB VRAM + 16 GB RAM.
3. **Fase 13 (Eje 4 — Empaquetado limpio):** separar scripts históricos a `experiments/` y dejar `anm/core/` instalable como CLI/servidor OpenAI limpio.
