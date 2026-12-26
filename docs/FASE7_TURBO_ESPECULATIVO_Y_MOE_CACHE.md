# ANM-v5 (Fase 7) — Velocidad Brutal (`111 tok/s` en 7B + `59 tok/s` en 30B MoE) sobre RTX 4060 8 GB

**Fecha:** 2026-12-26  
**Hardware evaluado:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel · GIGABYTE G325E1TB 1 TB NVMe  
**Meta de Fase 7:** Romper la pared física del decode 1-token (`52.2 tok/s` en 7B y `21–29 tok/s` en 30B-A3B) combinando **Decodificación Especulativa Híbrida (`ngram-cache` + `Qwen2.5-Coder-0.5B`)** con los 3 LoRAs GGUF en caliente, **Caché Dinámica de Expertos Calientes en VRAM (`--moe-cache-mib` / `--moe-cache-fit`)** en el 30B-A3B, y re-entrenamiento compuesto `systems_v2` con `masked-lm_head`.

---

## 1. Exp 7.1 — Rompiendo el techo de `52 tok/s` en `Qwen2.5-7B + 3 LoRAs` (100% lossless)

Todas las corridas mantienen los **3 adaptadores LoRA GGUF residentes simultáneamente**, caché KV `Q8_0` y 4 hilos CPU.

> Convención: **`↑ Más es mejor`** · **`↓ Menos es mejor`**.

| Configuración (`Qwen2.5-7B-Q4_K_M` + 3 LoRAs) | 6 probes (`tok/s`) `↑` | Tiempo 6 probes `↓` | VRAM usada `↓` | VRAM libre `↑` | Aceptación draft `↑` | Exactitud `↑` |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Fase 6 (sin especulación) | `50.39 tok/s` | `21.25 s` | `4,861 MiB` | `3,327 MiB` | — | `6/6 (100%)` |
| **`ngram-cache` (`0 MB` VRAM extra!)** | **`73.83 tok/s`** (`1.47×`) | `14.67 s` | **`4,853 MiB`** | **`3,335 MiB`** | `36.1%` | `6/6 (100%)` |
| `draft-simple` (`Qwen2.5-Coder-0.5B-Q4_K_M`) | **`88.36 tok/s`** (`1.75×`) | `12.47 s` | `5,257 MiB` | `2,931 MiB` | `70.8%` | `6/6 (100%)` |
| **Híbrido `ngram-cache,draft-simple` (`n=10`)** | **`88.60 tok/s`** (`1.76×`) | **`12.43 s`** | `5,256 MiB` | `2,932 MiB` | `52.9%` | `6/6 (100%)` |

### Exp 7.1b — Suite Completa de 12 Problemas (`suite_12`) con el Ganador Turbo

| Versión ANM | Exactitud `suite_12` `↑` | Velocidad promedio `↑` | Pico medido `↑` | Tiempo total `suite_12` `↓` | VRAM `↓` |
|---|---:|---:|---:|---:|---:|
| Baseline 7B 1-shot (Fase 2) | `0/12 (0.0%)` | `52.7 tok/s` | — | `101.20 s` *(falla todo)* | `4,980 MiB` |
| Fase 5 (Multi-LoRA sin parches) | `10/12 (83.3%)` | `52.25 tok/s` | `54.0 tok/s` | `169.87 s` | `4,896 MiB` |
| Fase 6 (ANM-v4 Light) | `12/12 (100.0%)` | `51.02 tok/s` | `52.4 tok/s` | `74.05 s` | `4,867 MiB` |
| **Fase 7 (ANM-v5 Turbo: `ngram-cache + Coder-0.5B`)** | **`12/12 (100.0%)`** | **`111.37 tok/s`** | **`174.51 tok/s`** *(M3)* | **`36.75 s`** (`2.02×` vs F6 · `4.62×` vs F5) | **`5,258 MiB`** (`2.86 GB` libres) |

**Hallazgos clave:**
- `llama.cpp` soporta **especulación híbrida (`ngram-cache,draft-simple`) simultáneamente con hot-swapping de los 3 LoRAs GGUF** sin degradar ni 1 solo dígito (`12/12 = 100.0%`).
- En los pases de auditoría y reconciliación (`M1`: `144.49 tok/s`, `M3`: `174.51 tok/s`, `S1`: `141.48 tok/s`), `ngram-cache` reutiliza fragmentos de código del intento 1 con coste `0 MB` VRAM, multiplicando la velocidad efectiva del borrador neuronal.

---

## 2. Exp 7.2 — Turbo en `Qwen3-30B-A3B` (30B MoE en 8 GB VRAM): `--moe-cache-fit` vs Offloading Estático y la Paradoja Especulativa MoE

| Configuración (`Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M`, 10.85 GB) | Velocidad decode `↑` | Pico medido `↑` | Tiempo 3 tareas (768 tok) `↓` | VRAM usada `↓` | VRAM libre `↑` | Aceptación draft |
|---|---:|---:|---:|---:|---:|---:|
| Fase 3 estático (`-ncmoe 32`, baseline) | `21.69 tok/s` | — | `42.25 s` | `4,890 MiB` | `3,298 MiB` | — |
| **Dinámico `--moe-cache-mib 3200 --moe-cache-cpu-share 0.4`** | **`40.00 tok/s`** (`1.84×`) | `42.07 tok/s` | `22.81 s` | **`4,796 MiB`** *(menos VRAM!)* | **`3,392 MiB`** | — |
| **Dinámico `--moe-cache-fit` (Auto Hot-Expert Cache)** | **`59.06 tok/s`** (`2.72×`) | **`61.56 tok/s`** *(Dijkstra)* | **`14.80 s`** | `6,478 MiB` | `1,710 MiB` | — |
| Estático `-ncmoe 32` + `Qwen3-0.6B` draft (`n=6`) | `15.12 tok/s` (`0.70×`) | `15.74 tok/s` | `55.92 s` | `5,449 MiB` | `2,739 MiB` | `50.7%` |
| Dinámico `--moe-cache-mib 3000` + `Qwen3-0.6B` draft (`n=6`) | `30.06 tok/s` (`0.75×` vs 40) | `35.06 tok/s` | `30.25 s` | `5,156 MiB` | `3,032 MiB` | `49.4%` |
| Estático `-ncmoe 32` + `Qwen3-Coder-30B-A3B-DFlash` (`287 MB`) | `4.13 tok/s` | `4.44 tok/s` | `190.21 s` | `5,390 MiB` | `2,798 MiB` | `2.8%` |

### Dos leyes físicas demostradas empíricamente (resultados negativos valiosos):
1. **Validación definitiva de la Hipótesis 1/2 original (Caché Dinámica de Expertos Calientes):** En una GPU de 8 GB con un modelo MoE de 30B, **`--moe-cache-fit` alcanzó `59.06 tok/s` (pico `61.56 tok/s`)** — **`2.72×` más rápido** que el offloading estático por capas y **más rápido que un 7B denso normal (`50.4 tok/s`)**. Incluso en modo ultra-ligero (`4,796 MiB` VRAM, `3.31 GB` libres), `--moe-cache-mib 3200` casi duplicó la velocidad (`21.69 → 40.00 tok/s`) usando **menos VRAM**.
2. **La Paradoja Especulativa en MoE con Offload CPU:** Aunque `Qwen3-0.6B` tuvo una buena tasa de aceptación (`49.4%–50.7%`), **redujo la velocidad** (`21.69 → 15.12` y `40.0 → 30.06 tok/s`) porque verificar 6 tokens en paralelo activa la **unión de expertos distintos** en las capas en CPU (`~25–38` expertos por capa en lugar de `8`), multiplicando por `3–4×` el tráfico en DDR4 single-channel. Por tanto:
   - **7B denso residente en VRAM → Speculative Decoding reina (`50.4 → 111.4 tok/s`).**
   - **30B MoE híbrido VRAM/RAM → Dynamic Hot-Expert Cache (`--moe-cache-fit`) reina (`21.7 → 59.1 tok/s`) sin borrador neuronal.**
3. **Estricta dependencia de checkpoint en DFlash:** `Qwen3-Coder-30B-A3B-DFlash` obtuvo solo `2.8%` de aceptación sobre `Qwen3-30B-A3B-Instruct-2507` porque los borradores por estados ocultos (DFlash / EAGLE-3) dependen del espacio latente exacto del checkpoint con el que fueron entrenados (se requiere el par exacto `Instruct-2507-DFlash` o el target `Qwen3-Coder-30B-A3B`).

---

## 3. Exp 7.3 — Entrenamiento `systems_v2` (68 ejemplos compuestos) y Compuerta de Regresión

Entrenado con `masked-lm_head` (`anm/phase7_systems_v2.py`, 3 épocas = 51 pasos, `rank=16`, `alpha=32`):
- **Tiempo total:** `159.66 s` (`3.13 s/paso`, 0% WDDM spill) · **Pico VRAM:** `5,857.7 MiB` asignada / `6,344.0 MiB` reservada (`1.84 GB` libres).
- **Resultados en compuerta estricta (`results/phase7/systems_v2_gate_results.json`):**
  - **12 holdouts inéditos `systems` (`pass@1`):** subió de **`9/12 (75.0%)` → `10/12 (83.3%)`** (nuevo récord histórico, logrando `98–119 tok/s` en los holdouts!).
  - **Tareas compuestas inéditas:** subió de **`0/2` → `1/2`** (`COMP_1_csv_roofline = 27.22` exacto en 1 intento; `COMP_2_json_lru_cost = 640` vs `576`).
  - **Decisión honesta de la compuerta:** `REJECT_V2` para promoción automática (la regla exigía `2/2` compuestos). Se conserva el artefacto experimental `models/loras/anm_roofline_v2_r16.gguf` (`19.26 MiB`) y `anm/cli.py` mantiene el adaptador promovido `anm_roofline_star_r16.gguf` hasta entrenar con 2 épocas + mayor variedad de secuencias LRU JSON (evitando sobreajuste a `loss=0.0002`).

---

## 4. Artefactos de Fase 7

- Resultados medidos: `results/phase7/phase7_speed_results.json`, `results/phase7/systems_v2_train_metrics.json`, `results/phase7/systems_v2_gate_results.json`
- Código actualizado: `anm/llm_backend.py`, `anm/phase7_speed_benchmark.py`, `anm/phase7_systems_v2.py`, `anm/cli.py`, `tests/test_anm.py`
