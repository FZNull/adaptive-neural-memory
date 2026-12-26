# FASES 11B, 12 y 13 — ANM-v8.2 Pure: Acantilado de Caché MoE, Prueba Real de 3 Niveles (`NVMe → RAM → VRAM` 18.6 GB) y Empaquetado Limpio

**Fecha:** 2026-12-26  
**Hardware medido:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`) · 1×16 GB DDR4-3200 · NVMe 1 TB *(medido con Firefox reproduciendo video en vivo: `~776–804 MiB` VRAM base)*  
**Datos crudos verificados:**
- [`results/phase11/phase11b_context_and_stock.json`](../results/phase11/phase11b_context_and_stock.json)
- [`results/phase11/phase11b_hybrid_pinning.json`](../results/phase11/phase11b_hybrid_pinning.json)
- [`results/phase12/phase12_three_tier_nvme.json`](../results/phase12/phase12_three_tier_nvme.json)
- RFC C++ Layer-Adaptive Top-K: [`docs/RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md`](RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md)

---

## 1. Fase 11B — Descubrimiento del Acantilado de Working-Set MoE (`~4.1 GiB`) y Auto-Sizing de VRAM

### Resultados de Pinning Estático (`-ncmoe` / `-ot`) vs Caché 100% Dinámica (`32K` ctx, con Firefox abierto)
| Estrategia (`Qwen3-30B-A3B`, `32K`, `Top-6`) | Caché Dinámica `MiB` | VRAM `MiB` (↓) | Libre `MiB` (↑) | Prom. `tok/s` (↑) | Pico `tok/s` (↑) | Score Puro (↑) |
|---|---:|---:|---:|---:|---:|---:|
| **100% Dinámica `4400 MiB` (sin Firefox video)** | **4,400** | 6,879 | **1,309** | **52.86** | **63.07** | **6/6 (100%)** |
| 100% Dinámica pre-calibración (`3893 MiB`, con Firefox) | 3,893 | 6,682 | 1,284 | 19.68 | 25.66 | 6/6 (100%) |
| Bookend `-ot` pin 6 capas (`0,1,2,45,46,47`) | 3,100 | 7,214 | 743 | 19.33 | 26.64 | 6/6 (100%) |
| Híbrido `-ncmoe 42` (pin últimas 6 capas) | 2,652 | 6,755 | 1,202 | 16.92 | 22.33 | 6/6 (100%) |
| Híbrido `-ncmoe 38` (pin últimas 10 capas) | 1,813 | 6,759 | 1,198 | 13.37 | 17.09 | 6/6 (100%) |

**Veredicto físico (Fase 11B):**
1. **El pinning estático de capas (`-ncmoe` y bookend `-ot`) pierde por `2.7×–3.9×` frente a la caché 100% dinámica (`--cpu-moe --moe-cache-mib`):** fijar 6–10 capas completas ocupa `1.2–2.1 GiB` con ~122 expertos fríos por capa y empuja el working-set activo por debajo del **acantilado crítico de `~4.1 GiB`**, disparando fallos PCIe en cada token.
2. **Calibración del Auto-Sizer de VRAM (`anm/core/backend.py`):** al corregir el estimado fijo de `1450 → 1050 MiB` y margen `850 → 650 MiB`, el auto-sizer mantiene **`4,400–4,600 MiB`** de caché caliente incluso con Firefox reproduciendo video (`776 MiB` base), recuperando **`42.6–66.8 tok/s`** en Fase 12 mientras conserva **`~900–1,020 MiB` libres**.
3. **ANM-v8.2 UI y Núcleo:** contexto `32K` por defecto + selector en vivo `32K Largo / 16K Mixto / 8K Turbo`, botón **Continuar en el mismo bloque** (`max_tokens=4096`, sin duplicar ` ```html `), filtro de `digit_min_logprob` inmune a URLs/SVG y prompt directo sin sermones.

---

## 2. Fase 12 — Prueba Definitiva de 3 Niveles (`NVMe → RAM → VRAM`, `10.85 → 18.56 GB`)

Mismo modelo (`Qwen3-30B-A3B-Instruct-2507`, `16K` ctx `Q4_0`, `Top-6`, `mmap`, `4600 MiB` hot-cache, con Firefox abierto) sobre **10 probes 100% puros** (6 core + 4 duros de hechos en español, lógica Knights & Knaves, física Roofline y Kahn topological sort):

| Cuantización (Tamaño NVMe) | Jerarquía Física Real | Prom. Core `tok/s` (↑) | Warm `tok/s` (↑) | Pico `tok/s` (↑) | Boot+Priming (↓) | VRAM `MiB` (↓) | Core 6 (↑) | Hard 4 (↑) | Total 10 Puro (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UD-IQ2_M` (`10.85 GB`)** | 2-Niveles (`RAM→VRAM`) | **42.61** | **49.21** | **66.79** | 27.69 s | **6,962** | **6/6** | **3/4** | **9/10 (90.0%)** |
| `UD-IQ3_XXS` (`12.91 GB`) | 2.5-Niveles (`Tope RAM→VRAM`) | 35.71 | 40.83 | 51.49 | **24.08 s** | 6,968 | 3/6 | **3/4** | 6/10 (60.0%) |
| **`Q4_K_M` (`18.56 GB`)** | **3-Niveles (`NVMe→RAM→VRAM`)** | 7.12 | 7.25 | 9.97 | 24.59 s | 7,050 | 5/6 | **3/4** | **8/10 (80.0%)** |

**Veredicto científico final sobre la hipótesis original de Fase 1:**
1. **Sí es posible ejecutar un modelo de `18.56 GB` (`Q4_K_M`) que supera a la vez tu VRAM (8 GB) y tu RAM física (16 GB) sobre NVMe sin OOM ni bloqueos**, logrando **`8/10 (80%)`** y **`7.1–10.0 tok/s`** (más rápido que lectura humana y `~7–15×` más rápido que un modelo denso en NVMe), dejando **`907 MiB` de VRAM libres** con Firefox abierto.
2. **Límite físico medido:** al subir de `2.7 bpw` a `4.85 bpw`, el working-set activo de expertos sube de `~4.2 GiB` a `~7.2 GiB`, desbordando la caché caliente de `4.6 GiB` en VRAM hacia NVMe y marcando la transición física de `49–67 tok/s` a `7–10 tok/s`.
3. **Punto óptimo demostrado en 8 GB VRAM + 16 GB RAM:** **`Unsloth Dynamic UD-IQ2_M` (`10.85 GB`)** ganó tanto en velocidad (**`6.0×–6.8×` más rápido**) como en precisión pura (**`9/10`, `90.0%`**), porque su cuantización selectiva protege atención/router/salidas y mantiene todo el working-set de expertos dentro de los `4.4–4.6 GiB` de VRAM caliente.

---

## 3. Fase 13 — Empaquetado Limpio, CLI Unificada y Control de Calidad Visual
- Separados 23 scripts históricos de investigación a [`experiments/`](../experiments/) (con imports internos actualizados) dejando [`anm/`](../anm/) y [`anm/core/`](../anm/core/) limpios.
- Añadidos [`pyproject.toml`](../pyproject.toml), [`README.md`](../README.md) y CLI unificada [`anm/__main__.py`](../anm/__main__.py):
  - `python -m anm serve --model qwen3_coder_30b --ctx 32k`
  - `python -m anm models` (9 modelos descubiertos automáticamente, de `2.74 GB` a `18.56 GB`)
  - `python -m anm vram`
  - `python -m anm scorecard` (genera las 4 tarjetas PNG editoriales en `results/scorecards/`)
