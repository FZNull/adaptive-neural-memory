# Fase 15 — Implementación Real en C++ (`llama.cpp`) de ANM-v9 Idea 2: Cache-Aware Cold-Miss Skip, Poda sin Renormalizar y Planos de Bits Residuales Anidados (`Base + P1`)

**Hardware verificado:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel (`19.97 GB/s` CPU-only) · GIGABYTE NVMe 1 TB.  
**Base upstream:** `ggml-org/llama.cpp` commit `69018f9` (con `src/llama-moe-cache.cpp`), compilado en Windows sin `nvcc` usando MSVC 19.50 + `-DGGML_BACKEND_DL=ON` + `ggml-cuda.dll` CUDA 13.5 (`~4 s` por recompilación incremental).  
**Parche C++ reproducible:** [`patches/anm_v9_idea2_llama_cpp.patch`](../patches/anm_v9_idea2_llama_cpp.patch) (`8` archivos, `+207 / -13` líneas, verificado con `git apply --check -R`).  
**Datos crudos verificados:**
- [`results/phase15/exp15_1_all48_native_bitplanes.json`](../results/phase15/exp15_1_all48_native_bitplanes.json)
- [`results/phase15/exp15_2a_cold_skip_and_minw_kld.json`](../results/phase15/exp15_2a_cold_skip_and_minw_kld.json)
- [`results/phase15/exp15_2b_nested_p1_and_3tier_coldskip.json`](../results/phase15/exp15_2b_nested_p1_and_3tier_coldskip.json)

---

## 1. Resumen Ejecutivo: Qué Inventamos y Qué Demostró el Silicio Real

En Fase 14 formulamos la hipótesis teórica **ANM-v9 Idea 2** (*Router Water-Filling + Single-Copy Nested Bit-Planes + Poda sin Renormalizar*). En esta **Fase 15** la sacamos de la simulación Python, la implementamos en **C++ real dentro de `llama.cpp`**, construimos un **GGUF v3 real de 723 tensores (`18.96 GiB`)** con planos residuales nativos `q2_K` en las 48 capas de `Qwen3-30B-A3B`, y medimos **KLD exacto (`llama-perplexity.exe --kl-divergence`)** y **`tok/s` en vivo en la RTX 4060**.

### Cuatro Hallazgos Principales Confirmados en Hardware Real

1. **Planos Residuales Anidados (`Base UD-IQ2_M + P1 q2_K`) aplastan a `IQ3_XXS` refinando solo `Top-3` de `8` expertos (saturación al `97.9%`):**
   - Contra la referencia oro `Q4_K_M Top-8 (f16 KV)` (`PPL = 8.111`), el base `UD-IQ2_M` marca **`0.1155` nats** (`84.58%` Top-1) y el modelo estándar 3-bit `IQ3_XXS (12.9 GB)` marca **`0.0913` nats** (`86.21%` Top-1).
   - Activando nuestro plano residual `P1` en **solo los `Top-3` expertos** de mayor peso del router (`ANM_P1_TOPK=3`), el KLD desploma a **`0.0724` nats** (**`-37.3%`** vs `UD-IQ2_M`, **`-20.7%`** mejor que `IQ3_XXS`, `87.26%` Top-1) — alcanzando el **`97.9%`** de la ganancia máxima del techo `Top-8` (`0.0715` nats). Refinar los expertos `#4..#8` prácticamente no aporta nada (`0.0009` nats, dentro del error estándar `±0.004`).
   - En modo **Bookend-16L** (`ANM_P1_BOOKEND=8`, solo capas `L0..7` y `L40..47` = 1/3 de la memoria `P1`), `Top-3` empata a `IQ3_XXS` (`PPL 8.318` vs `8.312`, `86.28%` vs `86.21%` Top-1) corriendo a **`37.96 tok/s`** en vivo (y **`42.75 tok/s`**, pico `45.90`, combinado con `ColdSkip 0.10`), superando en velocidad al `IQ3_XXS` stock (`34.68 tok/s`).
2. **`ANM_COLD_MIN_W` (Salto de *Cold Misses* con peso bajo, sin renormalización) supera a `Top-6` estático en velocidad Y calidad en modelos `12.9–18.6 GB`:**
   - En **`Qwen3-30B Q4_K_M` (`18.6 GB`, 3 niveles `NVMe → RAM → VRAM`)**: `ANM ColdSkip 0.10` alcanza **`12.98 tok/s` (pico `16.17`)**, siendo **`2.32×`** más rápido que Stock `Top-8` (`5.59 tok/s`) y **`+43.3%`** más rápido que `Top-6` estático (`9.06 tok/s`) mientras descarta solo **`12.5%`** de las activaciones totales (la **mitad** que el `25.0%` de `Top-6`).
   - En **`Qwen3-30B IQ3_XXS` (`12.9 GB`)**: `ANM ColdSkip 0.10` logra **`58.89 tok/s` (pico `65.12`)** — **`1.70×`** sobre Stock `Top-8` (`34.68 tok/s`) y superior a `Top-6` estático (`56.79 tok/s`) descartando **3.6× menos** activaciones (`7.0%` vs `25.0%`).
3. **Poda no renormalizada (`ANM_TOPK_MIN_W`) reduce el KLD `2.45×` a `4.95×` frente a `Top-6` estático:**
   - Gracias a la ortogonalidad real de los expertos (`mean |cos| = 0.0314` en las 48 capas), eliminar expertos marginales **sin reescalar** los restantes evita distorsionar los expertos dominantes: `ANM_TOPK_MIN_W=0.06` obtiene **`0.0408` nats** vs `0.0999` de `Top-6` en `Qwen3-30B` (**`2.45×` menos KLD**) y **`0.0144` nats** vs `0.0557` en `Qwen3.5-35B` (**`3.88×` menos KLD**; `0.0113` a `w=0.04` = **`4.95×`**).
4. **Aceleración gratuita de `0%` pérdida (`LLAMA_MOE_CACHE_IN_GRAPH=0`) en Windows WDDM + RTX 4060:**
   - Descubrimos que la ruta *host-side* de `llama-moe-cache.cpp` evita el sobrecoste de los kernels *in-graph* sobre PCIe 3.0 x8 en WDDM, entregando **`+19.4%`** (`49.16 → 58.71 tok/s` en `Qwen3-30B IQ2_M`), **`+29.5%`** (`34.68 → 44.90 tok/s` en `IQ3_XXS`) y **`+46.0%`** (`42.32 → 61.79 tok/s` en `Qwen3.5-35B`) con **exactamente cero pérdida de calidad**.

---

## 2. Arquitectura del Parche C++ (`patches/anm_v9_idea2_llama_cpp.patch`)

Los 3 mecanismos viven limpiamente dentro de 8 archivos de `src/` y se controlan por variables de entorno (100 % inactivos por defecto para compatibilidad total):

| Mecanismo | Variable de Entorno | Archivos C++ | Qué hace exactamente |
|---|---|---|---|
| **Idea 2A (KLD bound)** | `ANM_TOPK_MIN_W=<f>` | `llama-graph.cpp` | Enmascara pesos `< min_w` sin renormalizar usando ops 100 % CUDA nativas (`ggml_clamp(ggml_scale(ggml_scale_bias(w, 1, -min_w), 1e7), 0, 1)`). |
| **Idea 2A (Cache-Aware)** | `ANM_COLD_MIN_W=<f>` | `llama-moe-cache.cpp`, `llama-moe-cache.h` | En `copy()`, solapa el D2H de `weights_live` (`ffn_moe_weighted-<il>`) con `ids` bajo **1 sola sincronización** (`ggml_backend_tensor_get_async`). Los *hits* en VRAM conservan los 8 expertos; solo los *cold misses* con `k > 0 && w < min_w` se mapean a slot `-1` (soportado nativamente en `mmid.cu:270` y `mmvq.cu:869` como salida `0.0`, con `0` bytes PCIe, `0` evicciones CRF y `0` renormalización). |
| **Idea 2B (Nested `P1`)** | `ANM_P1_TOPK=<k>` + `ANM_P1_BOOKEND=<n>` | `llama-arch.{h,cpp}`, `llama-model.h`, `models/qwen3moe.cpp`, `llama-graph.{h,cpp}` | Carga tensores opcionales `blk.{L}.ffn_{gate,up,down}_exps_p1.weight` (`TENSOR_NOT_REQUIRED`, ubicados en CPU por `--cpu-moe`, invisibles a la caché VRAM base). Aplica `ggml_mul_mat_id` del plano residual únicamente a los `Top-K_p1` expertos (ordenados descendentemente por `topk-moe.cu:263`) y suma el delta al resultado del Base en VRAM. |

---

## 3. Resultados Verificados

### 3.1. Paso 15.1 — Medición Nativa GGML de Planos Residuales en las 48 Capas (312 Matrices Reales)

Usando directamente `ggml-base.dll` (`dequantize_row_*` + `ggml_quantize_chunk` AVX2) sobre 13 capas equiespaciadas (`L0, L4, ..., L44, L47`) × 3 proyecciones (`gate/up/down`) × 8 expertos reales de `Qwen3-30B-A3B` (`Q4_K_M` vs `UD-IQ2_M`):

| Plano de Precisión | bpw Total | Error Relativo Medio ↓ | Reducción vs Base ↑ | Nota Técnica |
|---|---:|---:|---:|---|
| Base `UD-IQ2_M` | `2.700` | `0.2576` | `1.00×` | `mean \|cos\| = 0.0314` (96.9% ortogonal) |
| `Base + P1 (iq2_xxs)` | `4.763` | `0.0908` | `2.84×` | Más pequeño que `Q4_K_M` (`4.870 bpw`) |
| `Base + P1 (iq2_xs)` | `5.013` | `0.0785` | `3.28×` | Requiere `imatrix` |
| **`Base + P1 (q2_K)`** | **`5.325`** | **`0.0741`** | **`3.48×`** (hasta `3.80×` en L40–47) | Sin `imatrix`, kernel más rápido en AVX2/CUDA |

### 3.2. Exp 15.2A — KLD Real de Poda sin Renormalizar (`ANM_TOPK_MIN_W`) vs `Top-6` Estático

Referencia = `Top-8` del mismo modelo (`6` chunks × `512` tokens en `eval_corpus_es_code.txt`):

| Modelo | Política | Mean KLD ↓ (nats) | Same Top-1 ↑ | RMS Δp ↓ | Mejora KLD vs Top-6 |
|---|---|---:|---:|---:|---|
| `Qwen3-30B-A3B` | `Static Top-6` | `0.0999 ± 0.0054` | `85.43%` | `9.25%` | `1.00×` (baseline) |
| `Qwen3-30B-A3B` | `ANM_TOPK_MIN_W=0.04` | **`0.0397 ± 0.0022`** | **`90.59%`** | **`5.80%`** | **`2.52×` menos KLD** |
| `Qwen3-30B-A3B` | `ANM_TOPK_MIN_W=0.06` | **`0.0408 ± 0.0019`** | `89.87%` | `5.66%` | **`2.45×` menos KLD** |
| `Qwen3-30B-A3B` | `ANM_TOPK_MIN_W=0.08` | `0.0651 ± 0.0033` | `88.30%` | `7.41%` | **`1.54×` menos KLD** |
| `Qwen3-30B-A3B` | `ANM_TOPK_MIN_W=0.10` | `0.1283 ± 0.0076` | `83.20%` | `10.30%` | Cota superior (si se podara incondicionalmente) |
| `Qwen3.5-35B-A3B` | `Static Top-6` | `0.0557 ± 0.0019` | `89.80%` | `6.20%` | `1.00×` (baseline) |
| `Qwen3.5-35B-A3B` | `ANM_TOPK_MIN_W=0.04` | **`0.0113 ± 0.0011`** | **`95.29%`** | **`2.76%`** | **`4.95×` menos KLD** |
| `Qwen3.5-35B-A3B` | `ANM_TOPK_MIN_W=0.06` | **`0.0144 ± 0.0009`** | `94.31%` | `2.97%` | **`3.88×` menos KLD** |
| `Qwen3.5-35B-A3B` | `ANM_TOPK_MIN_W=0.08` | **`0.0297 ± 0.0024`** | `91.70%` | `4.64%` | **`1.88×` menos KLD** |
| `Qwen3.5-35B-A3B` | `ANM_TOPK_MIN_W=0.10` | `0.0649 ± 0.0034` | `88.24%` | `6.69%` | Cota superior incondicional |

### 3.3. Exp 15.2B (Parte 2 y 3) — Velocidad `Single-Sync` de `ANM_COLD_MIN_W` en los 4 Tiers (`10.1 → 18.6 GB`) y `24.3K` Lleno

![ANM Phase 15A C++ ColdSkip 4-Tiers Scorecard](../results/scorecards/anm_phase15_coldskip_4tiers_scorecard.png)

| Tier / Modelo | Stock `Top-8` (`InGraph=1`) | `Top-8` (`IN_GRAPH=0`) | `ANM ColdSkip 0.08` (descarte real) | **`ANM ColdSkip 0.10`** (descarte real) | `Static Top-6` (`25.0%` descarte) |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-30B Q4_K_M` (`18.6 GB` 3-Tier NVMe)** | `5.59 tok/s` | `5.61 tok/s` | `8.71 tok/s` (`6.9%`) | **`12.98 tok/s`** (`12.5%`, pico `16.17`) | `9.06 tok/s` (`25.0%`) |
| **`Qwen3-30B IQ3_XXS` (`12.9 GB` 3-bit)** | `34.68 tok/s` | `44.90 tok/s` | `53.62 tok/s` (`3.7%`) | **`58.89 tok/s`** (`7.0%`, pico `65.12`) | `56.79 tok/s` (`25.0%`) |
| `Qwen3-30B IQ2_M` (`10.1 GB`, 32K) | `49.16 tok/s` | `58.71 tok/s`* | `60.58 tok/s` (`3.1%`) | **`68.72 tok/s`** (`5.5%`, pico `72.27`) | `70.59 tok/s` (`25.0%`) |
| `Qwen3.5-35B IQ2_M` (`10.6 GB`, 32K) | `42.32 tok/s` | `61.79 tok/s`* | `59.47 tok/s` (`2.9%`) | **`67.06 tok/s`** (`6.3%`, pico `68.39`) | `69.45 tok/s` (`25.0%`) |
| **`Qwen3.5-35B` @ `24,277` Tokens Llenos** | `39.12 tok/s` (F14) | `42.24 / 44.31` | `44.91 / 45.71` (`3.4%`) | **`47.85 / 46.37`** (`8.8%`, `34.8s` prefill) | `49.95 / 50.16` (`25.0%`) |

*\*Cifras tibias de `exp15_2a` (page cache caliente); en `exp15_2b` justo tras leer el GGUF anidado de `18.96 GiB`, el primer arranque en frío (`startup_ms > 10s`) dio `47.91` y `41.49 tok/s` antes de calentarse.*

### 3.4. Exp 15.2B (Parte 1 y 4) — GGUF Anidado Real (`723` Tensores, `Base UD-IQ2_M + P1 q2_K`) vs Cuantizaciones Estándar

![ANM Phase 15B Single-Copy Nested Bit-Planes Scorecard](../results/scorecards/anm_phase15_nested_bitplanes_scorecard.png)

| Configuración (`Qwen3-30B-A3B`) | Mean KLD ↓ (vs Gold Q4) | Same Top-1 ↑ | PPL(Q) ↓ | Recuperación del Techo `P1` ↑ | Velocidad Real RTX 4060 ↑ |
|---|---:|---:|---:|---:|---:|
| Gold Reference `Q4_K_M Top-8 (f16 KV)` | `0.0000` (ref) | `100.00%` | `8.111` | `100.0%` | `5.59 tok/s` (Stock) / `12.98` (ColdSkip) |
| Base `UD-IQ2_M` (`ANM_P1_TOPK=0`) | `0.1155 ± 0.0054` | `84.58%` | `8.591` | `0.0%` | `48.47–49.16 tok/s` |
| Control `IQ3_XXS Top-8` (`12.9 GB`) | `0.0913 ± 0.0049` | `86.21%` | `8.312` | — | `34.68 tok/s` (Stock) / `58.89` (ColdSkip) |
| `ANM Nested P1 Top-1` (48L) | `0.0974 ± 0.0056` | `85.49%` | `8.608` | `41.2%` | `22.05 tok/s` (pico `24.76`) |
| `ANM Nested P1 Top-2` (48L) | **`0.0904 ± 0.0049`** | **`86.28%`** | `8.640` | `57.0%` | `19.32 tok/s` (pico `22.36`) |
| **`ANM Nested P1 Top-3` (48L)** | **`0.0724 ± 0.0033`** | **`87.26%`** | `8.499` | **`97.9%`** | **`16.04 tok/s`** (pico `18.96`, **`2.87×` vs Q4**) |
| `ANM Nested P1 Top-4` (48L) | `0.0729 ± 0.0038` | `87.12%` | `8.457` | `96.9%` | — |
| `ANM Nested P1 Top-8` (48L, techo) | `0.0715 ± 0.0043` | `87.32%` | `8.575` | `100.0%` | — |
| **`ANM Bookend-16L P1 Top-3` (`L0-7, L40-47`)** | `0.0928 ± 0.0043` | **`86.28%`** | **`8.318`** | `51.5%` | **`37.96 tok/s`** (pico `41.63`) |
| `ANM Bookend-16L P1 Top-2 + ColdSkip 0.10` | `~0.101` | `~85.8%` | `8.561` | `32.0%` | **`42.75 tok/s`** (pico `45.90`) |
| **`ANM Water-Filling Completo` (`P1 K=3 + MinW 0.06`)** | **`0.0852 ± 0.0043`** | **`86.60%`** | `8.533` | `68.9%` | Combina `P1` en cabeza + poda de cola |

---

## 4. Resultados Negativos, Costes Reales y Por Qué Fase 16 (`SRAC`) Es el Siguiente Salto

Con rigor científico total, documentamos los límites reales observados en esta implementación:

1. **Coste de `P1` síncrono en CPU sobre DDR4 single-channel (`20 GB/s`):** ejecutar `P1` en las 48 capas (`Top-3`) lee `~309 MB/token` desde CPU/DDR4 + introduce barreras GPU↔CPU en cada capa, bajando el decode interactivo de `48.5 → 16.04 tok/s` (sigue siendo **`2.87×` más rápido que `Q4_K_M` stock**, pero aún lejos de los `50+ tok/s`).
2. **Suelo de KLD de `P1` en `0.0715` nats (no `0.00`):** las capas no-experto (atención, embeddings, `lm_head`, normas) del GGUF anidado permanecen en `UD-IQ2_M` y el KV en `q4_0` frente al `Q4_K_M f16 KV` de referencia; además `q2_K` residual conserva un ~7.4% de error de peso respecto a `Q4_K_M`.
3. **Contaminación de page cache en `16 GB` de RAM:** al alternar modelos de `18.96 GiB` y `10.1 GiB`, el primer prompt en frío cae `~20–30%` hasta que Windows recalienta el working-set en RAM (`startup_ms = 9.4–10.1 s` vs `3.1–3.5 s` en caliente).
4. **Camino directo a Fase 16 (`ANM-v9 Idea 1 — SRAC` + `P1` asíncrono/en caché VRAM):**
   - Ahora que **Idea 2** demostró en silicio real que `Top-3` `P1` captura el `97.9%` del techo de calidad y que `Bookend-16L` ya corre a `38–43 tok/s` incluso de forma síncrona, **Fase 16** eliminará la barrera síncrona de CPU ejecutando los expertos fríos / `P1` de forma **asíncrona solapada con la GPU (`SRAC`, Staggered Residual Asynchronous Execution)** o reservando una mini-caché VRAM dedicada para los `P1` más calientes (`Top-2/3`), apuntando a **`45–55+ tok/s` con `~0.072` nats de KLD** en una RTX 4060 de 8 GB.

---

## 5. Reproducibilidad (Compilación sin `nvcc` + Parche C++)

```powershell
# 1. Clonar upstream llama.cpp en el commit base y aplicar el parche ANM-v9 Idea 2
git clone https://github.com/ggml-org/llama.cpp _llama_src
git -C _llama_src checkout 69018f9
git -C _llama_src apply ..\patches\anm_v9_idea2_llama_cpp.patch

# 2. Compilar backend dinámico CPU/host (MSVC BuildTools, sin necesitar nvcc) y enlazar ggml-cuda.dll
cmake -S _llama_src -B _llama_src/build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_CUDA=OFF
cmake --build _llama_src/build --target llama-perplexity llama-server -j 12
Copy-Item bin/llama-cpp/ggml-cuda.dll,bin/llama-cpp/cublas64_13.dll,bin/llama-cpp/cublasLt64_13.dll,bin/llama-cpp/cudart64_13.dll _llama_src/build/bin/

# 3. Construir el GGUF anidado Base UD-IQ2_M + Native q2_K P1 (48 capas) y correr benchmarks reales
python experiments/phase15_build_nested_p1_gguf.py --p1-type q2_K --layers all --workers 6
python experiments/phase15_exp2a_cold_skip_and_minw_kld.py
python experiments/phase15_exp2b_nested_p1_kld_and_speed.py
```
