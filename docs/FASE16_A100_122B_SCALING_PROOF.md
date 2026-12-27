# Fase 16 — Escalado en Frontera (`122B Q4_K_M` en A100 40 GB), Auditoría Adversarial de Claude Opus (`xhigh`) y KLD Real Condicionado a Caché (`-b 1 -ub 1`)

**Hardware de escalado verificado:** `NVIDIA A100-SXM4-40GB` (`40,960 MiB`, PCIe 4.0 x16, CUDA 13.0) · `85,477 MB` Host RAM · 12 hilos Xeon · SSD GCE (`174.6 GB` libres).  
**Modelo frontera:** `unsloth/Qwen3.5-122B-A10B-GGUF` (`Q4_K_M`, **`76.54 GB`** = **`1.91×`** la VRAM de la A100, `PPL = 6.4659`).  
**Datos crudos verificados:**
- [`results/phase16/anm_a100_122b_results.json`](../results/phase16/anm_a100_122b_results.json)
- [`results/phase16/exp16_2_true_coldskip_kld_ub1.json`](../results/phase16/exp16_2_true_coldskip_kld_ub1.json)
- Parche C++ endurecido: [`patches/anm_v9_idea2_llama_cpp.patch`](../patches/anm_v9_idea2_llama_cpp.patch)
- Monografía PDF completa (10 páginas): [`docs/ANM_Arquitectura_e_Investigacion_Completa.pdf`](ANM_Arquitectura_e_Investigacion_Completa.pdf)

---

## 1. Prueba de Escalado Real en `NVIDIA A100-SXM4-40GB` (`Qwen3.5-122B-A10B Q4_K_M`, `76.54 GB`)

Se compilaron en Linux (CUDA 13.0, `SM 80`) dos binarios separados: `bin_stock/` desde `llama.cpp 69018f9` **100 % sin modificar** y `bin_anm/` aplicando nuestro parche `patches/anm_v9_idea2_llama_cpp.patch`. Todas las corridas con caché usaron `--load-mode mmap` y `28,000 MiB` de caché MoE (excepto `--moe-cache-fit`, que asignó `39,392 MiB` totales).

![ANM Phase 16 A100-40GB 122B Scaling Scorecard](../results/scorecards/anm_phase16_a100_122b_scorecard.png)

| Configuración (`Qwen3.5-122B Q4_K_M`, `76.54 GB`, `--load-mode mmap`) | Avg Decode ↑ | Warm P2-P3 ↑ | Peak ↑ | Prompt Avg ↓ | `25.4K` Lleno `T1` ↑ | VRAM | Descarte ↓ | Factor vs Stock caché igual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock --cpu-moe` (sin caché) | `3.61 tok/s` | `4.92` | `6.25` | `29.68 s` | — | `7,338 MiB` | `0.0%` | `0.42×` (`7.17×` más lento que ANM) |
| **`Stock FixedCache Top-8 (InGraph=1)`** | **`8.61 tok/s`** | `9.87` | `10.63` | `6.39 s` | — | `35,362 MiB` | `0.0%` | `1.00×` (baseline caché igual) |
| `Stock --moe-cache-fit Top-8` | `9.87 tok/s` | `12.06` | `12.76` | `12.34 s` | `6.71 tok/s` (`ndl 100%`) | `39,392 MiB` | `0.0%` | `1.15×` (+4 GB más de VRAM) |
| `Stock FixedCache Top-8 (IN_GRAPH=0)` | `10.81 tok/s` | `11.61` | `11.75` | `4.97 s` | — | `35,374 MiB` | `0.0%` | `1.26×` (+25.6% gratis en Linux) |
| `ANM ColdSkip 0.06` | `14.22 tok/s` | `15.01` | `15.46` | `2.89 s` | — | `35,374 MiB` | **`1.4%`** | `1.65×` (`1.32×` vs HostPath) |
| `ANM ColdSkip 0.08` | `16.83 tok/s` | `18.38` | `18.99` | `2.90 s` | — | `35,374 MiB` | **`4.5%`** | `1.95×` (`1.56×` vs HostPath) |
| `Static Top-6 (IN_GRAPH=0)` *(corrió después)* | `18.08 tok/s` | `20.11` | `21.64` | `2.76 s` | `13.67 tok/s` (`ndl 100%`) | `35,366 MiB` | `25.0%` | `2.10×` (`1.67×` vs HostPath) |
| **`ANM ColdSkip 0.10`** | **`25.90 tok/s`** | **`27.34`** | **`28.00`** | **`2.63 s`** | **`14.64 tok/s`** (`ndl 100%`) | `35,374 MiB` | **`9.2%`** | **`3.01×`** (`2.40×` vs HP · `+43.3%` vs Top-6) |

**Ley de escalado empírica confirmada en dos arquitecturas de hardware:** conforme crece el desborde del modelo respecto a la VRAM (`10.1 GB` en 8 GB → `12.9 GB` → `18.6 GB` → `76.54 GB` en 40 GB), la aceleración de `ANM ColdSkip 0.10` escala de `1.40× → 1.70× → 2.32× → 3.01×` (`1.17× → 1.31× → 2.31× → 2.40×` aislado frente a `HostPath`).

---

## 2. KLD Real Condicionado a Caché (`llama-perplexity -b 1 -ub 1`)

Respondiendo a la observación clave de Claude Opus `xhigh` (a `-ub 512`, `llama-moe-cache::copy()` no se ejecuta), medimos el **KLD real exacto** forzando cada token por `copy()` a **`-b 1 -ub 1`** sobre **dos arquitecturas distintas** (`4` chunks = `2,048` tokens ES+Código, misma caché VRAM de `4,600 MiB`):

| Modelo (`-b 1 -ub 1`, `4,600 MiB` VRAM) | Política | Mean KLD ↓ | Median KLD ↓ | Same Top-1 ↑ | PPL(Q) ↓ | Tiempo ↓ | Misses / Total saltados |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-35B-A3B`** (`IQ2_M`) | Ref `Top-8 (InGraph=1)` | `0.0000` (ref) | `0.0000` | `100.00%` | `8.763` | `71.3 s` | `0.0% / 0.0%` |
| `Qwen3.5-35B-A3B` | `Top-8 HostPath (IN_GRAPH=0)` | **`0.0000`** | **`0.0000`** | **`100.00%`** | `8.763` | `67.2 s` | `0.0% / 0.0%` (0 pérdida!) |
| `Qwen3.5-35B-A3B` | `Static Top-6` | `0.0654 ± 0.0040` | `0.0326` | `88.92%` | `9.083` | `52.6 s` | fijo / `25.0%` |
| `Qwen3.5-35B-A3B` | `TRUE ColdSkip 0.06` | `0.0118 ± 0.0010` | `0.0054` | `94.71%` | `8.738` | `65.2 s` | `11.3% / 0.6%` |
| `Qwen3.5-35B-A3B` | `TRUE ColdSkip 0.08` | `0.0152 ± 0.0016` | `0.0063` | `94.02%` | `8.738` | `57.3 s` | `37.7% / 2.1%` |
| **`Qwen3.5-35B-A3B`** | **`TRUE ColdSkip 0.10`** | **`0.0178 ± 0.0016`** | **`0.0080`** | **`93.53%`** | **`8.794`** | **`46.4 s`** | **`69.7% / 4.4%`** (`3.68×` ↓ KLD!) |
| **`Qwen3-30B-A3B`** (`IQ3_XXS 12.9 GB`) | Ref `Top-8 (InGraph=1)` | `0.0000` (ref) | `0.0000` | `100.00%` | `8.463` | `120.3 s` | `0.0% / 0.0%` |
| `Qwen3-30B-A3B` | `Top-8 HostPath (IN_GRAPH=0)` | **`0.0000`** | **`0.0000`** | **`100.00%`** | `8.463` | `116.3 s` | `0.0% / 0.0%` (0 pérdida!) |
| `Qwen3-30B-A3B` | `Static Top-6` | `0.0933 ± 0.0056` | `0.0424` | `87.45%` | `8.859` | `82.4 s` | fijo / `25.0%` |
| `Qwen3-30B-A3B` | `TRUE ColdSkip 0.06` | `0.0389 ± 0.0024` | `0.0164` | `92.06%` | `8.466` | `105.2 s` | `13.5% / 1.0%` |
| `Qwen3-30B-A3B` | `TRUE ColdSkip 0.08` | `0.0444 ± 0.0030` | `0.0192` | `90.98%` | `8.424` | `87.6 s` | `40.0% / 3.3%` |
| **`Qwen3-30B-A3B`** | **`TRUE ColdSkip 0.10`** | **`0.0494 ± 0.0050`** | **`0.0195`** | **`89.80%`** | **`8.535`** | **`66.8 s`** | **`66.8% / 6.2%`** (`1.89×` ↓ KLD!) |

**Veredicto irrefutable:** En ambas arquitecturas, `ANM ColdSkip 0.10` **domina en sentido de Pareto estricto a `Static Top-6`**: es simultáneamente **más rápido** (`46.4 s` vs `52.6 s` y `66.8 s` vs `82.4 s`) y presenta **`1.89×–3.68×` menos error KLD real** (`+2.35` a `+4.61 pp` en acuerdo exacto Top-1). Además, `LLAMA_MOE_CACHE_IN_GRAPH=0` queda verificado con `Mean KLD = 0.0000` y `100.00%` Top-1 en ambos modelos.

---

## 3. Auditoría Adversarial de Claude Opus (`xhigh`) y Correcciones Aplicadas

1. **Fixes C++ ya compilados y exportados en [`patches/anm_v9_idea2_llama_cpp.patch`](../patches/anm_v9_idea2_llama_cpp.patch):**
   - `C1`: guarda `anm_cold_unsafe` desactiva ColdSkip en capas con `P1`, sesgos de expertos o LoRA; `has_p1` se desactiva si `cpu_share > 0`.
   - `C2`: `moe_cache_lru::plan()` exige `slots[e] >= 0 && slots[e] < n_slots` y la restauración de `-1` opera sobre la capa física `pil`.
   - `M3`, `M5`, `M6`: `ANM_TOPK_MIN_W` protege siempre `k=0`; los contadores de ColdSkip solo cuentan saltos reales tras `plan()`; `ANM_P1_TOPK` vuelve a `0` por defecto; se valida `ggml_is_contiguous(weights_live)` y se elimina la reserva por llamada de `skipped_now`.
2. **Acotaciones metodológicas transparentes:**
   - En A100 se utilizó `--load-mode mmap` para evitar `~5 min` de `cudaHostRegister` por arranque; en modo *pinned* los valores absolutos y la razón relativa pueden variar.
   - En `25.4K` lleno de A100, el prefill (`209–220 s`) concentra el **95 %** del tiempo total y el Turno 2 (`max_tokens=100` para 1 línea) es demasiado corto para aislar velocidad sostenida; la cifra limpia es `T1` (`14.64` vs `6.71 tok/s`).
   - Siguiendo el dictamen de Claude Opus, `Nested Bit-Planes (P1)` queda archivado como prueba de concepto de calidad (`-20.7%` KLD vs `IQ3_XXS`) y **Fase 17** arranca con **Idea 1 (`SRAC`: ejecución asíncrona escalonada de expertos fríos)** + **streaming pinned de prefill**.
