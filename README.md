# ANM — Adaptive Neural Memory (v8.3 Pure Hardened + ANM-v9 Real C++ `llama.cpp`)

Investigación aplicada e ingeniería de sistemas para ejecutar **modelos de lenguaje que superan la VRAM disponible (`10.1–18.96 GB` en una GPU doméstica de `8 GB`)** con **100 % pureza neuronal**, seguridad local endurecida (Windows Job Object fail-closed, cero CORS `*`, memoria SQLite FTS5/BM25 sin pérdida), contexto real de **`32K`** (medido a **24.3K tokens llenos**), y nuestro **parche C++ real `ANM-v9 Idea 2` sobre `llama.cpp`** (`patches/anm_v9_idea2_llama_cpp.patch`): *Cache-Aware Cold-Miss Skip* (`2.32×` en 3-niveles `18.6 GB Q4_K_M`, `1.70×` en `12.9 GB IQ3_XXS`), poda sin renormalización (`2.45×–4.95×` menos KLD que `Top-6`) y **Planos de Bits Residuales Anidados de Copia Única (`Base UD-IQ2_M + P1 q2_K`)** que aplastan a `IQ3_XXS` (`-20.7%` KLD) afinando solo `Top-3` de `8` expertos (`97.9%` del techo `Top-8`).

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

### 0. Fase 16 — Prueba de Escalado en Frontera `122B Q4_K_M` (`76.54 GB`) en `NVIDIA A100-SXM4-40GB`
![ANM Phase 16 A100-40GB 122B Scaling Scorecard](results/scorecards/anm_phase16_a100_122b_scorecard.png)

> **Monografía Técnica Completa (PDF, 10 páginas A4, Fases 1–16):** [ANM_Arquitectura_e_Investigacion_Completa.pdf](docs/ANM_Arquitectura_e_Investigacion_Completa.pdf)

### 0A. Fase 15A — Parche C++ Real `ANM-v9` Cache-Aware Cold-Miss Skip (`10.1` a `18.6 GB` + `24.3K` Lleno)
![ANM Phase 15A C++ ColdSkip 4-Tiers Scorecard](results/scorecards/anm_phase15_coldskip_4tiers_scorecard.png)

### 0B. Fase 15B — Planos de Bits Residuales Anidados (`Base UD-IQ2_M + P1 q2_K`, `723` Tensores Reales)
![ANM Phase 15B Single-Copy Nested Bit-Planes Scorecard](results/scorecards/anm_phase15_nested_bitplanes_scorecard.png)

### 1. Fase 14 — Baseline Justo (`--moe-cache-fit`) vs ANM @ `24K` Tokens Llenos + KLD Real
![ANM Phase 14 Fair 24K Filled and KLD Scorecard](results/scorecards/anm_phase14_fair_25k_and_kld_scorecard.png)

### 1. Original en tu PC (Sin ANM) vs ANM con Contexto Real `32K`
![ANM 32K vs Stock Vanilla on RTX 4060](results/scorecards/anm_stock_vs_anm_context_scorecard.png)

### 2. Fase 12 — Prueba Real de 3 Niveles `NVMe → RAM → VRAM` (`10.8` a `18.6 GB`)
![ANM Phase 12 3-Tier NVMe Scaling](results/scorecards/anm_phase12_three_tier_scorecard.png)

### 3. Progresión de Modelos 30B (`>8 GB`) en 8 GB VRAM (Fase 7 → Fase 11A)
![ANM Oversized 30B Progression](results/scorecards/anm_30b_evolution_scorecard.png)

### 4. Flota Completa de IAs Locales Verificadas en 8 GB VRAM
![ANM Local AI Fleet Matrix](results/scorecards/anm_fleet_quality_scorecard.png)

---

## Hallazgos Científicos y de Ingeniería Principales (Fases 1–16)

1. **Fase 16 — Escalado `122B Q4_K_M` (`76.54 GB`) en `NVIDIA A100-SXM4-40GB` + KLD real condicionado a caché (`-b 1 -ub 1`):**
   - Sobre `Qwen3.5-122B-A10B Q4_K_M` (`1.91×` VRAM A100, `PPL 6.47`, `--load-mode mmap`), `ANM ColdSkip 0.10` alcanza **`25.90 tok/s` (caliente `27.34`, pico `28.00`)**: **`3.01×`** sobre Stock caché igual (`8.61`), **`2.62×`** sobre `--moe-cache-fit` (`9.87`), **`7.17×`** sobre `--cpu-moe` (`3.61`) y **`+43.3%`** sobre `Static Top-6` (`18.08`) descartando **`2.7×` menos** activaciones (`9.2%` vs `25.0%`), además de **`2.18×`** a `25.4K` tokens llenos (`14.64` vs `6.71 tok/s`, aguja `100%`).
   - En KLD real condicionado a caché (`-b 1 -ub 1`), `LLAMA_MOE_CACHE_IN_GRAPH=0` confirma **`Mean KLD = 0.0000` (`100.00%` Top-1)** y **`ANM ColdSkip 0.10`** domina en sentido de Pareto a `Static Top-6` en ambos modelos: **`3.68×` menos KLD** en `Qwen3.5-35B` (`0.0178` vs `0.0654`, `46.4 s` vs `52.6 s`) y **`1.89×` menos KLD** en `Qwen3-30B IQ3_XXS` (`0.0494` vs `0.0933`, `66.8 s` vs `82.4 s`). Parche C++ endurecido con fixes `C1/C2/M3/M5/M6` tras auditoría de Claude Opus `xhigh`.
2. **Fase 15 — `ANM-v9 Idea 2` implementado y verificado en C++ real dentro de `llama.cpp` ([`patches/anm_v9_idea2_llama_cpp.patch`](patches/anm_v9_idea2_llama_cpp.patch)):**
   - **Planos Residuales Anidados (`Base UD-IQ2_M + P1 q2_K`, GGUF real de `723` tensores):** refinar solo **`Top-3` de `8`** expertos baja el KLD real contra `Q4_K_M` de **`0.1155 → 0.0724` nats (`-37.3%`)**, aplastando a `IQ3_XXS` (`0.0913` nats, **`-20.7%` KLD**, `87.26%` vs `86.21%` Top-1) y capturando el **`97.9%`** del techo `Top-8` (`0.0715` nats). En modo **Bookend-16L** (`L0–7, L40–47`), empata a `IQ3_XXS` (`PPL 8.318` vs `8.312`) corriendo a **`37.96–42.75 tok/s`** en vivo (más rápido que `IQ3_XXS` stock `34.68 tok/s`).
   - **Cache-Aware Cold-Miss Skip (`ANM_COLD_MIN_W=0.10`, 1 sola sincronización D2H):** en **`Q4_K_M 18.6 GB` (3-niveles NVMe)** logra **`12.98 tok/s` (pico `16.17`) — `2.32×` sobre Stock `Top-8` (`5.59`) y `+43.3%` sobre `Top-6` estático (`9.06`)** descartando la **mitad** de activaciones (`12.5%` vs `25.0%`). En **`IQ3_XXS 12.9 GB`** logra **`58.89 tok/s` (`1.70×` sobre Stock `Top-8`)**, superando también a `Top-6` (`56.79`) con **3.6× menos** descartes (`7.0%` vs `25.0%`).
   - **Poda sin renormalizar (`ANM_TOPK_MIN_W`) + ruta gratuita `LLAMA_MOE_CACHE_IN_GRAPH=0`:** `2.45×–4.95×` menos KLD que `Top-6` estático (`0.0408` en `Qwen3-30B`, `0.0144` en `Qwen3.5-35B`) y **`+19.4%` a `+46.0%`** de velocidad gratis con `0%` pérdida de calidad en Windows/WDDM.
2. **Fase 14 — `Qwen3.5-35B-A3B` (35B Híbrido Gated-DeltaNet + MoE) rompe el muro de `24K` tokens llenos:** corre a **`50.96 tok/s` a 23,414 tokens reales llenos** (`66.14` pre / `56.50 tok/s` post-24K corto, prefill 24K en `32.54 s`, `0.0` páginas/s NVMe, aguja `100 %`), superando por **`2.39×`** al baseline justo `Qwen3-30B --moe-cache-fit` (`21.35 tok/s` @ 24K) y frente a `Qwen3.5-35B --moe-cache-fit` Top-8 (`39.12 tok/s`, `72.54 s`) logra **`1.09×` decode / `2.06×` prefill** a igual Top-8 y **`1.30×` decode / `2.23×` prefill** en Top-6 (`Mean KLD = 0.0603` nats, `89.27 %` Top-1).
2. **Prefill `3.3×` más rápido (`-ub 2048`) y diagnóstico a 24K:** subir `-ub 256 → 2048` en `Qwen3-30B` baja el prefill de 24K de `82.75 s → 24.93 s` (`967.9 tok/s`) con decode corto posterior de `70.17 tok/s`, confirmando que la caída a `25 tok/s` en atención completa de 48 capas proviene principalmente del coste KV en decode.
3. **Núcleo endurecido `ANM-v8.3` (auditoría adversarial conjunta con Claude Opus `xhigh`):** cerrados los escapes del sandbox (`functools.wraps`, `match str(format=f)`, Windows Job Object fail-closed `512 MiB` / `1` proceso activo, proceso fresco por ejecución en `2.07 ms`), cerrados CSRF/DNS-rebinding y la puerta trasera de `llama-server` (`--api-key` + `--no-slots` → `401`), y memoria WAL SQLite FTS5/BM25 + hechos versionados con `96.48 %` de KV cache hit en Turno 2.
4. **Diseño `ANM-v9` calibrado en silicio y tensores reales `Q4_K_M` (`anm/v9_prototype.py`):** contención DDR4 single-channel medida (`19.97 → 16.52 GB/s` bajo H2D `6.66 GB/s`), `cuStreamWaitValue32` confirmado nativamente en WDDM (`26.8 µs` round-trip) como base de **SRAC** (KLD pendiente de parche C++), NVMe sin buffer `QD=4` a **`2.29 GB/s` (`2.12×` vs `QD=1`)**, ortogonalidad real de expertos `Qwen3-30B` (`mean |cos| = 0.0289`, podar sin renormalizar vence por `13.5 %`), y **Router Water-Filling sobre planos residuales anidados (`Base + P1`, 3.0 bpw/plano @ g=32)** bajando el error MoE **`-31.1 %`** al mismo presupuesto exacto de bytes (`24.0` bpw-sum).
5. **Prueba real de 3 niveles `NVMe → RAM → VRAM` (`18.56 GB Q4_K_M`):** corre estable sin OOM (`7,050 MiB` VRAM, `7.1–10.0 tok/s`). Con KLD real contra `Q4_K_M`, `IQ3_XXS` (`0.0837` nats, `86.8 %` Top-1) confirma mayor fidelidad que `IQ2_M` (`0.1145` nats, `83.8 %` Top-1), y `Qwen3.5-9B + DFlash2` alcanza `147.5–189.9 tok/s` (`58.8 tok/s` a 32.6K llenos).
6. **Resultados negativos documentados con rigor:** offloading denso `>8 GB` en DDR4 single-channel (`2–6 tok/s`), `iq4_nl` KV (`7.1×` más lento), `q8_0-q4_0` KV sin kernel FA compilado en `b13718`, `q4_0` KV en `Qwen2.5-7B` (fijado a `q8_0`), `--no-op-offload` con `-ub 2048` (`8×` más lento en prefill), `Top-5` en Qwen3-30B (`0.248` nats) y `Top-4` en Qwen3.5-35B (`0.256` nats).

---

## Uso Rápido

```powershell
# Listar modelos GGUF locales descubiertos automáticamente
python -m anm models

# Consultar VRAM libre en vivo (Auto-Sizing seguro con navegador abierto)
python -m anm vram

# Levantar interfaz web monocromática endurecida SSE + API OpenAI (/v1/* con Bearer key)
python -m anm serve --model qwen35_35b_moe --ctx 32k --port 8765

# Regenerar las 7 tarjetas PNG de control de calidad desde results/
python -m anm scorecard

# Ejecutar suite completa de pruebas unitarias y de seguridad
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
| **Fase 14** | Hardening `ANM-v8.3`, Baseline Justo `--moe-cache-fit` @ 24K, KLD Real y Arquitectura `ANM-v9` (`SRAC + Water-Filling`) | [FASE14_HARDENING_BENCHMARKS_Y_ANM_V9.md](docs/FASE14_HARDENING_BENCHMARKS_Y_ANM_V9.md) | [exp1_ubatch_and_hybrid.json](results/phase14/exp1_ubatch_and_hybrid.json) · [exp2_kld_real.json](results/phase14/exp2_kld_real.json) · [exp3_pase_c_and_anm_v9_gates.json](results/phase14/exp3_pase_c_and_anm_v9_gates.json) |
| **Fase 15** | **Parche C++ Real `ANM-v9 Idea 2` en `llama.cpp`:** Cold-Miss Skip (`2.32×` en `18.6 GB` 3-Tier), Poda sin Renorm (`2.45–4.95×` KLD) y GGUF Anidado `Base+P1` (`-20.7%` KLD vs `IQ3_XXS`) | [FASE15_ANM_V9_IDEA2_CPP_REAL.md](docs/FASE15_ANM_V9_IDEA2_CPP_REAL.md) | [exp15_1_all48_native_bitplanes.json](results/phase15/exp15_1_all48_native_bitplanes.json) · [exp15_2a_cold_skip_and_minw_kld.json](results/phase15/exp15_2a_cold_skip_and_minw_kld.json) · [exp15_2b_nested_p1_and_3tier_coldskip.json](results/phase15/exp15_2b_nested_p1_and_3tier_coldskip.json) |
| **Fase 16** | **Escalado `122B Q4_K_M` en A100 40 GB (`3.01×`) + KLD real `-ub 1` (`3.68×` ↓ KLD) + Auditoría Claude Opus (`C1/C2/M3/M5/M6`) + Monografía PDF** | [FASE16_A100_122B_SCALING_PROOF.md](docs/FASE16_A100_122B_SCALING_PROOF.md) · [PDF (10 págs)](docs/ANM_Arquitectura_e_Investigacion_Completa.pdf) | [anm_a100_122b_results.json](results/phase16/anm_a100_122b_results.json) · [exp16_2_true_coldskip_kld_ub1.json](results/phase16/exp16_2_true_coldskip_kld_ub1.json) |
| **Parche C++** | Parche reproducible ANM-v9 Idea 2 sobre `llama.cpp` `69018f9` (`+207/-13` líneas) | [anm_v9_idea2_llama_cpp.patch](patches/anm_v9_idea2_llama_cpp.patch) | — |
| **RFC C++** | Parche Layer-Adaptive Top-K para `llama.cpp` | [RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md](docs/RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md) | — |

---

## Estructura del Proyecto
- `anm/core/` — Runtime limpio universal (`registry.py`, `backend.py`, `memory.py`, `sandbox.py`, `router.py`, `agent.py`, `server.py`).
- `anm/` — CLI (`__main__.py`), generador de scorecards (`scorecard.py`), grafo (`graph_memory.py`), física Roofline (`roofline.py`), cuantización y gestor de memoria.
- `experiments/` — Todos los scripts reproducibles de benchmarks y entrenamiento de Fases 1–12.
- `docs/` — Informes científicos completos por fase y RFCs.
- `results/` — Todos los JSON de benchmarks, datasets STaR/ORPO y tarjetas PNG en `results/scorecards/`.
- `tests/` — Suite automatizada `unittest`.
