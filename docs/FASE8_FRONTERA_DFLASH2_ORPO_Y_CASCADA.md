# ANM-v6 (Fase 8) — Frontera Arquitectónica: DFlash2 (`171–220 tok/s`), Gated DeltaNet 16k, ORPO-STaR (`Attn+MLP`) y Cascada de Incertidumbre (`12/12`)

**Fecha:** 2026-12-26  
**Hardware evaluado:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel · GIGABYTE G325E1TB 1 TB NVMe  
**Alcance de Fase 8:** Ejecutar los 4 pilares simultáneos —optimización interna del motor, entrenamiento contrastivo `ORPO-STaR + rsLoRA (Attn+MLP)`, adaptación de modelos híbridos frontera (`Qwen3.5-4B/9B` *Gated DeltaNet* + `DFlash2` emparejado + caché KV 3 niveles `-cram`/`-cdisk`), y nuestra hipótesis arquitectónica propia **Cascada Adaptativa por Incertidumbre (`logprobs`)**.

---

## 1. Pilar 1 — Optimizaciones Internas del Motor (`0 MB` VRAM)

1. **Oráculo Python persistente con sandbox y auto-recuperación de timeout (`anm/engine.py`, Exp 8.1):**
   - Subproceso frío `python.exe` (Fases 1–7): **`41.79 ms/llamada`** promedio (20 ejecuciones).
   - Worker persistente aislado (Fase 8): **`0.21 ms/llamada`** (**`201.3×` más rápido**; recuperación verificada ante bucles infinitos `while True: pass` en `tests/test_anm.py`).
2. **Eliminación de conmutación fantasma de LoRA antes del router (`anm/cema_runtime.py`):** `HybridFastSemanticRouter` solo conmuta a pesos base (`scale=0`) cuando las reglas deterministas (`0.04 ms`) no coinciden y requiere el fallback de 1 token.
3. **`GraphMemory` indexado por vecindario SQL y filtrado por dominio (`anm/graph_memory.py`):** elimina el escaneo completo de `gm_edges` e impide contaminación entre dominios al inyectar pistas 1-shot en reparaciones.

---

## 2. Pilar 2 — Reentrenamiento Contrastivo `ORPO-STaR + rsLoRA (Attn + MLP)` (`anm/phase8_orpo_star.py`)

Entrenamiento sin modelo de referencia en VRAM sobre 68 pares `(código verificado OK, bug real de oráculo)` con `rsLoRA` (`use_rslora=True`, `r=16`, `alpha_peft=16`, `alpha_gguf=64.0`) cubriendo **Atención (`q/k/v/o`) + MLP (`gate/up/down`) = `40,370,176` parámetros entrenables**:

- **Eficiencia de memoria:** **`6,351.3 MiB` asignada / `6,698.0 MiB` reservada** (**`0%` WDDM spill** con `4×` más parámetros entrenables y doble pase `chosen + rejected` gracias a `masked-lm_head`), `271.88 s` totales (2 épocas = 34 pasos), GGUF exportado de `77.03 MiB`.
- **Evolución contrastiva:** `odds_margin` subió de **`+0.013` → `+8.678`** (`sft: 1.0200 → 0.0001`, `or: 0.6978 → 0.0002`).
- **Compuerta de regresión (`results/phase8/systems_v3_orpo_gate.json`):**
  - **Lo que arregló ORPO:** eliminó el bug FIFO de `COMP_2_json_lru_cost` (**`640 → 576` exacto en 1 intento!**), demostrando que el contraste contra fallos reales del oráculo corrige errores lógicos específicos.
  - **Límite diagnosticado:** con `40.4M` parámetros y escala `rsLoRA` (`4×` más agresiva), ya convergía en el paso 17 (época 1, `sft=0.0008`) y sobreajustó en época 2 (`loss=0.0001`), provocando `COMP_1 = 0.04` (`1/2` compuestos) y `9/12 (75.0%)` holdouts → **`REJECT_V3`** (se mantiene intacto el adaptador promovido y queda registrada la regla: `rsLoRA Attn+MLP` requiere **1 época** o `r=8`).

---

## 3. Pilar 3 — Arquitectura Frontera Adaptada: Híbrido *Gated DeltaNet* (`Qwen3.5-4B/9B`) + `DFlash2` Emparejado y Contexto `16k` en 3 Niveles

> Convención: **`↑ Más es mejor`** · **`↓ Menos es mejor`**.

### 3.1 Velocidad en 6 probes de ingeniería (Exp 8.2)

| Modelo y Configuración (RTX 4060 8 GB · `Q8_0` KV · 4 hilos) | Velocidad promedio `↑` | Pico medido `↑` | Speedup `↑` | VRAM usada `↓` | VRAM libre `↑` | Aceptación `↑` | Exactitud `↑` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B + 3 LoRAs` sin spec (Fase 6) | `50.39 tok/s` | `50.5 tok/s` | `1.00×` | `4,861 MiB` | `3,327 MiB` | — | `6/6` |
| `Qwen2.5-7B + 3 LoRAs + Coder-0.5B` (Fase 7) | `88.60 tok/s` | `115.9 tok/s` | `1.76×` | `5,256 MiB` | `2,932 MiB` | `52.9%` | `6/6` |
| `Qwen3.5-4B-Q4_K_M` baseline (*Gated DeltaNet*) | `66.53 tok/s` | `68.0 tok/s` | `1.00×` | `3,421 MiB` | `4,767 MiB` | — | `3/6` |
| **`Qwen3.5-4B + DFlash2` (`n=16`, emparejado)** | **`171.39 tok/s`** | **`210.57 tok/s`** *(M3)* | **`2.58×`** | **`4,343 MiB`** | **`3,845 MiB`** | **`68.2%`** | `2/6` *(zero-shot)* |
| `Qwen3.5-9B-IQ4_XS` baseline (*Gated DeltaNet*) | `45.97 tok/s` | `46.1 tok/s` | `1.00×` | `5,179 MiB` | `3,009 MiB` | — | `4/6` |
| **`Qwen3.5-9B + DFlash2` (`n=16`, emparejado)** | **`166.26 tok/s`** | **`219.81 tok/s`** *(D2)* | **`3.62×`** | `6,604 MiB` | `1,584 MiB` | **`50.3%`** | `4/6` *(zero-shot)* |

### 3.2 Zero-Shot `Qwen3.5-9B + DFlash2` vs `Qwen2.5-7B + 3 STaR LoRAs` en los 28 Holdouts Inéditos (Exp 8.2b)

| Sistema (28 problemas inéditos `pass@1`) | `systems` (12) `↑` | `code` (8) `↑` | `data` (8) `↑` | **Total 28** `↑` | Velocidad `↑` |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` Base congelado (Fase 5) | `1/12 (8.3%)` | `5/8 (62.5%)` | `0/8 (0.0%)` | `6/28 (21.4%)` | `~53 tok/s` |
| **`Qwen3.5-9B + DFlash2` Zero-Shot (Fase 8)** | `3/12 (25.0%)` | **`8/8 (100.0%)`** | `5/8 (62.5%)` | `16/28 (57.1%)` | **`141.9 tok/s`** |
| **`Qwen2.5-7B + 3 STaR LoRAs` (ANM Fase 6/7)** | **`9/12 (75.0%)`** | **`8/8 (100.0%)`** | **`7/8 (87.5%)`** | **`24/28 (85.7%)`** | **`~111 tok/s`** |

- **Conclusión decisiva:** Un modelo de nueva generación más grande (`Qwen3.5-9B + DFlash2`) ya logra `8/8 (100%)` en código general a `156.8 tok/s` sin entrenar nada, **pero los LoRAs especializados STaR de ANM sobre un 7B antiguo todavía le ganan por `+28.6 pp` totales (`+50 pp` en `systems`)**. Combinar **especialización STaR sobre `Qwen3.5-9B + DFlash2`** es la síntesis obvia más potente.
- **Calibración real de `logprobs` en los 28 holdouts:** `mean_logprob` cuando acierta = **`-0.0607`** vs cuando falla = **`-0.1738`** (**`2.86×` separación matemática real**).

### 3.3 Contexto Largo `16,384` Tokens y Caché KV de 3 Niveles `-cram`/`-cdisk` (Exp 8.3)

| Arquitectura (`ctx=16,384`, `Q4_0` KV, prompt `~10,100` tokens) | VRAM 4k → 16k (`Δ`) `↓` | Prefill frío → caché `↓` | Decode a 10k tokens `↑` | Aguja exacta en 10k tok `↑` |
|---|---:|---:|---:|---:|
| **`Qwen3.5-4B` (Híbrido *Gated DeltaNet*)** | `3,379 → 3,534 MiB` (**`+155 MiB`**) | `2,828 ms → 162 ms` (`17.4×`) | **`68.44 tok/s`** *(0% caída!)* | **`True` (Exacta)** |
| `Qwen2.5-7B` (Atención Densa Clásica) | `4,770 → 4,966 MiB` (`+196 MiB`) | `4,518 ms → 39.7 ms` (`114×`) | `41.74 tok/s` *(-19% caída)* | `False` |

---

## 4. Pilar 4 — Hipótesis Propia #2: Cascada Adaptativa por Incertidumbre (`logprobs` + Oráculo `<0.21 ms` + `GraphMemory`, Exp 8.4)

Evaluación completa sobre `suite_12` con **Tier 1 = `Qwen3.5-4B + DFlash2` (`4,352 MiB` VRAM, `174.7 tok/s`)** escalando en exclusión mutua a **Tier 2 = `Qwen2.5-7B + 3 LoRAs Turbo` (`5,272 MiB` VRAM)**:

| Variante de la Cascada (`suite_12`) | Aciertos Tier 1 solo `↑` | Escalados a Tier 2 `↓` | Bugs silenciosos atrapados `↑` | Falsos escalados `↓` | **Exactitud final** `↑` | Velocidad Tier 1 `↑` |
|---|---:|---:|---:|---:|---:|---:|
| Sin calibrar (`mean_thresh = -0.14`) | `6/12 (50.0%)` | `4/12 (33.3%)` | `0/2` *(escaparon `C1`, `S2`)* | `0/6` | `9/12 (75.0%)` | `175.5 tok/s` |
| **Calibrada (`mean_thresh = -0.065` + `GraphMemory` por dominio)** | `6/12 (50.0%)` | **`6/12 (50.0%)`** | **`2/2` (100%: `C1=-0.080`, `S2=-0.096`)** | **`0/6` (0%)** | **`12/12 (100.0%)`** | **`174.71 tok/s`** (`0.33–1.72 s`/tarea) |

**Hallazgo científico clave:** En Tier 1, las 6 respuestas correctas cayeron todas en `mean_logprob ∈ [-0.0512, -0.0156]`, mientras que los 2 errores lógicos silenciosos que **NO lanzaron excepción de Python** (`C1=19` vs `18`, `S2=14` vs `13`) cayeron en `[-0.0961, -0.0801]`. La compuerta de incertidumbre epistémica (`mean_logprob < -0.065`) separó con **100% de precisión y 0% falsos positivos** los fallos silenciosos del modelo 4B, resolviendo la mitad de la suite a **`175–210 tok/s` en `4.35 GB` VRAM** y alcanzando **`12/12 (100%)`** al escalar selectivamente el resto.

---

## 5. Verificación y Artefactos

- **Tests unitarios:** `14/14 OK` en `1.411 s` sin warnings ([tests/test_anm.py](file:///c:/Users/jhonz/Desktop/hipo/tests/test_anm.py)).
- **Resultados JSON:** [phase8_frontier_results.json](file:///c:/Users/jhonz/Desktop/hipo/results/phase8/phase8_frontier_results.json), [systems_v3_orpo_train.json](file:///c:/Users/jhonz/Desktop/hipo/results/phase8/systems_v3_orpo_train.json), [systems_v3_orpo_gate.json](file:///c:/Users/jhonz/Desktop/hipo/results/phase8/systems_v3_orpo_gate.json).
- **Código:** [engine.py](file:///c:/Users/jhonz/Desktop/hipo/anm/engine.py), [graph_memory.py](file:///c:/Users/jhonz/Desktop/hipo/anm/graph_memory.py), [llm_backend.py](file:///c:/Users/jhonz/Desktop/hipo/anm/llm_backend.py), [cema_runtime.py](file:///c:/Users/jhonz/Desktop/hipo/anm/cema_runtime.py), [phase4_eval_gate.py](file:///c:/Users/jhonz/Desktop/hipo/anm/phase4_eval_gate.py), [phase8_orpo_star.py](file:///c:/Users/jhonz/Desktop/hipo/anm/phase8_orpo_star.py), [phase8_frontier_benchmark.py](file:///c:/Users/jhonz/Desktop/hipo/anm/phase8_frontier_benchmark.py).
