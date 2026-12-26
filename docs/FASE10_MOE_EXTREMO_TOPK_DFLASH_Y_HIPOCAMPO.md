# FASE 10 — ANM-v8 Pure Core: MoE Extremo (>8 GB) a 63–88 tok/s en 8 GB VRAM, Poda Dinámica Top-K, DFlash Emparejado e Hipocampo en Reposo

**Fecha:** 2026-12-26  
**Hardware medido:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel (~22.6 GB/s) · NVMe 1 TB  
**Motor:** `llama.cpp b13718` CUDA 13.5 (`bin/llama-cpp/llama-server.exe`) + `anm/core/` (ANM-v8 Pure Core)  
**Datos crudos verificados:** [`results/phase10/phase10_extreme_moe_results.json`](../results/phase10/phase10_extreme_moe_results.json)  
**Script reproducible:** [`anm/phase10_extreme_moe.py`](../anm/phase10_extreme_moe.py)  
**Pruebas unitarias:** `tests/test_anm.py` — **15/15 OK (`2.219 s`)**

---

## 1. Principio de Pureza (Cero Atajos) y Alcance Aprobado

En Fase 10 se eliminaron permanentemente **todos** los atajos de respuesta externa y se rechazó usar un modelo pequeño como sustituto del modelo grande:

1. **Eliminación total de trucos/atajos:**
   - Se borró `try_eval_direct_arithmetic` de `anm/core/sandbox.py` y el modo `direct_math` de `anm/core/router.py`.
   - Toda respuesta matemática, lógica, factual o de programación proviene **100% de la red neuronal** (los 6 probes de evaluación de Fase 10 son 100% puros, incluidos `P5_es_math_div` y `P6_es_prec`).
   - La sandbox persistente (`PersistentSandbox`) **bloquea `builtins.input`** dentro del worker (`<100 ms` fail-fast) y detecta I/O interactivo (`has_interactive_io()`) para evitar bloqueos de 23+ s como el ocurrido en pruebas en vivo de Fase 9.
   - Se inyectó la fecha del sistema (`datetime.date.today().isoformat()`) como sensor ambiental básico en el prompt del sistema (sin revelar respuestas).

2. **Foco arquitectónico (Ideas #2 y #3 aprobadas sobre modelos >8 GB):**
   - **Idea #2:** Exprimir modelos MoE de **30B (~10.85 GB en disco, >8 GB VRAM)** directamente en la RTX 4060 de 8 GB combinando:
     1. **Session Expert Priming** al arranque (calentamiento multi-dominio de la caché de expertos antes del Turno 1).
     2. **Barrido agresivo de `--moe-cache-mib` + `--moe-cache-cpu-share` + KV `Q4_0`**.
     3. **Poda dinámica Top-K en tiempo de ejecución** (`--override-kv qwen3moe.expert_used_count=int:K`, probando `K = 8, 7, 6, 5`).
     4. **Especulación DFlash emparejada** (`Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf` `10.84 GB` + `Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf` `287 MB`).
   - **Idea #3:** **Consolidación Cerebral en Reposo ("Hipocampo")** + **Confianza Epistémica por `logprobs`** + **Cancelación Cooperativa** en `anm/core/memory.py`, `anm/core/backend.py`, `anm/core/agent.py` y `anm/core/server.py`.

---

## 2. Resultados Experimentales Medidos en GPU Real

> Convención explícita: **↑ Más es mejor** · **↓ Menos es mejor**.

### Experimento 10.1 — Barrido de Caché MoE (`--moe-cache-mib` × `--moe-cache-cpu-share`) + Session Expert Priming
**Modelo:** `Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf` (`10.85 GB`, KV `Q4_0`, 3 probes puros de código Python `P1–P3`).

| Perfil | Turno 1 `tok/s` (↑) | Promedio `tok/s` (↑) | Pico `tok/s` (↑) | Tiempo Total `s` (↓) | VRAM `MiB` (↓) | VRAM Libre `MiB` (↑) | Score Puro (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fit_no_priming_cold` (`--moe-cache-fit`, frío) | 29.63 | 43.92 | 51.12 | 28.92 | 6,529 | 1,659 | 3/3 (100%) |
| `fit_with_priming` (`--moe-cache-fit` + Priming) | **54.73** | 54.98 | 56.60 | 15.06 | 6,540 | 1,648 | 3/3 (100%) |
| `cache4800_share00` (`4800 MiB`, `share=0.0`) | 51.98 | 53.19 | 54.85 | 15.64 | 6,404 | 1,784 | 3/3 (100%) |
| `cache5200_share00` (`5200 MiB`, `share=0.0`) | 56.89 | 57.87 | 59.52 | 14.27 | 6,803 | 1,385 | 3/3 (100%) |
| `cache5200_share025` (`5200 MiB`, `share=0.25`) | 50.64 | 50.38 | 50.85 | 16.50 | 6,813 | 1,375 | 2/3 (66.7%)* |
| `cache5200_share050` (`5200 MiB`, `share=0.50`) | 52.74 | 53.67 | 55.15 | 15.60 | 6,813 | 1,375 | 2/3 (66.7%)* |
| **`cache5600_share00` (GANADOR)** | **61.40** | **61.80** | **62.52** | **13.36** | **7,203** | **985** | **3/3 (100%)** |

*\*Nota técnica sobre `P2_dijkstra_py`: en los casos con `2/3`, `P2_dijkstra_py` alcanzó el límite fijo del benchmark (`max_tokens=320`) y se truncó antes del cierre del script.*

**Hallazgos físicos clave (Exp 10.1):**
1. **Session Expert Priming elimina el arranque en frío:** en `--moe-cache-fit` idéntico, el Turno 1 salta de `29.63 → 54.73 tok/s` (**`+84.7%`**) y el TTFT del Turno 1 cae de **`9,408 ms → 777 ms` (`12.1×` más rápido)**.
2. **`--moe-cache-cpu-share 0.0` vence a `0.25` y `0.50` en DDR4 Single-Channel:** con solo ~22.6 GB/s de ancho de banda en RAM, recalcular expertos en CPU resulta más lento que subir el experto frío una sola vez por PCIe 3.0 x8 y retenerlo en la caché caliente de VRAM.
3. **`cache5600_share00` logra `61.40 tok/s` ya desde el Turno 1** (`2.07×` más rápido que `--moe-cache-fit` en frío) manteniendo `985 MiB` libres para Windows/WDDM sin derrame.

---

### Experimento 10.2 — Poda Dinámica de Expertos Top-K (`qwen3moe.expert_used_count`)
**Modelo:** `Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf` (`10.85 GB`) + `cache5600_share00` + Priming, sobre 6 probes puros (3 Python + 1 historia ES + 2 matemática pura ES, `max_tokens=320`).

| Top-K (`expert_used_count`) | Promedio `tok/s` (↑) | Pico `tok/s` (↑) | Turno 1 `tok/s` (↑) | Tiempo Total `s` (↓) | VRAM `MiB` (↓) | Score Puro (↑) | Detalle de probes |
|---|---:|---:|---:|---:|---:|---:|---|
| `top-8` (stock) | 53.94 | 62.23 | 61.85 | 21.67 | 7,202 | 5/6 (83.3%) | 3/3 código, 2/2 math, falló `P4_es_ecuador` |
| `top-7` | 58.24 | 68.88 | 64.28 | **17.47** | 7,202 | 5/6 (83.3%) | 3/3 código, 2/2 math, falló `P4_es_ecuador` |
| **`top-6` (GANADOR)** | **63.48** | **75.28** | **71.25** | 17.80 | 7,203 | **5/6 (83.3%)** | 2/3 código (`P2` truncado en 320 tok), **pasó `P4_es_ecuador`**, 2/2 math |
| `top-5` (rechazado) | 71.15 | 84.08 | 77.58 | 16.14 | 7,201 | 4/6 (66.7%) | Degradación real (`P2` truncado + `P4` falló) |

**Hallazgos físicos clave (Exp 10.2):**
- Reducir los expertos activos de `8 → 6` por token (`-25%` de lecturas de FFN por capa) entrega **`+17.7%` en promedio (`53.94 → 63.48 tok/s`) y `+21.0%` en pico (`62.23 → 75.28 tok/s`)** manteniendo el mismo score global (`5/6`, 0% pérdida neta y 0 MB de VRAM extra).
- `top-7` es el punto ultraconservador (`58.24` prom / `68.88` pico, `3/3` código sin truncamientos, menor tiempo total `17.47 s`).
- `top-5` demuestra el límite físico de calidad: alcanza `84.08 tok/s` pico pero cae a `4/6 (66.7%)`, por lo que la compuerta antialucinación lo descarta automáticamente.

---

### Experimento 10.3 — `Qwen3-Coder-30B-A3B` (`10.84 GB`) + Caché Extrema + Top-6 + DFlash Emparejado (`287 MB`)
**Modelo:** `Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf` (`10.84 GB`) + `Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf` (`287 MB`), 6 probes puros (`max_tokens=320`).

| Configuración | Promedio Global `tok/s` (↑) | Promedio Código `P1–P3` `tok/s` (↑) | Pico `tok/s` (↑) | Aceptación Draft (↑) | Tiempo Total `s` (↓) | VRAM `MiB` (↓) | Score Puro (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Coder30B_fit_K8` (stock fit) | 46.14 | 40.32 | 56.24 | — | 30.08 | 6,539 | 4/6 (66.7%) |
| `Coder30B_bestCache_K8` (`5600 MiB`) | 53.84 | 50.58 | 60.68 | — | 22.77 | 7,204 | 4/6 (66.7%) |
| **`Coder30B_bestCache_K6`** (`5600 MiB`, `K=6`) | **64.79** | 61.66 | 75.21 | — | 19.68 | 7,205 | 4/6 (66.7%) |
| `Coder30B_bestCache_K6_ngram0MB` | 52.83 | 50.20 | 67.10 | 15.6% | 22.81 | 7,208 | 4/6 (66.7%) |
| `Coder30B_bestCache_K8_DFlash_n8` (`5200 MiB`, `K=8`) | 52.27 | 59.07 | 68.61 | **33.3%** | 23.65 | 7,285 | **5/6 (83.3%)** |
| **`Coder30B_bestCache_K6_DFlash_n8`** (`5200 MiB`, `K=6`) | 63.89 | **77.66** | **88.19** | 33.0% | **18.67** | 7,285 | 4/6 (66.7%) |
| `Coder30B_fit_K6_DFlash_n8` (`fit`, `K=6`) | 54.41 | 63.62 | 70.33 | 33.0% | 21.78 | 6,740 | 4/6 (66.7%) |

#### Descubrimiento Crítico por Dominio en `Coder30B_bestCache_K6_DFlash_n8`:
El promedio global (`63.89 tok/s`) esconde una **asimetría brutal entre código y prosa en español**:

| Probe | Dominio | Sin DFlash (`K6`, `tok/s`) | Con DFlash (`K6+DFlash`, `tok/s`) | Aceptación DFlash | Ganancia |
|---|---|---:|---:|---:|---:|
| `P1_lru_py` | Código Python | 58.62 | **63.16** | `222/504` (**44.0%**) | +7.7% |
| `P2_dijkstra_py` | Código Python | 64.81 | **81.64** | `260/470` (**55.3%**) | +26.0% |
| `P3_intervals_py` | Código Python | 61.56 | **88.19** | `204/296` (**68.9%**) | **+43.3%** |
| `P5_es_math_div` | Math breve ES | 62.33 | **64.04** | `13/40` (32.5%) | +2.7% |
| `P4_es_ecuador` | Prosa historia ES | **66.21** | 36.52 | `21/664` (**3.2%**) | **-44.8%** |
| `P6_es_prec` | Prosa pasos ES | **75.21** | 49.80 | `40/328` (**12.2%**) | **-33.8%** |

**Explicación física exacta:**
1. En **código Python**, el modelo `DFlash` emparejado acierta entre **44.0% y 68.9%** de los tokens especulados (vs `2.8%` del borrador desajustado en Fase 7 — **`15×–24×` mejor aceptación**), disparando un modelo **30B de 10.84 GB a `77.66 tok/s` promedio en código y `88.19 tok/s` pico** dentro de una RTX 4060 de 8 GB (`7,285 MiB` VRAM, `903 MiB` libres).
2. En **prosa en español**, el draft `Qwen3-Coder-DFlash` acierta solo `3.2%–12.2%`; cada verificación de 8 tokens rechazados en un MoE activa múltiples expertos distintos y cuesta ancho de banda PCIe/VRAM sin amortización, bajando la prosa de `66–75 tok/s` a `36–50 tok/s`.
3. `ngram-cache` (0 MB) sobre MoE tiene solo `15.6%` de aceptación y **reduce** la velocidad promedio de `64.79 → 52.83 tok/s` por el mismo coste de verificación multi-experto. Resultado negativo útil: **no usar `ngram-cache` en MoEs `cpu-moe`**.
4. `Coder30B_bestCache_K8_DFlash_n8` logró **`5/6 (83.3%)`** pasando **3/3 código + 2/2 matemáticas puras en español** (solo falló `P4_es_ecuador`, esperable en un modelo especializado exclusivamente en código a `IQ2_M`).

---

### Experimento 10.4 — Consolidación Cerebral en Reposo ("Hipocampo") y Cancelación Cooperativa

| Métrica | Valor Medido | Objetivo / Notas |
|---|---:|---|
| Consolidaciones ejecutadas en reposo (`IdleConsolidator`) | **1** | Automática tras 1.2 s de inactividad |
| Compresión de turnos en ventana activa | **6 → 2 turnos** | Reduce crecimiento lineal del contexto (anti-Context Rot) |
| Integridad factual del resumen consolidado | **Exacta (0 alucinaciones)** | *"Proyecto ANM registrado en RTX 4060 de 8 GB, con presupuesto en pasos 0 a 3. No hay cambios en nombre, hardware o preferencias..."* |
| Cancelación cooperativa al llegar turno de usuario | **`410.16 ms`** | **Honesto:** superó la meta ambiciosa de `150 ms` porque `urllib.urlopen` espera el paquete HTTP/prefill activo antes de evaluar `abort_event` |

---

## 3. Cambios Integrados en Producción (`anm/core/` — ANM-v8 Pure Core)

- [`anm/core/sandbox.py`](../anm/core/sandbox.py): Eliminado `try_eval_direct_arithmetic`; bloqueo explícito de `builtins.input` dentro del worker persistente + detector `has_interactive_io()`.
- [`anm/core/router.py`](../anm/core/router.py): Eliminado `direct_math`; enrutador bilingüe puro (`code`, `deep_reason`, `chat`) `<0.1 ms`.
- [`anm/core/backend.py`](../anm/core/backend.py): Soporte `--override-kv`, Session Expert Priming al arranque, y cancelación cooperativa por `abort_event`.
- [`anm/core/memory.py`](../anm/core/memory.py): `ConversationMemory` con consolidación (`snapshot_old_turns` / `apply_consolidation`) + `IdleConsolidator` en segundo plano (consolidación de turnos antiguos + autocrítica silenciosa post-turno cuando `mean_logprob < -0.18`).
- [`anm/core/registry.py`](../anm/core/registry.py): Perfiles ganadores de Fase 10:
  - `qwen3_coder_30b`: `5200 MiB` hot-cache, `share=0.0`, `top-6`, `DFlash n_max=8` (pico `88.2 tok/s` en código).
  - `qwen3_30b_moe`: `5600 MiB` hot-cache, `share=0.0`, `top-6` sin DFlash (`63.5–75.3 tok/s` en uso mixto español + código).
- [`anm/core/agent.py`](../anm/core/agent.py) y [`anm/core/server.py`](../anm/core/server.py): Flujo 100% puro, sensor de fecha actual, etiqueta epistémica real de confianza (`Alta` / `Media` / `Baja`), y badges UI para Confianza y notas del Hipocampo.

---

## 4. Evolución Completa del Rendimiento en Modelos >8 GB sobre RTX 4060 (8 GB)

| Fase | Modelo (Tamaño en disco) | Configuración | Promedio `tok/s` (↑) | Pico `tok/s` (↑) | Turno 1 `tok/s` (↑) | VRAM `MiB` (↓) |
|---|---|---|---:|---:|---:|---:|
| Fase 7 (Baseline) | `Qwen3-30B-A3B` (`10.85 GB`) | `--cpu-moe` estándar (sin hot-cache) | 21.69 | — | ~21 | ~2,600 |
| Fase 7 (Hot-Cache) | `Qwen3-30B-A3B` (`10.85 GB`) | `--moe-cache-fit` (en frío) | 43.92–59.06 | 59.06 | 29.63 | 6,478–6,529 |
| **Fase 10 (Mixto)** | **`Qwen3-30B-A3B` (`10.85 GB`)** | **Priming + `5600 MiB` `share=0.0` + `Top-6`** | **63.48** | **75.28** | **71.25** | **7,203** |
| **Fase 10 (Código)** | **`Qwen3-Coder-30B-A3B` (`10.84 GB`)** | **Priming + `5200 MiB` `share=0.0` + `Top-6` + `DFlash`** | **77.66 (código)** / 63.89 (mixto) | **88.19** | **63.16** | **7,285** |

---

## 5. Limitaciones Honestas y Próximo Paso Natural (Fase 11)

1. **DFlash asimétrico por idioma/dominio:** `Qwen3-Coder-30B-DFlash` vuela en código (`77.7` prom / `88.2` pico), pero frena la prosa en español (`36–50 tok/s`). En Fase 11, si `llama-server` permite ajustar parámetros especulativos por petición o separar el toggle por dominio, se podría lograr **>75 tok/s en código y >65 tok/s en prosa simultáneamente**; hoy la mitigación limpia es elegir `qwen3_coder_30b` para programación y `qwen3_30b_moe` para uso mixto en español.
2. **Cancelación cooperativa en `410 ms`:** cambiar el cliente HTTP del `IdleConsolidator` a un socket no bloqueante o cerrar el socket explícitamente al disparar `abort_event` reduciría la latencia de cancelación de `410 ms` a `<20 ms`.
3. **Techo de cuantización `IQ2_M` (~2.7 bpw):** en hechos históricos específicos en español (`P4_es_ecuador`), 2.7 bpw en un modelo especializado en código no reemplaza memoria externa verificada o un quant `IQ3_XXS` (que requeriría `>13 GB` y más tráfico PCIe en 8 GB VRAM).
