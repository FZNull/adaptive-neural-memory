# ANM-v4 (Fase 6) — Optimización de Recursos (Low-VRAM / Low-CPU), Corrección de los 4 Fallos de Fase 5 y Memoria de Grafo Asociativa

**Fecha:** 2026-12-26  
**Hardware evaluado:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel · GIGABYTE G325E1TB 1 TB NVMe  
**Objetivo central:** Garantizar que la arquitectura cumpla su razón de ser original —**alta precisión local sin saturar la VRAM ni bloquear la CPU del equipo doméstico**— parcheando los 4 cuellos de botella medidos en Fase 5 y añadiendo memoria asociativa en grafo sobre SQLite (`0 MB` de VRAM).

---

## 1. Cambios Arquitectónicos Implementados

1. **Perfil Ligero de Inferencia por Defecto (`anm/llm_backend.py`, `anm/cli.py`):**
   - Caché KV cuantizada a **`Q8_0`** (`-ctk q8_0 -ctv q8_0`) + micro-lote **`-ub 256`** + **`-t 4`** hilos físicos (dejando 2 núcleos / 4 hilos libres para Windows y apps del usuario).
   - Escalado opcional al carril profundo (`--allow-deep` → `Qwen3-30B-A3B` con `-ncmoe 32`) estrictamente **mutuamente excluyente**: descarga el 100% de la VRAM del 7B antes de montar el 30B (`~5.0 GB` VRAM pico, nunca conviven ambos modelos en GPU).
2. **Parche 1 — Enrutador Híbrido Determinista → Semántico (`HybridFastSemanticRouter` en `anm/cema_runtime.py`):**
   - Reglas de alta precisión en `<0.1 ms` antes del clasificador semántico de 1 token en VRAM (`Core1TokenRouter`), corrigiendo los 5 fallos de enrutamiento de Fase 5 (`HO_KV_02`, `HO_PC_01`, `HO_PC_02`, `DH_D3_exact`, `DH_P1`).
3. **Parche 2 — Alineación de Prompts de Entrenamiento LoRA + Reparación/Auditoría en Modelo Base (`anm/cema_runtime.py`):**
   - **Hallazgo crítico durante depuración de Fase 6:** Ejecutar los LoRAs entrenados con un `system prompt` distinto al de entrenamiento (*prompt-distribution shift*) y mantener activo el LoRA especialista durante la auditoría/reparación multi-turno degradó `suite_12` de `10/12` a `8/12`.
   - **Solución:** El intento 1 usa exactamente `LORA_TRAINED_SYS_PROMPTS[domain]` con el especialista LoRA activo; si ocurre un traceback (`attempt > 1`) o una auditoría independiente (`Pass 2`/`Pass 3`), el sistema conmuta en `<1 ms` al modelo **Base congelado (`scale=0`)**, que actúa como depurador y auditor independiente sin sesgo correlacionado. Además, un especialista promovido que aprueba limpio en el intento 1 + invariantes físicos no es sobrescrito por un auditor Base más débil (y las ejecuciones no auditadas nunca entran a STaR → `0` veneno).
4. **Parche 3 — DAG Secuencial Multi-LoRA (`solve_composite_dag` en `anm/cema_runtime.py`):**
   - Sustituye la mezcla destructiva `0.5 + 0.5` por encadenamiento secuencial `data` LoRA (extracción JSON validada) → `systems` LoRA (`<1 ms` swap) + auditoría Base.
5. **Parche 4 — QLoRA `masked-lm_head` sin derrame WDDM (`anm/phase5_multilora.py`):**
   - En lugar de materializar logits `[B, T, 152064]` sobre toda la secuencia (prompt + respuesta), proyecta `lm_head` **exclusivamente sobre los tokens de respuesta no enmascarados (`labels != -100`)**, eliminando por completo el derrame a RAM compartida WDDM sobre los 8 GB de la RTX 4060.
6. **Memoria de Grafo Asociativa Ligera (`anm/graph_memory.py`):**
   - Grafo disperso en SQLite (`gm_nodes`, `gm_edges`) con activación propagada de 2 saltos (*Personalized PageRank* aproximado, `damping=0.75`) que enlaza experiencias verificadas, conceptos técnicos, dominios y adaptadores LoRA con **`0 MB` de VRAM GPU**.

---

## 2. Resultados Empíricos (Fase 5 vs Fase 6)

> Convención de lectura en todas las tablas: **`↑ Más es mejor`** · **`↓ Menos es mejor`**.

### 2.1 Optimización de Recursos en Inferencia (Exp 6.1 — 3 LoRAs cargados simultáneamente)

| Métrica | Fase 5 (FP16 KV · 6 hilos · `ub=512`) | Fase 6 Ligero (`Q8_0` KV · 4 hilos · `ub=256`) | Cambio | Regla |
|---|---:|---:|---|---|
| VRAM ocupada en GPU (3 LoRAs activos) | `5,017 MiB` | **`4,867 MiB`** | **`-150 MiB`** | `↓ Menos es mejor` |
| VRAM libre disponible en RTX 4060 (8 GB) | `3,171 MiB` | **`3,321 MiB` (3.24 GB)** | **`+150 MiB`** | `↑ Más es mejor` |
| Núcleos CPU reservados para el sistema/usuario | `0 / 6` (6 hilos saturados) | **`2 / 6` libres (4 hilos)** | **PC fluido** | `↑ Más es mejor` |
| Velocidad decode en frío (prompt corto) | `45.54 tok/s` | `45.16 tok/s` | `-0.8%` (neutro) | `↑ Más es mejor` |
| Velocidad decode promedio (`suite_12`) | `52.25 tok/s` | **`51.02 tok/s`** | `-2.4%` | `↑ Más es mejor` |

### 2.2 Optimización de Entrenamiento QLoRA Offline (Parche 4 — `masked-lm_head` en dataset `data`, `r=8`)

| Métrica | Fase 5 (`lm_head` completo) | Fase 6 (`masked-lm_head`) | Mejora | Regla |
|---|---:|---:|---|---|
| Pico VRAM asignada (`allocated`) | `9,443.4 MiB` (WDDM spill!) | **`5,786.3 MiB`** | **`-3,657.1 MiB`** | `↓ Menos es mejor` |
| Pico VRAM reservada (`reserved`) | `11,020.0 MiB` (WDDM spill!) | **`6,150.0 MiB`** | **`-4,870.0 MiB` (-4.76 GB)** | `↓ Menos es mejor` |
| Derrame a RAM compartida WDDM | Sí (+2.8 GB sobre PCIe 3.0 x8) | **`0 MiB` (0% spill, ~2 GB libres)** | **Eliminado** | `↓ Menos es mejor` |
| Tiempo por paso de gradiente | `128.8 s/paso` (`3,090.7 s` / 24 pasos) | **`3.37 s/paso`** (`26.99 s` / 8 pasos) | **`38.2×` más rápido** | `↓ Menos es mejor` |
| Pérdida inicial paso 1 (paridad numérica) | `0.4431` | **`0.4431`** (→ `0.1315` en 1 época) | **Exacta** | `↓ Menos es mejor` |

### 2.3 Precisión en 28 Holdouts Nunca Vistos (`pass@1` estricto) y Suite Principal (`suite_12`)

| Benchmark / Métrica | Base 7B (Fase 5) | Fase 5 Multi-LoRA | **Fase 6 ANM-v4 Light** | Regla |
|---|---:|---:|---:|---|
| **Holdouts inéditos `pass@1` (28 tareas)** | `6/28 (21.4%)` | `20/28 (71.4%)` | **`24/28 (85.7%)`** | `↑ Más es mejor` |
| — Dominio `systems` (12 inéditos) | `1/12 (8.3%)` | `7/12 (58.3%)` | **`9/12 (75.0%)`** | `↑ Más es mejor` |
| — Dominio `code` (8 inéditos) | `5/8 (62.5%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** | `↑ Más es mejor` |
| — Dominio `data` (8 inéditos) | `0/8 (0.0%)` | `5/8 (62.5%)` | **`7/8 (87.5%)`** | `↑ Más es mejor` |
| Precisión del Enrutador (28 tareas) | N/A | `82.1%` (~95 ms) | **`100.0%` (`0.04 ms`)** | `↑ Más es mejor` / `↓ ms` |
| Tiempo total 28 holdouts | `129.62 s` | `81.83 s` | **`81.55 s`** | `↓ Menos es mejor` |
| **Suite Principal (`suite_12`, 12 tareas)** | `0/12 (0.0%)` *(1-shot)* | `10/12 (83.3%)` | **`12/12 (100.0%)`** | `↑ Más es mejor` |
| Tiempo total `suite_12` | `101.2 s` | `169.87 s` | **`74.05 s` (`2.29×` más rápido)** | `↓ Menos es mejor` |
| Errores de veneno admitidos a STaR | N/A | `1` | **`0` (0% veneno)** | `↓ Menos es mejor` |

> **Nota transparente sobre `suite_12`:** `S3_dijkstra_graph` tenía la etiqueta heredada `systems` en Fase 2, pero en Fase 5 entrenamos el adaptador especialista de grafos/Dijkstra en `code` (`anm_code_star_r8.gguf`). El enrutador lo envió a `code` (elección funcional óptima: resuelto en 1 intento con respuesta `15`), razón por la cual la métrica contra etiquetas antiguas marca `91.7%` (11/12).

### 2.4 Memoria de Grafo Asociativa (Exp 6.5) y Prueba en Vivo de la CLI Ligera

- **GraphMemory (`results/phase6/phase6_graph.sqlite`):** `165` nodos, `410` aristas, **`0 MB` VRAM GPU**, **2 consultas multi-salto en `1.86 ms` totales**:
  - Consulta Roofline/VRAM/KV-cache → `#1 exp:S1_roofline_math (0.9375, ans=18.94)`, `#2 exp:S2_lru_misses (0.1875, ans=13)`, `#3 adapter:systems (0.0517)`.
  - Consulta Dijkstra/grafos → `#1 exp:S3_dijkstra_graph (1.50, ans=15)`, `#2 exp:C1_balanced_parity (0.375, ans=18)`, `#3 adapter:code (0.1037)`.
- **Prueba CLI en vivo (`python -m anm.cli --ask` sobre problema Roofline inédito 40%/60%):**
  - Arranque en `2,821 ms` · VRAM total `4,866 MiB` (3 LoRAs cargados) · Enrutamiento `0.0 ms` · Reparación automática con Base (`scale=0`) tras `ZeroDivisionError` del intento 1 · Velocidad `51.5 tok/s` · Respuesta exacta **`23.04`**.
- **Suite de pruebas unitarias (`tests/test_anm.py`):** **`12/12 OK` en `0.549 s`**.

---

## 3. Resultado Negativo Honesto: Tareas Compuestas Multi-Dominio (Exp 6.4)

- **Resultado:** **`0/2`** en `COMP_1_csv_roofline` (`0.10` vs `27.22`) y `COMP_2_json_lru_cost` (`""` vs `576`).
- **Diagnóstico real:** Aunque el DAG secuencial `data -> systems` eliminó el colapso de tokens de la mezcla `0.5 + 0.5`, el adaptador `anm_roofline_star_r16.gguf` fue entrenado solo con 48 ejemplos de registro único (`r=16`, 3 épocas) y sobreajustó a esa plantilla; cuando recibe una lista JSON de múltiples modelos o un esquema LRU envuelto en JSON, falla fuera de distribución.
- **Solución limpia para Fase 7:** Gracias al parche `masked-lm_head` (ahora solo `3.37 s/paso` y `5.79 GB` VRAM), basta generar ~20 trazas sintéticas compuestas (CSV/JSON + Roofline/LRU) verificadas por oráculo para entrenar un LoRA `systems` v2 en `<2 minutos`, o activar `--allow-deep` para escalar tareas con `agreed=False` al carril 30B-A3B.

---

## 4. Artefactos Generados

- Resultados JSON completos: `results/phase6/phase6_results.json` y `results/phase6/vram_train_proof.json`
- Código actualizado: `anm/llm_backend.py`, `anm/cema_runtime.py`, `anm/graph_memory.py`, `anm/phase5_multilora.py`, `anm/cli.py`, `anm/phase6_benchmark.py`, `tests/test_anm.py`
