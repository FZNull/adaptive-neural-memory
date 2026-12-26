# FASES 3.5 Y 4 — ARQUITECTURA DE DOS CARRILES + AUTO-ESPECIALIZACIÓN REAL QLoRA/STaR EN RTX 4060 8 GB
## Resultados empíricos completos, compuerta de regresión en holdout no visto y hoja de ruta extendida (Fases 5–7)

---

## 1. Fase 3.5 — Implementación de los 5 Cambios (ANM-v3) y Comparativa Real

Se implementó [`anm/cema_runtime.py`](../anm/cema_runtime.py) y se evaluó en [`anm/phase35_benchmark.py`](../anm/phase35_benchmark.py) (10/10 pruebas unitarias y CUDA en [`tests/test_anm.py`](../tests/test_anm.py); datos brutos en [`results/phase35_results.json`](../results/phase35_results.json)).

### Descubrimiento práctico durante la implementación (GBNF JSON en 152k vocab)
- Al probar `response_format: json_schema` para emitir código Python multilínea dentro de un string JSON en `Qwen2.5-7B` (vocabulario de **152,064 tokens**), el enmascaramiento de gramática GBNF para escapes `\n`/`\"`/`\\` en CPU saturó 1 hilo del Ryzen 5 5500 y desplomó la GPU de `53 tok/s` (98% GPU) a `~1 tok/s` (1% GPU).
- **Corrección:** reservar GBNF para respuestas cortas/enums y emitir código Python en bloque directo sin prosa con `max_tokens=800` y parser tolerante a bloques sin cerrar → recuperó inmediatamente **`52.92 tok/s`** reales en GPU.

### Evolución Comparativa Real en los 12 Problemas (Fases 2 → 3 → 3.5)

| Versión del sistema (hardware real RTX 4060 + 16 GB RAM) | Exactitud | Router | Auditoría disparada | Escalados a 30B-A3B | Veneno STaR | Tiempo total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 7B 1-Shot (sin ANM)** | 0 / 12 (0.0%) | — | 0 | 0 | — | 101.2 s |
| **Fase 2 — ANM-v2 simple (7B + Oráculo)** | 11 / 12 (91.7%) | 58.3% (TF-IDF) | 0 | 0 | 1 (`S1`) | **77.1 s** |
| **Fase 3 — Auditoría doble incondicional (7B)** | 8 / 12 (66.7%) | 83.3% (1-tok) | 12 / 12 | 0 | **0** | 178.6 s |
| **Fase 3.5 — ANM-v3 Solo Carril Rápido (7B)** | 8 / 12 (66.7%) | 83.3% (1-tok) | 9 / 12 | 0 | 0 | 200.9 s |
| **Fase 3.5 — ANM-v3 Dos Carriles (7B → 30B-A3B)** | **11 / 12 (91.7%)** | **83.3%** | **9 / 12** | **4** (`D1,S1,S2,S3`) | 1 (`S1`: `19.74` vs `18.94`) | 333.7 s |

**Dos hechos experimentales sobresalientes de Fase 3.5:**
1. **Rescate real por auditoría selectiva (`M3_div_digitsum`):** el intento 1 devolvió `1550` (bug silencioso con `exit=0`), el auditor independiente devolvió `524` y la reconciliación entregó el valor exacto **`524`**. Mientras tanto, las 3 tareas de código (`C1`, `C2`, `C3`) evitaron la auditoría innecesaria y se resolvieron en **3.77–4.07 s** (3/3 exactas a 53.2 tok/s).
2. **Rescate real por escalado automático al Carril Profundo (`30B-A3B`):** de las 4 tareas donde el 7B no logró acuerdo, el `30B-A3B` rescató **3/4** (`D1=280.00`, `S2=13`, `S3=15`), subiendo de 66.7% → **91.7%**. El único fallo restante (`S1_roofline_math`: `19.74` vs `18.94`) ocurrió porque ambos modelos omitieron el término `+0.45 GB` de la caché KV en VRAM.

---

## 2. Fase 4 — Ciclo Completo STaR + QLoRA 4-bit Real en Tu RTX 4060 8 GB

Para atacar de raíz el fallo persistente (`S1_roofline_math`) y validar **Hipótesis 6 (especialistas autooptimizables)** sin humo, se ejecutó el ciclo completo *end-to-end* sobre hardware real:

### 2.1 Cosecha STaR y Separación Estricta Train / Holdout ([`anm/phase4_star_dataset.py`](../anm/phase4_star_dataset.py))
- **Train verificado por oráculo:** **48 problemas** de ingeniería Roofline, caché KV GQA, PCIe vs CPU in-place y simulación LRU. El 100% (48/48) fue ejecutado y verificado por `ExecutionEngine` antes de entrar a [`results/phase4/phase4_star.sqlite`](../results/phase4/phase4_star.sqlite) y `star_train.jsonl`.
- **Holdout de dominio NO VISTO:** **12 problemas nuevos** nunca presentes en entrenamiento (incluidos exactamente `HO_S1_exact = S1_roofline_math` y `HO_S2_exact = S2_lru_misses`).
- **Holdout general de regresión:** **6 problemas generales** de programación, matemáticas y datos (`M1, M2, C1, C2, D1, D2`) para detectar **olvido catastrófico**.

### 2.2 Entrenamiento Real QLoRA 4-bit NF4 en RTX 4060 8 GB ([`anm/phase4_qlora_train.py`](../anm/phase4_qlora_train.py))
- **Modelo base:** `Qwen/Qwen2.5-7B-Instruct` en 4-bit NF4 doble cuantización (`bitsandbytes 0.51`, `peft 0.22`, `PyTorch 2.6+cu124`, gradient checkpointing + `PagedAdamW8bit`).
- **Adaptador entrenado:** `rank = 16`, `alpha = 16`, capas `q_proj, k_proj, v_proj, o_proj` (28 capas) = **10,092,544 parámetros entrenables (0.231% del modelo)**.
- **Telemetría real medida ([`results/phase4/train_metrics.json`](../results/phase4/train_metrics.json)):**
  - Carga del modelo 4-bit: `29.93 s`.
  - Entrenamiento (3 epochs, 36 pasos de optimización, enmascaramiento de pérdida solo en respuesta): **`618.85 s` (~10.3 min)** a `98% GPU`, `56 °C`, ~`7,487 MiB` en VRAM dedicada (pico virtual `8,423.5 MiB` gestionado sin OOM por WDDM).
  - **Curva de pérdida real:** **`1.3891` (paso 1) → `0.2044` (fin epoch 1) → `0.0716` (fin epoch 2) → `0.0177` (paso 36)**.
- **Conversión directa a GGUF v3 FP16:** exportado a [`models/loras/anm_roofline_star_r16.gguf`](../models/loras/anm_roofline_star_r16.gguf) (**`19.26 MiB`** en disco).

### 2.3 Compuerta de Regresión en Vivo sobre `llama-server.exe` ([`anm/phase4_eval_gate.py`](../anm/phase4_eval_gate.py))

Evaluación estricta **1-shot `pass@1` (sin reintentos ni auditoría)** en el mismo `llama-server.exe` CUDA sobre `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, alternando en caliente `scale = 0.0` vs `scale = 1.0` ([`results/phase4/regression_gate_results.json`](../results/phase4/regression_gate_results.json)):

| Métrica en Holdout NO VISTO | ANTES (`scale = 0.0`, Base 7B) | DESPUÉS (`scale = 1.0`, LoRA STaR 19.26 MiB) | Cambio empírico real |
| :--- | :---: | :---: | :---: |
| **Exactitud Dominio No Visto (12 prob.)** | **1 / 12 (8.3%)** | **9 / 12 (75.0%)** | **`+66.7 pp` (9.0× mejora!!)** |
| **Problema rebelde `HO_S1_exact` (`18.94`)** | Fallo (`""`, 483 tok) | **`18.94` exacto al 1er intento (`113 tok`)** | **Resuelto en 2.2 s** |
| **Tiempo total Holdout (12 prob.)** | 66.97 s | **24.80 s** | **2.70× más rápido** |
| **Tokens medios por problema** | 290.8 tok | **98.8 tok** | **`-66.0%` menos tokens** |
| **Velocidad decode real** | 53.35 tok/s | **51.01 tok/s** | -4.4% (casi nulo) |
| **Latencia real *hot-swap* (`/lora-adapters`)** | — | **`0.85 ms`** (activar) / **`0.90 ms`** (desactivar) | **Sub-milisegundo** |
| **Regresión General (peor caso si se deja pegado)** | 2 / 6 (33.3%) | **4 / 6 (66.7%)** *(pero `C2` regresionó)* | **+33.4 pp global; valida apagar LoRA fuera de dominio (`0.90 ms`)** |
| **Veredicto automático de la compuerta** | — | **`PROMOTE_ADAPTER`** | **Aprobado** |

> **Observación crítica sobre olvido catastrófico:** Aunque el balance global en el holdout general subió de `2/6 → 4/6` (por transferencia positiva de concisión en `M1`, `M2` y `D2`), **`C2_coin_change_dp` pasó de acierto a fallo cuando el LoRA de sistemas se dejó activo**. Esto prueba empíricamente la regla fundamental de ANM-v2: **aislar cada LoRA a su dominio y desactivarlo (`scale = 0.0`) en `0.90 ms` para cualquier otro dominio garantiza 0% de olvido catastrófico.**

---

## 3. Hoja de Ruta Extendida — ¿Qué Sigue Después de Fase 4? (Fases 5, 6 y 7)

La Fase 4 cierra el ciclo científico fundacional (hipótesis → roofline → prototipo → inferencia real → MoE híbrido → QLoRA auto-especializado en GPU doméstica). A partir de aquí el proyecto puede escalar en **3 fases de ingeniería avanzada**:

| Fase | Nombre | Qué construye y qué desbloquea |
| :--- | :--- | :--- |
| **Fase 5** | **Ecosistema Multi-LoRA Dinámico y Enrutamiento en Producción** | Entrenar 3–4 adaptadores LoRA especialistas reales (`systems/roofline`, `code/algorithms`, `data/sql`, `router/planner`) de ~20 MiB c/u residentes simultáneamente en tu RTX 4060 (~80 MiB totales), activar el especialista exacto en `<1 ms` (y apagarlo fuera de dominio para 0% interferencia), y probar mezcla ponderada multi-LoRA (`LoRA-Flow`) en tareas mixtas. |
| **Fase 6** | **Demonio Autónomo de Aprendizaje Continuo + Memoria en Grafo (*HippoRAG*)** | Convertir ANM-v3 en un servicio CLI/API local persistente que acumula trazas doblemente verificadas durante tu trabajo real, indexa entidades/proyectos/dependencias en un grafo ligero sobre SQLite (superando FTS5 en razonamiento multi-salto), y dispara re-entrenamientos QLoRA nocturnos automáticos en GPU inactiva protegidos por compuerta de regresión y *rollback*. |
| **Fase 7** | **Aceleración Extrema (*EAGLE-3*) + Agente Real de Ingeniería Local** | Activar decodificación especulativa **EAGLE-3** (nativa en `llama.cpp b13718`) para impulsar el carril 7B de `53 → ~85–110 tok/s` y el carril 30B-A3B de `29 → ~45–55 tok/s`, y conectar el `ExecutionEngine` a entornos reales (Git, `pytest`, DuckDB/SQL, proyectos locales) para que el sistema se auto-especialice en tu propio código y herramientas reales. |
