# FASE 5 — ECOSISTEMA MULTI-LoRA DINÁMICO AISLADO POR DOMINIO + CLI DE PRODUCCIÓN ANM-v3
## Tres especialistas QLoRA reales residentes simultáneamente en 4.9 GB VRAM (`+40 MiB`), *hot-swap* en `0.56 ms` y comparativa sobre 28 problemas no vistos

---

## 1. Correcciones de Ingeniería Aplicadas Antes y Durante Fase 5

| Problema detectado en Fases 3.5–4 | Corrección aplicada | Evidencia empírica medida |
| :--- | :--- | :--- |
| **1. Deadlock silencioso de pipe Windows (64 KiB)** en sesiones largas de `llama-server` | Redirección de `stdout`/`stderr` de `llama-server` a archivo temporal limpio en [`anm/llm_backend.py`](../anm/llm_backend.py) + cambio de LoRA sincronizado y cacheado vía `POST /lora-adapters`. | Log superó `133 KB` (2× el antiguo límite) corriendo al `98% GPU`, `51.2 tok/s` y `0` realocaciones de grafo. |
| **2. Desbordamiento WDDM en entrenamiento QLoRA** | En [`anm/phase5_multilora.py`](../anm/phase5_multilora.py) se redujo a `rank=8`, `max_len=384`, `lm_head` en `bf16` y se añadió proyección `lm_head` **solo sobre tokens de respuesta** (`labels != -100`). | Prueba física directa en tu RTX 4060: `code` cupo en VRAM (`6,123 MiB`) y entrenó 24 pasos en **`72.3 s`**; `data` desbordó a WDDM (`9,443 MiB`) y tardó **`3,090.7 s`** (**acantilado de 42.7×** por PCIe 3.0 x8, ahora resuelto con el parche de proyección enmascarada). |
| **3. Omisión silenciosa de términos físicos (`S1`: `+0.45 GB KV cache`)** | Añadidos **invariantes físicos deterministas** (`check_output_invariants`) en [`anm/cema_runtime.py`](../anm/cema_runtime.py) (rangos de Pearson `[-1,1]`, tok/s `[0.001, 1000]` y presencia obligatoria del término `KV cache` en código). | Verificado con 11/11 pruebas en [`tests/test_anm.py`](../tests/test_anm.py) y resolvió en vivo `S1_roofline_math = 18.94` dentro de `suite_12`. |
| **4. Interferencia cruzada si un LoRA queda pegado** | Aislamiento estricto por dominio: enrutamiento sobre base limpia (`scale=0`) y activación exclusiva del LoRA del dominio en `<1 ms`. | `M1`, `M2`, `M3` corrieron en base limpia (`active_lora=null`, `54.0 tok/s`, **3/3 exactos**) y `C1`, `C2`, `C3` en LoRA `code` (**3/3 exactos** en 2.8–3.7 s). |

---

## 2. Tres Especialistas Reales Entrenados y Residentes a la Vez en Tu RTX 4060

| ID | Dominio | Archivo GGUF | Rango | Tamaño disco | Pérdida train | Tiempo train | Latencia *Hot-Swap* |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `0` | `systems` | [`anm_roofline_star_r16.gguf`](../models/loras/anm_roofline_star_r16.gguf) | `r=16` | `19.26 MiB` | `1.389 → 0.0177` | `618.9 s` | **`0.56 ms`** |
| `1` | `code` | [`anm_code_star_r8.gguf`](../models/loras/anm_code_star_r8.gguf) | `r=8` | `9.64 MiB` | `0.391 → 0.0075` | **`72.3 s`** | `24.04 ms` |
| `2` | `data` | [`anm_data_star_r8.gguf`](../models/loras/anm_data_star_r8.gguf) | `r=8` | `9.64 MiB` | `0.443 → 0.0075` | `3,090.7 s` *(spill WDDM)* | `15.95 ms` |
| — | `base` | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | — | `4,680 MiB` | congelado | — | **`0.64 ms`** |

- **Coste total de VRAM de los 3 especialistas cargados simultáneamente:** `4,856 MiB` (sin LoRAs) → **`4,896 MiB`** (con los 3 LoRAs) = **`+40 MiB` totales** (sobran >3.1 GiB de VRAM en tu RTX 4060).

---

## 3. Resultados Empíricos de Fase 5 ([`results/phase5/phase5_eval_results.json`](../results/phase5/phase5_eval_results.json))

### 3.1 Holdout Estricto de 28 Problemas NO VISTOS (`pass@1` sin reintentos, auto-enrutado)

| Dominio (problemas no vistos) | Base 7B (`scale=0`) | ANM-v3 Multi-LoRA Aislado | Ganancia | Tokens Base → Multi-LoRA |
| :--- | :---: | :---: | :---: | :---: |
| **`code` (8 no vistos)** | `5 / 8` (62.5%) | **`8 / 8` (100.0%)** | **`+37.5 pp`** | `213.8 → 164.2` (-23%) |
| **`data` (8 no vistos)** | `0 / 8` (0.0%) | **`5 / 8` (62.5%)** | **`+62.5 pp`** | `206.2 → 173.1` (-16%) |
| **`systems` (12 no vistos)** | `1 / 12` (8.3%) | **`7 / 12` (58.3%)** | **`+50.0 pp`** | `290.8 → 102.0` (-65%) |
| **TOTAL (28 no vistos)** | **`6 / 28` (21.4%) · `129.6 s`** | **`20 / 28` (71.4%) · `81.8 s`** | **`+50.0 pp` (3.3×) y `1.58×` más rápido** | Precisión router: `82.1%` |

### 3.2 Suite Completa de 12 Problemas (Solo Carril Rápido 7B Multi-LoRA, sin cargar el 30B)
- Subió de **`8 / 12 (66.7%)`** (Fase 3 / Fase 3.5 solo 7B) → **`10 / 12 (83.3%)`** únicamente en la RTX 4060 a **`52.25 tok/s`**, resolviendo por primera vez **`S1_roofline_math = 18.94`** en el 7B, **`D1_csv_latency = 280`** en `4.8 s` (vs 67.7 s antes) y **`C1–C3`** en `2.8–3.7 s` c/u.
- Los únicos 2 casos que fallaron en el carril rápido (`S2_lru_misses` marcado con `dual_agreed=false` y `S3_dijkstra_graph`) son exactamente los casos que el Carril Profundo `30B-A3B` ya demostró rescatar (`13` y `15`), dejando el sistema combinado de dos carriles en potencial **12/12**.

### 3.3 Hallazgo Negativo Honesto: Mezcla Estática Multi-LoRA (`0.5 systems + 0.5 data`)
- En las 2 tareas compuestas (`COMP_1_csv_roofline`, `COMP_2_json_lru_cost`), mezclar estáticamente `0.5 * LoRA_systems + 0.5 * LoRA_data` obtuvo **`0 / 2`** (igual que la base).
- **Conclusión científica:** sumar pesos de dos LoRAs entrenados independientemente en subespacios no alineados produce interferencia destructiva. Para tareas multi-dominio en ANM-v3 la vía superior es **encadenamiento secuencial DAG de LoRAs aislados** (*Paso 1 con `data` → Paso 2 con `systems`*, pagando solo `0.56 ms` de cambio entre pasos), no promedio estático de pesos.

---

## 4. Uso del CLI Interactivo ANM-v3 ([`anm/cli.py`](../anm/cli.py))

```powershell
# Consulta puntual con los 3 especialistas LoRA en tu RTX 4060:
python -m anm.cli --ask "Compute the exact KV cache size in GB for 48 layers, 4 KV heads, head_dim=128, 8192 tokens, FP16"

# Modo interactivo REPL:
python -m anm.cli
```
