# FASE 3 — DUELO REAL: ANM-v2 (7B VRAM) vs. MoE DISPERSO 30B-A3B HÍBRIDO
## Resultados empíricos en RTX 4060 8 GB + 1×16 GB RAM, evaluación crítica del futuro del proyecto y cambios recomendados

---

## 1. Experimentos Ejecutados en Fase 3 ([`anm/phase3_benchmark.py`](../anm/phase3_benchmark.py))

Se descargó y ejecutó un modelo real de **30 mil millones de parámetros** (`unsloth/Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf`, 10.85 GB, 48 capas MoE, ~3.3B activos/token) junto con las dos mejoras de Fase 3 (`Core1TokenRouter` y `DualVerificationAgent` con compuerta anti-contaminación STaR). Datos brutos en [`results/phase3_results.json`](../results/phase3_results.json).

### Exp 3.1 — Perfilado Real de un Modelo 30B-A3B en 8 GB VRAM + 1×16 GB Single-Channel RAM

| Configuración (`--n-cpu-moe` / 48 capas MoE) | Arranque (ms) | VRAM usada (MiB) | Prefill 516 tok (ms) | Prefill (tok/s) | Decode real (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MoE_AllExpertsCPU (-ncmoe 48)`** | 2,626 | **1,768** | 21,306.7 | 24.22 | **15.03** |
| **`MoE_Hybrid_32CPU_16GPU (-ncmoe 32)`** | 5,597 | **5,054** | 1,976.5 | 261.06 | **26.07** |
| **`MoE_Hybrid_26CPU_22GPU (-ncmoe 26)`** | 4,284 | **6,195** | **1,641.0** | **314.45** | **29.24** |

**Hallazgo central:** Un modelo de **30B parámetros** corrió de forma totalmente interactiva a **`29.24 tok/s`** y **`314.45 tok/s` de prefill** en tu hardware **actual** (RTX 4060 8 GB + 1×16 GB single-channel), usando `6,195 MiB` de VRAM (dejando ~1.9 GiB libres) y sin gastar un dólar en hardware. Es **6.05× más rápido** que un 7B denso en CPU (`4.83 tok/s`) y **2.38× más rápido** que un 7B denso con solo 29% en CPU (`12.26 tok/s`).

---

### Exp 3.2 — Evaluación de las Mejoras de Fase 3 sobre `Qwen2.5-7B-Instruct-Q4_K_M` (12 Problemas)

| Métrica | Fase 2 (TF-IDF + Oráculo simple, 3 intentos) | Fase 3 (`Core1TokenRouter` + Auditoría doble incondicional, 2 intentos) | Lectura científica honesta |
| :--- | :---: | :---: | :--- |
| **Precisión de enrutamiento** | 58.3% (7/12) | **83.3% (10/12)** en `105 ms` | Mejora clara con 0 VRAM extra. |
| **Contaminación de `star_candidates`** | 1 error silencioso (`S1`) | **0 errores (`0%` veneno)** | La compuerta de doble acuerdo funcionó al 100%. |
| **Exactitud final (12 problemas)** | **91.7% (11/12)** | **66.7% (8/12)** *(regresión)* | **Hallazgo real:** el prompt largo de auditoría + límite de 512 tokens y solo 2 intentos provocó truncamiento antes de cerrar ```` ```python ```` en `M1`, `D1` y `S1` (`ans_primary=""`). |
| **Tiempo total** | **77.05 s** | 178.59 s (+2.3×) | Ejecutar auditoría doble **incondicionalmente** en el 100% de las tareas duplica latencia sin mejorar tareas ya resueltas limpiamente. |

---

### Exp 3.3 — Duelo Directo: `Qwen3-30B-A3B` (1-Shot vs. ANM-v2) en 6 Problemas Difíciles + 3 Preguntas Abiertas

| Sistema (en tu RTX 4060 + 16 GB RAM) | Exactitud (6 difíciles) | Tiempo total | Decode medio | Comportamiento en `S1_roofline_math` (esperado: `18.94`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-30B-A3B` 1-Shot directo (sin ANM)** | **0 / 6 (0.0%)** | 147.99 s | 25.14 tok/s | Cortado a 512 tok discutiendo fórmulas. |
| **`Qwen2.5-7B` + ANM-v2 Fase 2** | **5 / 6 (83.3%)** | ~44 s (subconjunto) | 53.2 tok/s | Alucinó `7,824,998.4` (error de 400,000×) y contaminó SQLite. |
| **`Qwen3-30B-A3B` + ANM-v2 Fase 3** | **5 / 6 (83.3%)** | 232.76 s | 27.72 tok/s | Estimó **`20.45`** (orden de magnitud correcto) y **`dual_agreed=False`** bloqueó la entrada en `star_candidates` (**0% veneno**). |

En las **3 preguntas abiertas no verificables** (`Q1_pcie_vs_ram`, `Q2_lora_limits`, `Q3_star_collapse`), donde el oráculo Python no aplica, `Qwen3-30B-A3B` produjo explicaciones técnicas estructuradas y precisas a **`28.0–28.6 tok/s`** (~9.6 s por respuesta de 256 tokens).

---

## 2. Evaluación Crítica Honesta: ¿Tiene Futuro Este Proyecto y Qué Cambiar?

### ¿Tiene futuro?
- **Como motor de inferencia/offloading de bajo nivel propio (reescribir `mmap`/CUDA/gestión de tensores):** **NO.** `llama.cpp` y `KTransformers` avanzan con decenas de ingenieros especialistas en kernels CUDA/AVX; el propio `Exp 3.1` demuestra que `llama-server --n-cpu-moe 26` ya extrae **29.24 tok/s** de un 30B en tu equipo.
- **Como Runtime Cognitivo Consciente de Hardware encima de `llama.cpp`:** **SÍ, tiene futuro real (tanto académico como práctico).** Los experimentos demostraron un hecho duro: ni un 7B ni un 30B sin arquitectura cognitiva superaron **0%** en problemas cuantitativos/algorítmicos exactos; al añadir enrutamiento + ejecución determinista + verificación + memoria procedimental saltaron a **83%–92%** (y en 7B incluso **24% más rápido** que el modelo base).

### Cinco cambios concretos que aplicaría antes de Fase 4
1. **Arquitectura de dos carriles reales en 16 GB:** usar `7B Q4_K_M` (`53 tok/s`) para ciclos rápidos de código/herramientas y escalar a `Qwen3-30B-A3B` (`29 tok/s`, `--n-cpu-moe 26`) para tareas conceptuales o análisis complejo — abandonando la idea original de rotar muchos modelos 7B independientes.
2. **Salidas estructuradas (GBNF / `response_format` JSON) + auditoría selectiva (no incondicional):** obligar al modelo a emitir `{ "code": "..." }` elimina el fallo de truncamiento que causó la regresión de `Exp 3.2`; y la auditoría doble debe ejecutarse **solo** en fórmulas físicas/financieras, tras fallos de ejecución, o en segundo plano antes de admitir trazas a `star_candidates`.
3. **Delegar el 100% de la memoria de tensores a `llama.cpp`:** conservar [`anm/memory_manager.py`](../anm/memory_manager.py) únicamente como banco de pruebas de Fase 1; en producción usar nativamente `--n-cpu-moe`, `--lora-init-without-apply` y `--cache-reuse`.
4. **Enfocar los LoRAs de Fase 4 en especialización estrecha con oráculo fuerte:** no entrenar LoRAs genéricos ("matemáticas", "código"), donde `Qwen2.5-Coder-7B` o `Qwen3-30B-A3B` ya son fuertes, sino adaptadores para tu repositorio concreto, esquemas SQL, APIs internas o tareas repetitivas validadas por tests reales (`pytest`/compilador).
5. **Criterio racional de hardware:** hoy ya tienes 53 tok/s en 7B y 29 tok/s en 30B-A3B sin comprar nada. Solo cuando quieras subir el MoE de `UD-IQ2_M` (2 bits, que pierde precisión sutil en fórmulas como `S1`) a `Q4_K_M` (~18 GB) o a un MoE de 80B–100B, la única ampliación rentable es pasar de **1×16 GB single-channel** a **2×16 GB (32 GB) o 2×32 GB (64 GB) dual-channel**.
