# ANM-v7 (Fase 9) — Núcleo Limpio Universal (`anm/core/`), Streaming SSE, API OpenAI y Benchmark Multi-Familia (Qwen3.5 · DeepSeek-R1 · GLM-4.7-Flash · Qwen3-30B)

**Fecha:** 2026-12-26  
**Hardware evaluado:** AMD Ryzen 5 5500 (6C/12T) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · 1×16 GB DDR4-3200 Single-Channel · GIGABYTE G325E1TB 1 TB NVMe  
**Meta de Fase 9:** Reconstruir la arquitectura de ejecución desde cero sin dependencias de código viejo de Fases 2–8, haciéndola **100% agnóstica al modelo**, bilingüe (ES/EN), con streaming SSE real, API compatible con OpenAI (`/v1/*`), y validándola cara a cara en **4 familias arquitectónicas completamente distintas**.

---

## 1. Arquitectura Limpia `anm/core/` (6 módulos, cero acoplamiento heredado)

1. **`anm/core/registry.py`:** Registro universal con autodescubrimiento de familias (`qwen35`, `deepseek`, `glm`, `qwen3_moe`, `qwen25`, más cualquier GGUF colocado en `models/custom/*.gguf`), asignando automáticamente `DFlash2`, `--moe-cache-fit`, `Q4_0/Q8_0` KV y control de *thinking*.
2. **`anm/core/sandbox.py`:** Worker Python persistente aislado (`0.2 ms/llamada`, auto-respawn ante timeouts), separador `<think>...</think>` y evaluador aritmético AST exacto (`0.07 ms`, precedencia `/` real, 0 alucinaciones).
3. **`anm/core/router.py`:** Enrutador bilingüe (ES + EN) `<0.1 ms` sin llamada LLM que clasifica en `direct_math`, `code` (siempre muestra código completo + salida verificada!), `compute` (división real `/`, nunca `//` forzado), `deep_reason` (*thinking* adaptativo ON) y `chat` (streaming inmediato).
4. **`anm/core/backend.py`:** Motor streaming SSE sobre `llama-server`, caché KV de 3 niveles (`-cram 2048 -cdisk`), y **auto-warmup al cargar** para eliminar el arranque frío de `16 tok/s` en MoEs.
5. **`anm/core/memory.py`:** Historial conversacional multi-turno con **bloqueo de `system_prompt` del turno 1** (logrando `>95%` de reutilización de caché KV entre turnos) + `GraphMemory` SQLite (`0 MB` VRAM).
6. **`anm/core/agent.py` + `anm/core/server.py`:** Agente universal + interfaz web monocromática con streaming SSE real y endpoint estándar **OpenAI (`/v1/models`, `/v1/chat/completions`)**.

---

## 2. Benchmark Cruzado Multi-Familia (4 Arquitecturas Reales en Tu RTX 4060 8 GB)

> Convención: **`↑ Más es mejor`** · **`↓ Menos es mejor`**.

| Modelo y Familia Arquitectónica (todos sobre `anm/core/`) | Tareas verificadas `↑` | Vel. promedio `↑` | **Pico medido** `↑` | **TTFT promedio** `↓` | VRAM usada `↓` | VRAM libre `↑` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-9B`** (*Gated DeltaNet* + `DFlash2`, Alibaba) | **`4/4 (100%)`** | **`121.96 tok/s`** | **`239.52 tok/s`** | `277.6 ms` | `6,645 MiB` | `1,543 MiB` |
| **`DeepSeek-R1-0528-8B`** (*Dense Reasoning* + `DFlash2`, DeepSeek) | `3/4 (75%)`* | `76.45 tok/s` | `100.38 tok/s` | **`159.2 ms`** | **`6,230 MiB`** | **`1,958 MiB`** |
| **`GLM-4.7-Flash`** (**30B-A3B MLA + MoE** `--moe-cache-fit`, Zhipu AI) | **`4/4 (100%)`** | `27.13 tok/s` | `30.72 tok/s` | `2,126.7 ms` | `6,527 MiB` | `1,661 MiB` |
| **`Qwen3-30B-A3B`** (30B-A3B *Sparse MoE* `--moe-cache-fit` + warmup) | **`4/4 (100%)`** | **`42.02 tok/s`** | **`56.15 tok/s`** | `2,302.8 ms` | `6,530 MiB` | `1,658 MiB` |

*\*`DeepSeek-R1-0528-8B` es un modelo `always_thinks`: en `T4_compute_primes` agotó el límite inicial de `768` tokens pensando dentro de `<think>` antes de imprimir el bloque Python (corregido tras el benchmark subiendo el presupuesto de `always_thinks` a `1536`/`2560` tokens y acotando el razonamiento interno).*

### Comparativa Directa Antes (Prueba en Vivo Fase 8) vs Después (ANM-v7)

| Escenario exacto de tu prueba real | Antes (`live_demo.py` viejo) | **Ahora (`anm/core/` ANM-v7)** | Mejora |
|---|---|---|---|
| `"cuantos es 123+938 / 4"` | Alucinó `290.25` / `265.25` en `1,567 ms` (`general`) | **`357.5` exacto en `0.07–0.65 ms`** | **Error → Exacto · `>2,000×` más rápido** |
| `"cuanto es 3829 * 7163 / 9 + 5"` | Truncó con `//` a `3047463` en `565 ms` | **`3047463.555556` exacto en `0.07 ms`** | **Bug `//` eliminado** |
| `"dame el codigo para generar cadenas..."` | Ocultó el código y solo devolvió la salida | **Muestra código completo + salida verificada en sandbox (`113 tok/s`)** | **UX arreglada** |
| `Qwen3-30B-A3B` primer turno | `16.53 tok/s` · `7,672 ms` *(frío sin warmup)* | **`42.0–56.2 tok/s`** *(auto-warmup + `--moe-cache-fit`)* | **`3.4×` más rápido** |
| Enrutamiento en español | `66–477 ms` (fallback LLM en inglés) | **`0.05–0.21 ms`** (bilingüe determinista) | **`>1,000×` más rápido** |

---

## 3. Prueba de Contexto Largo Multi-Turno (~4,500–4,900 tokens) y Reutilización de Caché KV

| Modelo (`ctx=8192`, bloqueo de `system_prompt` del turno 1) | Turno 1 TTFT (frío) `↓` | **Turno 2 TTFT (caliente)** `↓` | **Speedup TTFT** `↑` | Tokens KV reutilizados `↑` | Vel. Turno 2 `↑` | Exactitud T1 / T2 `↑` |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-9B + DFlash2`** (*Gated DeltaNet*) | `2,143.5 ms` | **`279.2 ms`** | **`7.7×`** | **`4,914`** | **`185.66 tok/s`** | **`True / True`** |
| **`DeepSeek-R1-0528-8B + DFlash2`** | `2,028.5 ms` | **`111.5 ms`** | **`18.2×`** | **`4,630`** | **`98.74 tok/s`** | `False / False` *(over-thinking)* |
| **`GLM-4.7-Flash`** (30B MLA+MoE) | `16,145.6 ms` | **`675.6 ms`** | **`23.9×`** | **`4,161`** | `22.86 tok/s` | **`True / True`** |
| **`Qwen3-30B-A3B`** (30B MoE) | `14,118.7 ms` | **`750.9 ms`** | **`18.8×`** | **`4,668`** | **`40.30 tok/s`** | `True / False` |

---

## 4. Artefactos y Verificación

- **Pruebas unitarias:** `15/15 OK` ([tests/test_anm.py](file:///c:/Users/jhonz/Desktop/hipo/tests/test_anm.py)).
- **Resultados JSON:** [phase9_universal_results.json](file:///c:/Users/jhonz/Desktop/hipo/results/phase9/phase9_universal_results.json).
- **Núcleo limpio:** [registry.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/registry.py), [sandbox.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/sandbox.py), [router.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/router.py), [backend.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/backend.py), [memory.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/memory.py), [agent.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/agent.py), [server.py](file:///c:/Users/jhonz/Desktop/hipo/anm/core/server.py).
