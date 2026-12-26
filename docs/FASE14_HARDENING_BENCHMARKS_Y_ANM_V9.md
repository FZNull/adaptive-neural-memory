# Fase 14 — Endurecimiento Adversarial (ANM-v8.3), Benchmarks Rigurosos a 24K + KLD Real, y Diseño ANM-v9 (SRAC + Water-Filling)

Trabajo conjunto en tándem adversarial (**Antigravity + Claude Opus `xhigh`**) sobre el equipo de referencia (`AMD Ryzen 5 5500`, `NVIDIA RTX 4060 8 GB`, `1×16 GB DDR4-3200 Single-Channel`, `NVMe 1 TB`, `llama.cpp b13718`).

---

## 1. Bloque 1 — Endurecimiento de Seguridad y Núcleo (`ANM-v8.3 Pure Hardened`)

Todos los vectores encontrados en la revisión externa y en las **Rondas 1 y 2 de auditoría adversarial con Claude Opus (`xhigh`)** fueron cerrados y cubiertos por 16 pruebas unitarias y de explotación automatizadas ([`tests/test_anm.py`](../tests/test_anm.py), 100 % en verde):

1. **Sandbox OS Fail-Closed ([`anm/core/sandbox.py`](../anm/core/sandbox.py)):**
   - **Windows Job Object (`ctypes`)** con `KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION | ACTIVE_PROCESS=1 | PROCESS_MEMORY=512 MiB` en modo *fail-closed* (rechaza ejecutar si falla `CreateJobObjectW` o `AssignProcessToJobObject`), entorno limpio (`SYSTEMROOT` únicamente) y `readline(1 MiB)`.
   - **Proceso único por ejecución + repuesto pre-calentado asíncrono (`2.07 ms` medidos en vivo)** — cero reutilización de estado (`json.dumps` / `sys.modules`).
   - **Validador AST estricto + Proxies `SimpleNamespace` sin objetos módulo reales:** bloquea imports no permitidos, atributos `_` / `co_*` / frames (`gi_frame`, `f_back`, etc.), `format`/`format_map`, y los **2 escapes críticos descubiertos en Ronda 2 por Claude Opus**:
     - `C1`: `functools.wraps(random.randint, (), ('__globals__',))(w)` → eliminado `wraps` del proxy de `functools`.
     - `A1`: `match ... case str(format=f):` (`ast.MatchClass.kwd_attrs`) y variables `__*` en `except`/`as`/`case`.
2. **Servidor HTTP y Puerta Trasera ([`anm/core/server.py`](../anm/core/server.py), [`anm/core/backend.py`](../anm/core/backend.py), [`anm/core/agent.py`](../anm/core/agent.py)):**
   - Eliminado `Access-Control-Allow-Origin: *`. Validación estricta de `Host` (anti DNS rebinding), `Origin` (rechaza `null` y orígenes externos), `Sec-Fetch-Site`, `Content-Type: application/json`, límite de cuerpo `2 MiB`, token aleatorio por sesión `X-ANM-Token` (`hmac.compare_digest` UTF-8) en `/api/*` y clave persistente Bearer en `%LOCALAPPDATA%\anm\api_key` para `/v1/*` (con herramientas **desactivadas** en `/v1/*`).
   - `llama-server.exe` protegido con `--api-key` aleatorio y `--no-slots` (verificado en vivo: `/v1/models` y `/slots` devuelven `HTTP 401`).
   - Eliminada toda auto-ejecución en `intent == "code"` (solo guardia AST de sintaxis `<0.5 ms` y botón explícito **"Ejecutar"** en la UI).
   - **Stop cliente en `</run_python>`** evaluado solo sobre `delta.content` (nunca corta `<think>`), soporte multi-ronda (hasta 2 rondas) y `CancelHandle` por petición.
3. **Invariancia KV + Memoria Sin Pérdida ([`anm/core/memory.py`](../anm/core/memory.py)):**
   - `INVARIANT_SYSTEM_PROMPT` 100 % inmutable (verificado en vivo: **`96.48 %` de KV cache hit** en Turno 2, TTFT `223.7 ms`).
   - Reemplazados los resúmenes recursivos y el recorte de 450 caracteres por **SQLite WAL FTS5/BM25** (`unicode61 remove_diacritics 2`), tabla versionada `facts` + `facts_log` append-only (protegida contra sobrescritura por inferencias del asistente), prevención de auto-reindexación del bloque de recall (`M3`) y recorte por lotes en fronteras de turno completo.

---

## 2. Bloque 2 — Benchmarks Rigurosos a 24K Llenos y Baselines Justos (`Exp 14.1`)

Protocolo estricto ([`experiments/phase14_exp1_ubatch_and_hybrid_moe.py`](../experiments/phase14_exp1_ubatch_and_hybrid_moe.py), datos en [`results/phase14/exp1_ubatch_and_hybrid.json`](../results/phase14/exp1_ubatch_and_hybrid.json)):
- Caché MoE fija (`auto_size_vram=False`), `-cram 0`, nonce único al inicio (`cache_n = 0..3`), `nvidia-smi dmon -s pucvt` y contadores de Windows (`Pages Input/sec`, `Shared GPU`).
- Comparativa directa contra el **baseline justo de `llama.cpp` (`--moe-cache-fit` Top-8)**, n=1 corrida por configuración.

| Configuración (Contexto 32K · 23.4K–24.1K tokens reales) | Prefill 24K (↓) | Prefill (tok/s ↑) | **Decode @ 24K llenos (↑)** | Turno 2 @ 24K (↑) | Turno 2 TTFT (↓) | Corto pre → post-24K (↑) | VRAM (MiB ↓) | Aguja |
|---|---|---|---|---|---|---|---|---|
| Stock `Qwen3-30B` `--moe-cache-fit` Top-8 | `58.68 s` | `411.1` | `21.35 tok/s` | `22.47 tok/s` | `508 ms` | `45.27 → 53.14 tok/s` | `6,625` | ✅ |
| ANM `Qwen3-30B` Top-6 `-ub 256` (previo) | `82.75 s` | `291.5` | `24.73 tok/s` | `24.58 tok/s` | `373 ms` | `43.86 → 67.70 tok/s` | `6,891` | ✅ |
| ANM `Qwen3-30B` Top-6 `-ub 512` | `51.05 s` | `472.6` | `25.11 tok/s` | `24.11 tok/s` | `377 ms` | `66.21 → 56.76 tok/s` | `6,900` | ✅ |
| ANM `Qwen3-30B` Top-6 `-ub 1024` | `34.83 s` | `692.7` | `24.99 tok/s` | `23.67 tok/s` | `390 ms` | `66.12 → 66.24 tok/s` | `6,956` | ✅ |
| **ANM `Qwen3-30B` Top-6 `-ub 2048`** | **`24.93 s`** | **`967.9`** | `25.56 tok/s` | `24.31 tok/s` | `411 ms` | `64.34 → 70.17 tok/s` | `7,165` | ✅ |
| Control `Qwen3-30B` `-ub 2048 --no-op-offload` | `197.22 s` | `122.3` | `25.89 tok/s` | `24.95 tok/s` | `880 ms` | `59.31 → 70.79 tok/s` | `7,064` | ✅ |
| `Qwen3-Coder-30B` `-ub 1024`, `draft_ub 64 → 256` | `40.11 → 35.69 s` | `601 → 676` | `22.76 → 23.64 tok/s` | `24.41 → 24.94 tok/s` | `377 → 379 ms` | pre `39.19→51.06` / post `46.48→38.84` | `7,170 → 7,411` | ✅ |
| Stock `Qwen3.5-35B` `--moe-cache-fit` Top-8 | `72.54 s` | `322.8` | `39.12 tok/s` | `42.87 tok/s` | `1,032 ms` | `16.34 → 55.54 tok/s` | `6,622` | ✅ |
| ANM `Qwen3.5-35B` Top-8 `-ub 1024` | `35.14 s` | `666.5` | `42.81 tok/s` | `40.39 tok/s` | `1,049 ms` | `54.62 → 57.49 tok/s` | `7,114` | ✅ |
| **ANM `Qwen3.5-35B` Top-6 `-ub 1024` (Flagship)** | `32.54 s` | `719.6` | **`50.96 tok/s`** | **`48.67 tok/s`** | **`692 ms`** | `66.14 → 56.50 tok/s` | `7,073` | ✅ |
| ANM `Qwen3.5-35B` Top-4 `-ub 1024` | `29.02 s` | `806.9` | **`57.22 tok/s`** | **`60.26 tok/s`** | **`543 ms`** | `72.61 → 76.93 tok/s` | `7,093` | ✅ |

**Hallazgos decisivos de Exp 14.1:**
1. **Prefill `-ub 2048` acelera `3.32×` (`82.75 s → 24.93 s`)** y en la mayoría de corridas (`-ub 256/1024/2048` y `--no-op-offload`) el decode corto post-24K iguala o supera al previo (`64.34 → 70.17 tok/s` en `-ub 2048`, aunque con `n=1` hubo varianza en `-ub 512`: `66.21 → 56.76` y en `Coder draft_ub=256`: post `38.84` vs pre `51.06`), indicando que el cuello principal a 24K en `Qwen3-30B` es el coste de atención completa de 48 capas (`~25 tok/s`), no una destrucción permanente de la caché.
2. **`Qwen3.5-35B-A3B` (35B, solo 10 capas de atención completa + 30 Gated-DeltaNet + 256 expertos finos + 1 compartido)** rompe el muro de 24K tokens: **`50.96 tok/s` a 23.4K tokens llenos con Top-6** (**`2.39×`** frente a `Qwen3-30B` stock `--moe-cache-fit` `21.35 tok/s`; frente a `Qwen3.5-35B` stock `--moe-cache-fit` Top-8 `39.12 tok/s`, la ganancia a **igual Top-8** es **`1.09×` decode / `2.06×` prefill**, y subiendo a **Top-6** llega a **`1.30×` decode / `2.23×` prefill**).
3. `Pages Input/sec = 0.0/s` en las 12 corridas (cero paginación NVMe). Los `4,114–4,354 MiB` (`4.02–4.25 GiB`) de *Shared GPU* en `Qwen3-30B` corresponden a `pin: pinned 3993 MiB` de pesos mmap en host pinned CUDA (confirmado en logs de `llama-perplexity`), no a OOM.

---

## 3. Divergencia KL Real (`Exp 14.2` con `llama-perplexity.exe`)

Corpus fijo español + código Python (`eval_corpus_es_code.txt`, `sha256 = 779d6f2c9422cb91`, `8 chunks × 512 = 4,096` tokens, datos en [`results/phase14/exp2_kld_real.json`](../results/phase14/exp2_kld_real.json)):

### A. `Qwen3-30B-A3B` vs Referencia Oro `Q4_K_M Top-8 f16KV` (`PPL = 8.580 ± 0.549`)
| Variante | Mean KLD (nats ↓) | Median KLD (↓) | Same Top-1 (↑) | RMS Δp (↓) | Conclusión honesta |
|---|---:|---:|---:|---:|---|
| `IQ3_XXS Top-8 q4KV` (`12.0 GiB`) | **`0.0837 ± 0.0036`** | `0.0343` | **`86.81 %`** | **`8.07 %`** | Claramente más fiel que `IQ2_M` (corrige el ruido de n=10 en Fase 12) |
| `IQ2_M Top-8 q4KV` (`10.1 GiB`) | `0.1145 ± 0.0043` | `0.0507` | `83.78 %` | `10.06 %` | Base 2.7 bpw |
| `IQ2_M Top-7 q4KV` | `0.1294 ± 0.0061` | `0.0562` | `84.27 %` | `10.62 %` | Coste pequeño (`+0.015` nats vs Top-8) |
| `IQ2_M Top-6 q4KV` | `0.1657 ± 0.0062` | `0.0831` | `81.23 %` | `12.29 %` | `+0.051` nats vs Top-8 (compromiso medible, **no** "0% pérdida") |
| `IQ2_M Top-6 q8K_q4V` | **`0.1440 ± 0.0078`** | `0.0659` | **`83.24 %`** | `10.91 %` | Recupera `+2.01 pp` Top-1, pero el binario avisa falta de kernel FA `q8_0-q4_0` (convierte a `f16` en decode) |
| `IQ2_M Top-5 q4KV` | `0.2481 ± 0.0104` | `0.1195` | `78.38 %` | `14.75 %` | Caída abrupta (`+0.134` nats) — descartado |

### B. `Qwen3.5-35B-A3B` (`10.61 GiB`, vocab 248K · `PPL = 8.402 ± 0.508` sobre su propio tokenizador)
*(Nota metodológica: `Qwen3.5-35B` y `Qwen3-30B` usan tokenizadores distintos —248K vs 152K vocab— y además sus errores estándar `±0.51 / ±0.55` se solapan, por lo que sus PPL brutas no son directamente comparables entre familias; cada tabla KLD compara dentro de su propia familia.)*

| Variante | Mean KLD vs Top-8 (nats ↓) | Median KLD (↓) | Same Top-1 (↑) | RMS Δp (↓) | Decode @ 24K (↑) |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-35B Top-8` (Ref) | `0.0000` | `0.0000` | `100.0 %` | `0.00 %` | `42.81 tok/s` |
| **`Qwen3.5-35B Top-6` (Mejor compromiso probado)** | **`0.0603 ± 0.0019`** | **`0.0338`** | **`89.27 %`** | **`6.19 %`** | **`50.96 tok/s`** |
| `Qwen3.5-35B Top-4` | `0.2562 ± 0.0081` | `0.1441` | `76.96 %` | `13.19 %` | `57.22 tok/s` |

Entre los 3 puntos medidos (`Top-8 / Top-6 / Top-4`), `Top-6` ofrece el mejor compromiso calidad/velocidad (`0.0603` nats, `89.27 %` coincidencia Top-1, `50.96 tok/s` @ 24K), mientras `Top-4` cuadruplica la divergencia (`0.2562` nats) por `+6.3 tok/s`.

---

## 4. Diseño Arquitectónico Co-Diseñado ANM-v9 + Pruebas Físicas Pase C (`Exp 14.3`)

Co-diseñada con **Claude Opus (`xhigh`)** — reconociendo trabajos previos relacionados (**Any-Precision LLM 2024** y **Matryoshka Quantization 2025** en planos anidados sin duplicación; **HOBBIT 2024** en precisión mixta por experto; **AdapMoE 2024** en Top-K adaptativo) — medida en hardware real y tensores `Q4_K_M` reales en [`experiments/phase14_exp3_pase_c_and_anm_v9_gates.py`](../experiments/phase14_exp3_pase_c_and_anm_v9_gates.py) ([`results/phase14/exp3_pase_c_and_anm_v9_gates.json`](../results/phase14/exp3_pase_c_and_anm_v9_gates.json)) y prototipada en [`anm/v9_prototype.py`](../anm/v9_prototype.py):

### A. Microbenchmarks Físicos del Silicio (Pase C)
- **M1 (Contención DRAM DDR4 Single-Channel):** CPU solo = **`19.97 GB/s`**, H2D PCIe 3.0 x8 solo = **`6.66 GB/s`**, simultáneos = **`16.52 GB/s` CPU (`-17.3 %`) + `6.66 GB/s` H2D = `23.17 GB/s`** (saturación total del bus único DDR4).
- **M4 (Factibilidad hardware de SRAC en WDDM):** **`cuStreamWaitValue32 = true`** soportado nativamente en la RTX 4060 bajo WDDM; *round-trip* síncrono de 4 KB = **`26.8 µs`** (`p50 = 20.1 µs`, `1.28 ms/token` en 48 capas).
- **M6 (NVMe sin buffer real `FILE_FLAG_NO_BUFFERING`, bloques aleatorios de 1.6 MB sobre el GGUF `Q4_K_M` de 18.56 GB):** `QD=1` = `1.08 GB/s` (`1.522 ms/experto`) → **`QD=4` = `2.29 GB/s` (`0.715 ms/experto`, `2.12×` más rápido)**.

### B. Dos Mecanismos de ANM-v9 (Estado Exacto de Validación)
1. **SRAC (*Staggered Residual Asynchronous Cold-Expert Execution*) — *Factibilidad hardware M4 + modelo de latencia; KLD aún pendiente de prototipo C++*:**
   - Propone inyectar la contribución fría de la capa $L$ una capa tarde: $h_{L+1} = h_L + a_L + \text{hot}_L(u_L) + \text{cold}_{L-1}(u_{L-1})$.
   - Oculta la latencia síncrona ($T_L \approx \max(t_C, t_G)$) usando `cuStreamWaitValue32` (confirmado disponible en M4), pero altera el grafo de cómputo (`u_L` se evalúa sin `cold_{L-1}`), por lo que su ΔKLD real debe medirse con un parche `llama.cpp` antes de adoptarse.
2. **Router Water-Filling sobre Planos Residuales Anidados (`Base + P1`) + Poda Sin Renormalización — *Verificado en 8 expertos reales de `blk.0.ffn_gate_exps.weight` (`Qwen3-30B-A3B Q4_K_M`)*:**
   - **Contabilidad exacta de bits del prototipo:** cada plano 2-bit con 2×fp16 por grupo de 32 ocupa `12 B / 32 = 3.00 bpw` (`Base + P1 = 6.00 bpw`; con `group_size=64` baja a `2.50 bpw/plano` y con `P1_thin` a `g=128` baja a `2.25 bpw`, `Base + P1_thin = 5.25 bpw`).
   - **Ortogonalidad real (`mean |cos| = 0.0289`, `max cos = 0.0604`):** podar el experto #8 **sin renormalizar** da error `0.1157` vs `0.1313` renormalizando (**+13.5 % peor si renormalizas**; sustituciones *cache-aware* también quedan descartadas porque `cos << 0.5`).
   - **Plano residual único `P1 = quant_2bit(W_Q4 − deq(Base))`:** reduce el error relativo de salida **`3.57×`** (`0.3961 → 0.1108` con `g=32`, o **`2.75×`** a `0.1442` con `P1_thin g=128`) sin duplicar el modelo base en 16 GB de RAM.
   - **Water-Filling al MISMO presupuesto exacto de bytes (`8×Base = 24.0 bpw-sum` vs `2×(Base+P1) + 4×Base + 2×skip = 24.0 bpw-sum`):** baja el error MoE un **`-31.1 %`** (`0.3905 → 0.2690`) frente a `Base` uniforme; sin skip (`3×(Base+P1) + 5×Base = 33.0 bpw-sum`) baja a **`0.1889`** (`2.07×` menos error que `Base` uniforme).

### C. Techo Físico Honesto para 80B–100B+ en 8 GB VRAM + 16 GB Single-Channel DDR4
- Modelos **~80B con ~3B activos y expertos finos** (ej. `Qwen3-Next-80B-A3B`, ~26 GB IQ2): techo teórico `25–30 tok/s`, **realista `10–20 tok/s`** usando NVMe `QD=4` sin buffer + SRAC + Water-Filling.
- Modelos **100B+ con ≥10B activos** (≥1.2 GB/token fríos desde RAM/NVMe): límite físico duro **`≤5–8 tok/s`** independientemente de la caché.
