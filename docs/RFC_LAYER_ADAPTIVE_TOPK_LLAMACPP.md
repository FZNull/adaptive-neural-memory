# RFC Técnico ANM-01 — Layer-Adaptive Top-K Routing (`expert_used_count_per_layer`) para `llama.cpp`

**Estado:** Especificación lista para compilar (pendiente de entorno con `nvcc` CUDA Toolkit + MSVC `cl.exe`; auditado en este PC: `nvcc=False`, `cl=False`).  
**Motivación empírica (Fase 10):**
- En `Qwen3-30B-A3B` (48 capas MoE, 128 expertos/capa), la poda uniforme `Top-8 → Top-6` dio **`+17.7%` a `+21.0%`** de velocidad con **0% pérdida de calidad** (`5/6` y `6/6` con `max_tokens=512`).
- La poda uniforme `Top-5` alcanzó **`84.08 tok/s`** pico pero degradó la precisión (`66.7%`) porque las capas de entrada (0–7) y salida (40–47) tienen mayor entropía de enrutamiento y requieren más expertos simultáneos.

## Diseño del Parche Mínimo en `llama.cpp`

### 1. Extensión de hiperparámetros (`src/llama-hparams.h`)
Añadir un arreglo por capa inicializado al valor uniforme `n_expert_used`:
```cpp
std::array<uint32_t, LLAMA_MAX_LAYERS> n_expert_used_arr;
uint32_t n_expert_used_il(uint32_t il) const {
    return n_expert_used_arr[il] > 0 ? n_expert_used_arr[il] : n_expert_used;
}
```

### 2. Parsing del override KV (`src/llama-model.cpp`)
Aceptar una cadena compacta por rangos vía `--override-kv`, por ejemplo:
```text
--override-kv qwen3moe.expert_used_schedule=str:0-5:8,6-41:5,42-47:8
```
Esto preserva `K=8` en las 12 capas críticas de entrada/salida (calidad de `Top-8`) y usa `K=5` en las 36 capas intermedias redundantes.

### 3. Uso en el grafo MoE (`src/models/qwen3moe.cpp` / `llm_build_moe_ffn`)
Sustituir el escalar `n_expert_used` en la construcción de cada capa `il` por `hparams.n_expert_used_il(il)`:
```cpp
const int64_t n_exp_used = hparams.n_expert_used_il(il);
```

## Estimación Analítica de Ganancia (Roofline)
- Expertos leídos por token en 48 capas:
  - Stock `Top-8`: `48 × 8 = 384` expertos/token (`1.00×`)
  - Uniforme `Top-6`: `48 × 6 = 288` expertos/token (`-25.0%` lecturas FFN)
  - **Schedule `0-5:8, 6-41:5, 42-47:8`**: `12 × 8 + 36 × 5 = 276` expertos/token (**`-28.1%` lecturas FFN**, con calidad esperada superior a `Top-6` uniforme y velocidad cercana a `Top-5` en `32K`).
- **Compilación cuando se instale CUDA Toolkit + Visual Studio Build Tools:**
  ```powershell
  cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
  cmake --build build --target llama-server
  ```
