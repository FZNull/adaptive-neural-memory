//! ANM-v13.1 Adaptive Fidelity Execution Planner (Universal MoE + Dense + Fragile Guard).
//!
//! Maps `(GgufModelInfo, HardwareProfile, FidelityMode, ctx_size)` into exact, safe
//! `llama-server` CLI flags, `ANM_PROFILE` + ANM-v13.1 (`DualGraph`, `SurgicalGate`,
//! `Top1Miss<=2`, `HotSet`, `AutoQ2K+N3`, `BookendBoost`, `NoEvict>8`) environment variables,
//! available-RAM-aware tiering, and honest Phase 14–21 empirical disclosures.

use crate::gguf::{AttentionKind, GgufModelInfo, ModelKind, RemoteGgufProbe};
use crate::hardware::HardwareProfile;
use crate::speculation::{plan_speculation, same_vocab, SpecMode, SpecPlan};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FidelityMode {
    Precision,
    Balanced,
    Fast,
    Turbo,
}

impl Default for FidelityMode {
    fn default() -> Self {
        FidelityMode::Balanced
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    VramResident,
    RamToVramCache,
    TightRamToVram,
    ThreeTierNvmeOverflow,
    CpuOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub model_id: String,
    pub model_name: String,
    pub fidelity_mode: FidelityMode,
    pub strategy_name: String,
    pub memory_tier: MemoryTier,
    pub memory_tier_label: String,
    pub anm_active: bool,
    pub ctx_size: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub threads: usize,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub moe_cache_mib: Option<u64>,
    pub cache_ram_mib: u32,
    pub ngl: u32,
    pub cpu_moe: bool,
    pub env_vars: BTreeMap<String, String>,
    pub cli_args_preview: Vec<String>,
    pub est_vram_usage_mib: u64,
    pub est_kv_mib: u64,
    pub est_kld_budget: String,
    pub rationale: Vec<String>,
    pub warnings: Vec<String>,
    #[serde(default)]
    pub speculation: Option<SpecPlan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteFitEstimate {
    pub memory_tier: MemoryTier,
    pub label: String,
    pub anm_recommended: bool,
    pub fits_disk: bool,
    pub notes: String,
}

pub fn estimate_remote_gguf_fit(
    file_name: &str,
    size_bytes: u64,
    hw: &HardwareProfile,
) -> RemoteFitEstimate {
    let size_mib = size_bytes / (1024 * 1024);
    let size_gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let fits_disk = hw.disk_free_gb > (size_gb + 2.0);
    let vram_budget = hw.gpu.vram_total_mib.saturating_sub(1400);
    let eff_ram = hw
        .ram_available_mib
        .max((hw.ram_total_mib as f64 * 0.62) as u64)
        .min(hw.ram_total_mib);
    let lower = file_name.to_lowercase();
    let likely_moe = lower.contains("a3b")
        || lower.contains("a10b")
        || lower.contains("a17b")
        || lower.contains("a22b")
        || lower.contains("a1b")
        || lower.contains("a2b")
        || lower.contains("a4b")
        || lower.contains("a6b")
        || lower.contains("moe")
        || lower.contains("mixtral")
        || lower.contains("glm-4.7")
        || lower.contains("deepseek-v")
        || lower.contains("deepseek-r1")
        || lower.contains("gpt-oss")
        || lower.contains("llama-4")
        || lower.contains("scout")
        || lower.contains("maverick")
        || lower.contains("qwen3-30b")
        || lower.contains("qwen3-coder-30b")
        || lower.contains("qwen3.5-35b")
        || lower.contains("qwen3.5-122b")
        || lower.contains("kimi")
        || lower.contains("minimax")
        || lower.contains("olmoe")
        || lower.contains("jamba")
        || lower.contains("arctic")
        || lower.contains("dbrx");

    if !hw.gpu.detected || hw.gpu.vram_total_mib < 2048 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::CpuOnly,
            label: "Solo CPU".to_string(),
            anm_recommended: false,
            fits_disk,
            notes: "Sin GPU NVIDIA dedicada; inferencia en RAM/CPU.".to_string(),
        };
    }

    if size_mib <= vram_budget {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::VramResident,
            label: "100% en VRAM".to_string(),
            anm_recommended: false,
            fits_disk,
            notes: format!("Cabe entero en {:.1} GiB de VRAM libre estimada.", vram_budget as f64 / 1024.0),
        };
    }

    if size_mib <= (eff_ram as f64 * 0.82) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::RamToVramCache,
            label: "RAM → Caché VRAM (ANM-v13.1)".to_string(),
            anm_recommended: likely_moe,
            fits_disk,
            notes: if likely_moe {
                "Óptimo para ANM-v13.1 Equilibrado (DualGraph + SurgicalGate + HotSet, 3.3×–3.9×).".to_string()
            } else {
                "Excede VRAM; se dividirá parcialmente entre GPU y RAM.".to_string()
            },
        };
    }

    if size_mib <= (hw.ram_total_mib as f64 * 0.94) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::TightRamToVram,
            label: "RAM Ajustada → VRAM".to_string(),
            anm_recommended: likely_moe,
            fits_disk,
            notes: "Cerca del límite de RAM libre; ANM-v13.1 usará -cram 0, HotSet y SurgicalGate.".to_string(),
        };
    }

    RemoteFitEstimate {
        memory_tier: MemoryTier::ThreeTierNvmeOverflow,
        label: "3 Niveles NVMe · AutoQ2K+N3".to_string(),
        anm_recommended: likely_moe,
        fits_disk,
        notes: "Supera VRAM y RAM: ANM-v13.1 AutoQ2K+N3 aporta 5.2×–6.3× sobre Stock con 1 solo GGUF.".to_string(),
    }
}

/// Computes an accurate remote hardware fit using verified binary GGUF header metadata.
pub fn estimate_remote_fit_with_probe(
    probe: &RemoteGgufProbe,
    size_bytes: u64,
    hw: &HardwareProfile,
) -> RemoteFitEstimate {
    let size_mib = size_bytes / (1024 * 1024);
    let size_gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let fits_disk = hw.disk_free_gb > (size_gb + 2.0);
    let vram_budget = hw.gpu.vram_total_mib.saturating_sub(1100);
    let eff_ram = hw
        .ram_available_mib
        .max((hw.ram_total_mib as f64 * 0.62) as u64)
        .min(hw.ram_total_mib);

    if probe.is_auxiliary || matches!(probe.model_kind, ModelKind::Draft | ModelKind::LoraAdapter) {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::CpuOnly,
            label: "Auxiliar (no ejecutable solo)".to_string(),
            anm_recommended: false,
            fits_disk,
            notes: format!(
                "Archivo auxiliar detectado por cabecera ({}, {} capas): no es un modelo de chat autónomo.",
                probe.architecture,
                probe.block_count.unwrap_or(0)
            ),
        };
    }

    if !probe.supported_by_engine {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::CpuOnly,
            label: format!("Arch no soportada ({})", probe.architecture),
            anm_recommended: false,
            fits_disk,
            notes: format!(
                "La arquitectura '{}' no está compilada en este binario llama.cpp/ANM.",
                probe.architecture
            ),
        };
    }

    if !hw.gpu.detected || hw.gpu.vram_total_mib < 2048 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::CpuOnly,
            label: "Solo CPU".to_string(),
            anm_recommended: false,
            fits_disk,
            notes: "Sin GPU NVIDIA dedicada; inferencia en RAM/CPU.".to_string(),
        };
    }

    if probe.model_kind != ModelKind::Moe {
        // Dense model: never suggest ANM MoE; check if it fits 100% VRAM with auto-ctx (4K-16K).
        if size_mib + 750 <= vram_budget {
            return RemoteFitEstimate {
                memory_tier: MemoryTier::VramResident,
                label: "Denso · 100% VRAM (CUDA)".to_string(),
                anm_recommended: false,
                fits_disk,
                notes: format!(
                    "Modelo denso ({}, {}L): cabe entero en VRAM ajustando contexto.",
                    probe.architecture,
                    probe.block_count.unwrap_or(0)
                ),
            };
        }
        return RemoteFitEstimate {
            memory_tier: MemoryTier::TightRamToVram,
            label: "Denso · Parcial RAM (lento)".to_string(),
            anm_recommended: false,
            fits_disk,
            notes: format!(
                "Modelo denso ({:.1} GB) supera VRAM libre: parte irá a RAM/CPU (~4–12 tok/s). ANM solo acelera MoE.",
                size_gb
            ),
        };
    }

    let exp_desc = match (probe.expert_count, probe.expert_used_count) {
        (Some(e), Some(k)) => format!("{e}E Top-{k}"),
        (Some(e), None) => format!("{e}E"),
        _ => "MoE".to_string(),
    };

    if size_mib + 700 <= vram_budget {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::VramResident,
            label: format!("MoE {exp_desc} · 100% VRAM"),
            anm_recommended: false,
            fits_disk,
            notes: format!("Cabe entero en VRAM ({}); ejecutará Top-K exacto a velocidad nativa.", probe.architecture),
        };
    }

    if size_mib <= (eff_ram as f64 * 0.85) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::RamToVramCache,
            label: format!("MoE {exp_desc} · ANM-v13.1 RAM→VRAM"),
            anm_recommended: true,
            fits_disk,
            notes: format!(
                "Verificado {} ({exp_desc}): óptimo para ANM-v13.1 Equilibrado (DualGraph + SurgicalGate + HotSet).",
                probe.architecture
            ),
        };
    }

    if size_mib <= (hw.ram_total_mib as f64 * 0.94) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::TightRamToVram,
            label: format!("MoE {exp_desc} · RAM Ajustada"),
            anm_recommended: true,
            fits_disk,
            notes: format!(
                "Verificado {} ({exp_desc}): cabe en RAM ajustada con -cram 0 + HotSet + SurgicalGate.",
                probe.architecture
            ),
        };
    }

    let ram_gb = hw.ram_total_mib as f64 / 1024.0;
    if size_gb > ram_gb * 3.5 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::ThreeTierNvmeOverflow,
            label: format!("MoE {exp_desc} · Excede NVMe práctico ({size_gb:.0} GB)"),
            anm_recommended: false,
            fits_disk,
            notes: format!(
                "Demasiado grande para {:.0} GB RAM + {:.1} GiB VRAM: streaming NVMe extremo (<3 tok/s).",
                ram_gb,
                hw.gpu.vram_total_mib as f64 / 1024.0
            ),
        };
    }

    RemoteFitEstimate {
        memory_tier: MemoryTier::ThreeTierNvmeOverflow,
        label: format!("MoE {exp_desc} · NVMe AutoQ2K+N3"),
        anm_recommended: true,
        fits_disk,
        notes: format!(
            "Verificado {} ({exp_desc}): supera RAM; ANM-v13.1 AutoQ2K+N3 acelera el streaming NVMe.",
            probe.architecture
        ),
    }
}

pub fn build_execution_plan(
    model: &GgufModelInfo,
    hw: &HardwareProfile,
    mode: FidelityMode,
    requested_ctx: Option<u32>,
) -> ExecutionPlan {
    build_execution_plan_with_models(model, hw, mode, requested_ctx, &[], None)
}

pub fn build_execution_plan_with_models(
    model: &GgufModelInfo,
    hw: &HardwareProfile,
    mode: FidelityMode,
    requested_ctx: Option<u32>,
    local_models: &[GgufModelInfo],
    dflash2: Option<&GgufModelInfo>,
) -> ExecutionPlan {
    let mut env_vars = BTreeMap::new();
    let mut rationale = Vec::new();
    let mut warnings = Vec::new();

    // Auto-detect an optional local DFlash2 drafter with an EXACT tokenizer fingerprint match.
    // On tight 8 GB GPUs at <=4K ctx, prefer the largest matching drafter (e.g. 563 MiB > 309 MiB,
    // +34% acceptance length); at larger ctx, prefer the smallest to preserve KV VRAM headroom.
    let auto_dflash2 = dflash2.or_else(|| {
        let wanted = std::env::var("ANM_DFLASH2_MODEL").ok();
        let mut matches: Vec<&GgufModelInfo> = local_models
            .iter()
            .filter(|c| {
                if c.path == model.path {
                    return false;
                }
                let is_df = c.architecture.eq_ignore_ascii_case("dflash")
                    || c.file_name.to_ascii_lowercase().contains("dflash");
                if !is_df || !same_vocab(model, c) {
                    return false;
                }
                if let Some(ref w) = wanted {
                    c.path.eq_ignore_ascii_case(w)
                        || c.file_name.eq_ignore_ascii_case(w)
                        || c.file_name.to_ascii_lowercase().contains(&w.to_ascii_lowercase())
                } else {
                    true
                }
            })
            .collect();
        matches.sort_by_key(|c| c.file_size_bytes);
        // Compact MoE drafters (e.g. 229 MiB Q4_K_M) stay 100% GPU with 0 CPU split and leave max MoE cache VRAM;
        // dense 8 GB stacks at <=4K ctx prefer the largest drafter (563 MiB > 309 MiB, +34% acceptance length).
        if model.model_kind == ModelKind::Moe || requested_ctx.unwrap_or(4096) > 4096 {
            matches.first().copied()
        } else {
            matches.last().copied()
        }
    });
    let spec_plan = plan_speculation(model, local_models, auto_dflash2);

    // Auto-detect a companion Repair LoRA in the same folder with matching architecture
    // (e.g. Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf: 2 output.weight tensors, 0 expert LoRA,
    // runs at 100% ANM-v14 speed via per-tensor has_expert_lora guard and kills chat/audit loops).
    let auto_repair_lora = if model.model_kind == ModelKind::Moe && model.estimated_bpw <= 2.75 {
        let model_dir = std::path::Path::new(&model.path).parent();
        local_models.iter().find(|c| {
            c.path != model.path
                && c.model_kind == ModelKind::LoraAdapter
                && c.architecture.eq_ignore_ascii_case(&model.architecture)
                && c.file_name.to_ascii_lowercase().contains("repair")
                && std::path::Path::new(&c.path).parent() == model_dir
        })
    } else {
        None
    };

    let model_mib = model.file_size_bytes / (1024 * 1024);
    let max_ctx = model.context_length.unwrap_or(32768).min(1_048_576);
    let total_vram = hw.gpu.vram_total_mib;
    let tight_vram_8g = hw.gpu.detected && total_vram <= 9000;
    let dense_dflash_tight_8g = tight_vram_8g
        && model.model_kind == ModelKind::Dense
        && model_mib >= 5500
        && spec_plan.mode == SpecMode::Dflash2;
    let moe_dflash_v14 = hw.gpu.detected
        && model.model_kind == ModelKind::Moe
        && spec_plan.mode == SpecMode::Dflash2
        && model.estimated_bpw <= 2.75
        && model_mib + 512 > total_vram;
    let arch_lower_early = model.architecture.to_ascii_lowercase();
    let pagekv_eligible = hw.gpu.detected
        && hw.ram_total_mib >= 12288
        && model.attention_kind != AttentionKind::MlaCompressed
        && !arch_lower_early.contains("deepseek")
        && !arch_lower_early.contains("loop");
    let dense_vram_cap = if hw.gpu.detected {
        let total_cap = total_vram.saturating_sub(420);
        if hw.gpu.vram_free_mib > 2048 {
            total_cap.min(hw.gpu.vram_free_mib.saturating_add(320))
        } else {
            total_cap
        }
    } else {
        0
    };
    let native_1m_dense_pagekv = !dense_dflash_tight_8g
        && model.model_kind == ModelKind::Dense
        && pagekv_eligible
        && max_ctx >= 1_048_576
        && model_mib + 350 <= dense_vram_cap;
    let default_ctx = match (&model.model_kind, &model.attention_kind) {
        (ModelKind::Dense, _) if dense_dflash_tight_8g => 4096,
        (ModelKind::Dense, _) if native_1m_dense_pagekv => 1_048_576,
        (ModelKind::Moe, _) if moe_dflash_v14 => 65536,
        (ModelKind::Moe, AttentionKind::HybridLinear) => 16384,
        (ModelKind::Moe, AttentionKind::StandardGqa) if tight_vram_8g => 8192,
        (ModelKind::Moe, _) => 16384,
        (ModelKind::Dense, _) if tight_vram_8g && model_mib >= 5500 => 4096,
        _ => 16384,
    };
    let ctx_size_initial = requested_ctx
        .unwrap_or(default_ctx)
        .clamp(2048, max_ctx.max(2048));
    let mut ctx_size = ctx_size_initial;

    // Universal safe KV quantization: NEVER apply q4_0 to Keys (corrupts Qwen2.5/Llama/outlier K-heads),
    // except verified tight-8GB dense+DFlash2 SWA stacks (Phase 26: 18/20 HE-20 lossless with q4_0 KV).
    // DeepSeek-V4 / V4.1 also requires type_k == type_v (llama-context.cpp:5442).
    let force_equal_kv = arch_lower_early == "deepseek4" || arch_lower_early == "deepseek41";
    let use_q8_q4_kv = !force_equal_kv
        && model.model_kind == ModelKind::Moe
        && (model.attention_kind == AttentionKind::StandardGqa || moe_dflash_v14)
        && tight_vram_8g;
    let cache_type_k = if dense_dflash_tight_8g { "q4_0".to_string() } else { "q8_0".to_string() };
    let cache_type_v = if dense_dflash_tight_8g || use_q8_q4_kv {
        "q4_0".to_string()
    } else {
        "q8_0".to_string()
    };
    let kv_quant_scale = if dense_dflash_tight_8g {
        1.0
    } else if use_q8_q4_kv {
        1.45
    } else {
        1.89
    };
    let calc_kv_mib = |ctx: u32| -> u64 {
        ((ctx as f64 / 1024.0) * model.estimated_kv_mib_per_1k_q4 * kv_quant_scale).ceil() as u64
    };
    let mut kv_mib = calc_kv_mib(ctx_size);

    // ANM-PageKV v2: demand-paged zero-touch Host-RAM full KV + multi-threaded AVX2 exact page routing -> GPU FlashAttention.
    // Activates whenever full KV exceeds VRAM (or ctx > 32K) while weights fit in GPU or MoE cache.
    let pagekv_budget: u32 = match mode {
        FidelityMode::Fast | FidelityMode::Turbo => 2048,
        _ => 4096,
    };
    let pagekv_recent: u32 = if pagekv_budget <= 2048 { 512 } else { 1024 };
    let use_pagekv = pagekv_eligible
        && ctx_size > pagekv_budget
        && ((model.model_kind == ModelKind::Dense
            && model_mib + 350 <= dense_vram_cap
            && (ctx_size >= 65536 || model_mib + kv_mib + 300 > dense_vram_cap))
            || (model.model_kind == ModelKind::Moe
                && ((!moe_dflash_v14 && ctx_size > 32768) || ctx_size > 131_072)));
    let full_host_kv_mib = kv_mib;
    if use_pagekv {
        // Only SWA KV + active gathered PageKV budget (<=4096 tok) consume VRAM; full KV lives demand-paged in RAM.
        kv_mib = calc_kv_mib(pagekv_budget).max(48);
        env_vars.insert("ANM_PAGEKV".into(), "1".into());
        env_vars.insert("ANM_PAGEKV_BUDGET".into(), pagekv_budget.to_string());
        env_vars.insert("ANM_PAGEKV_PAGE".into(), "32".into());
        env_vars.insert("ANM_PAGEKV_SINKS".into(), "256".into());
        env_vars.insert("ANM_PAGEKV_RECENT".into(), pagekv_recent.to_string());
    }
    // Use total VRAM minus realistic OS desktop reserve (1100 MiB) for planning stability,
    // while clamping against live free VRAM if a heavy app is open.
    let usable_vram = if hw.gpu.detected {
        let nominal = total_vram.saturating_sub(1100);
        if hw.gpu.vram_free_mib > 2048 {
            nominal.min(hw.gpu.vram_free_mib.saturating_sub(450))
        } else {
            nominal
        }
    } else {
        0
    };
    if !model.supported_by_engine {
        warnings.push(format!(
            "La arquitectura '{}' no está compilada en este motor llama.cpp/ANM y fallará al cargarse.",
            model.architecture
        ));
    }
    if hw.gpu.detected && hw.gpu.vram_used_mib >= 1800 {
        warnings.push(format!(
            "Otra app o juego usa actualmente {:.1} GiB de VRAM ({:.1} GiB libres): el caché se ajusta para evitar OOM y crecerá automáticamente cuando liberes la GPU.",
            hw.gpu.vram_used_mib as f64 / 1024.0,
            hw.gpu.vram_free_mib as f64 / 1024.0,
        ));
    }

    // Smart Dense auto-ctx step-down: fit 6.0–6.8 GB dense models 100% in 8 GB VRAM (25–55 tok/s)
    // before spilling layers to slow DDR4 RAM (~3–8 tok/s) when ANM-PageKV is not active.
    let mut dense_ctx_auto_fitted = false;
    if !use_pagekv
        && model.model_kind == ModelKind::Dense
        && hw.gpu.detected
        && requested_ctx.is_none()
        && dense_vram_cap >= 2048
        && model_mib + kv_mib + 300 > dense_vram_cap
    {
        for cand_ctx in [8192u32, 4096u32, 2048u32] {
            if cand_ctx < ctx_size {
                let cand_kv = calc_kv_mib(cand_ctx);
                if model_mib + cand_kv + 300 <= dense_vram_cap {
                    ctx_size = cand_ctx;
                    kv_mib = cand_kv;
                    dense_ctx_auto_fitted = true;
                    break;
                }
            }
        }
    }

    // Use blended available RAM (protects against optimistic plans when browser/apps occupy RAM)
    let eff_ram_mib = hw
        .ram_available_mib
        .max((hw.ram_total_mib as f64 * 0.62) as u64)
        .min(hw.ram_total_mib);

    let fits_all_vram = if model.model_kind == ModelKind::Dense {
        model_mib + kv_mib + 300 <= dense_vram_cap
    } else {
        model_mib + kv_mib + 420 <= usable_vram
    };

    let (memory_tier, memory_tier_label) = if !hw.gpu.detected || total_vram < 2048 {
        (MemoryTier::CpuOnly, "Solo CPU / RAM".to_string())
    } else if fits_all_vram {
        (
            MemoryTier::VramResident,
            if use_pagekv {
                let ctx_lbl = if ctx_size >= 1_048_576 {
                    "1M".to_string()
                } else {
                    format!("{}K", ctx_size / 1024)
                };
                format!("100% Pesos VRAM · KV {ctx_lbl} ANM-PageKV")
            } else if dense_ctx_auto_fitted {
                format!("100% Residente en VRAM (ctx {ctx_size})")
            } else {
                "100% Residente en VRAM".to_string()
            },
        )
    } else if model_mib <= (eff_ram_mib as f64 * 0.95) as u64 && model_mib <= (hw.ram_total_mib as f64 * 0.78) as u64 {
        (MemoryTier::RamToVramCache, "2 Niveles: RAM → Caché VRAM".to_string())
    } else if model_mib <= (hw.ram_total_mib as f64 * 0.94) as u64 {
        (MemoryTier::TightRamToVram, "2 Niveles (RAM Ajustada → VRAM)".to_string())
    } else {
        (MemoryTier::ThreeTierNvmeOverflow, "3 Niveles: NVMe → RAM → VRAM".to_string())
    };

    let tight_dense_8g = tight_vram_8g && model.model_kind == ModelKind::Dense && model_mib >= 5000;
    let batch_size: u32 = if dense_dflash_tight_8g {
        64
    } else if moe_dflash_v14 {
        128
    } else if tight_dense_8g {
        256
    } else if tight_vram_8g && model.model_kind == ModelKind::Moe {
        512
    } else {
        1024
    };
    let ubatch_size: u32 = if dense_dflash_tight_8g || moe_dflash_v14 {
        64
    } else if model.attention_kind == AttentionKind::HybridLinear && !tight_dense_8g {
        512
    } else if tight_vram_8g && (model.model_kind == ModelKind::Moe || tight_dense_8g) {
        256
    } else {
        512
    };

    // Non-MoE models: NEVER blindly force MoE flags
    if model.model_kind != ModelKind::Moe {
        let ngl = if !hw.gpu.detected {
            0
        } else if memory_tier == MemoryTier::VramResident || dense_dflash_tight_8g {
            99
        } else {
            let layers = model.block_count.unwrap_or(32);
            let per_layer = (model_mib / (layers as u64).max(1)).max(1);
            let fit = dense_vram_cap.saturating_sub(kv_mib + 350) / per_layer;
            (fit as u32).min(layers)
        };

        let strategy_name = match model.model_kind {
            ModelKind::Dense if dense_dflash_tight_8g && !use_pagekv => {
                "DFlash2 MMQ-Optimal (0% pérdida · CUDA Graphs)".to_string()
            }
            ModelKind::Dense if use_pagekv => {
                let ctx_lbl = if ctx_size >= 1_048_576 {
                    "1M".to_string()
                } else {
                    format!("{}K", ctx_size / 1024)
                };
                format!("ANM-PageKV v3 · Contexto {ctx_lbl} (AVX2 Q8×Q8)")
            }
            ModelKind::Dense => "Runtime Nativo Denso (CUDA Full/Split)".to_string(),
            ModelKind::Draft => "Modelo Borrador (no autónomo)".to_string(),
            ModelKind::LoraAdapter => "Adaptador LoRA (requiere modelo base)".to_string(),
            _ => "Runtime Estándar Compatible".to_string(),
        };

        if use_pagekv {
            rationale.push(format!(
                "ANM-PageKV v3 activo ({} · {:.2} GB, {}): pesos 100% en VRAM (ngl=99) y KV completo de {} tokens (~{:.2} GiB virtual bajo demanda en RAM) con enrutamiento exacto AVX2 Q8×Q8 + Batched MQ Verify (presupuesto activo {} tok → GPU FlashAttention).",
                model.architecture,
                model.file_size_gb,
                model.quant_label,
                ctx_size,
                full_host_kv_mib as f64 / 1024.0,
                pagekv_budget
            ));
        } else {
            rationale.push(format!(
                "Detectado {} ({:.2} GB, {}). ANM MoE se desactiva automáticamente para no interferir.",
                model.architecture, model.file_size_gb, model.quant_label
            ));
        }
        if dense_ctx_auto_fitted {
            rationale.push(format!(
                "Contexto ajustado automáticamente a {ctx_size} para mantener el modelo denso 100% en VRAM (ngl=99) y evitar derrame lento a RAM."
            ));
        } else if !use_pagekv && model.model_kind == ModelKind::Dense && memory_tier != MemoryTier::VramResident && hw.gpu.detected {
            warnings.push(format!(
                "Este modelo denso ({:.2} GB) excede tu VRAM libre: descargará capas a RAM/CPU (~4–12 tok/s). ANM solo acelera modelos MoE.",
                model.file_size_gb
            ));
        }
        if model.model_kind == ModelKind::LoraAdapter || model.model_kind == ModelKind::Draft {
            warnings.push("Este archivo es un auxiliar (MTP/DSpark/LoRA/Draft), no un modelo principal de chat.".to_string());
        }

        // Do not impose a hardcoded server-side --reasoning-budget cap; per-request ThinkingMode
        // (Auto / Off / Low / Medium / High / Xhigh) puts full reasoning control in the user's hands.
        let mut cli_args_preview = vec![
            "-ngl".into(),
            ngl.to_string(),
            "-c".into(),
            ctx_size.to_string(),
            "-fa".into(),
            "on".into(),
            "-ctk".into(),
            cache_type_k.clone(),
            "-ctv".into(),
            cache_type_v.clone(),
            "-b".into(),
            batch_size.to_string(),
            "-ub".into(),
            ubatch_size.to_string(),
            "-t".into(),
            hw.recommended_threads.to_string(),
        ];
        if use_pagekv || dense_dflash_tight_8g {
            cli_args_preview.push("-np".into());
            cli_args_preview.push("1".into());
            cli_args_preview.push("--no-warmup".into());
        }
        if dense_dflash_tight_8g {
            // Frees ~331 MiB embedding table from VRAM so target + DFlash2-563MiB stay clear of 8 GB WDDM spill.
            cli_args_preview.push("--load-mode".into());
            cli_args_preview.push("none".into());
            cli_args_preview.push("-ot".into());
            cli_args_preview.push("token_embd.weight=CPU".into());
        }
        // Attach exact universal speculation (MTP / DFlash2 / matched-vocab drafter / gated SuffixSpec n-gram)
        if spec_plan.mode != SpecMode::Off {
            for arg in &spec_plan.cli_args {
                cli_args_preview.push(arg.clone());
            }
            for (k, v) in &spec_plan.env_vars {
                env_vars.insert(k.clone(), v.clone());
            }
            rationale.push(spec_plan.rationale.clone());
        }

        return ExecutionPlan {
            model_id: model.id.clone(),
            model_name: model.display_name.clone(),
            fidelity_mode: mode,
            strategy_name,
            memory_tier,
            memory_tier_label,
            anm_active: use_pagekv,
            ctx_size,
            batch_size,
            ubatch_size,
            threads: hw.recommended_threads,
            cache_type_k,
            cache_type_v,
            moe_cache_mib: None,
            cache_ram_mib: 1024,
            ngl,
            cpu_moe: false,
            env_vars,
            cli_args_preview,
            est_vram_usage_mib: (model_mib + kv_mib + 400).min(total_vram),
            est_kv_mib: kv_mib,
            est_kld_budget: if use_pagekv {
                format!("Exacto ≤{pagekv_budget} tok · AVX2 Softmax-Mass >{pagekv_budget}")
            } else {
                "0.000 nats (exacto)".to_string()
            },
            rationale,
            warnings,
            speculation: Some(spec_plan),
        };
    }

    // MoE models: Universal ANM-v11 Adaptive Fidelity Routing
    let cpu_moe = memory_tier != MemoryTier::VramResident && hw.gpu.detected;
    let vocab_reserve_mib: u64 = if model.vocab_size.unwrap_or(0) >= 200_000 { 450 } else { 0 };
    let nonexpert_reserve_mib: u64 = match model.attention_kind {
        AttentionKind::HybridLinear => 1350,
        AttentionKind::MlaCompressed => 1450,
        _ => 1150,
    } + vocab_reserve_mib;
    let ub_reserve_mib = ((ubatch_size.saturating_sub(256)) / 4) as u64;
    let dflash_kv_mib: u64 = if moe_dflash_v14 {
        let rate = auto_dflash2
            .map(|d| d.estimated_kv_mib_per_1k_q4)
            .unwrap_or(1.4);
        ((ctx_size as f64 / 1024.0) * rate * 2.0).ceil() as u64
    } else {
        0
    };
    let moe_cache_mib = if cpu_moe {
        if moe_dflash_v14 {
            // Phase 27 verified 8 GB RTX 4060 layout (4K/32K/64K/128K): token_embd on CPU + compact DFlash2 +
            // Repair-LoRA + -b 128 -ub 64. Accounts for target KV + DFlash2 KV (sparse indexer is subtracted
            // once below) to keep peak VRAM <= 7,580 MiB clear of the 8 GB Windows WDDM cliff.
            let ctx_extra = (kv_mib + dflash_kv_mib).saturating_sub(42);
            let target = total_vram.saturating_sub(4040 + ctx_extra);
            let live_cap = if hw.gpu.vram_free_mib > 2048 {
                hw.gpu.vram_free_mib.saturating_sub(2650 + ctx_extra)
            } else {
                target
            };
            Some(target.min(live_cap.max(1600)).clamp(1600, total_vram.saturating_sub(4040).max(1600)))
        } else {
            let computed = usable_vram.saturating_sub(nonexpert_reserve_mib + kv_mib + ub_reserve_mib + 850);
            // Keep >= 3.7 GiB total VRAM headroom (+ vocab reserve for 248K+ embeddings) to prevent WDDM spill on 8 GB GPUs
            let wddm_safe_cap = total_vram.saturating_sub(3750 + vocab_reserve_mib).max(1600);
            Some(computed.clamp(1600, wddm_safe_cap))
        }
    } else {
        None
    };

    // Return OS page cache on tight/NVMe tiers (Phase 14 finding: `-cram 2048` starves Windows page cache)
    let cache_ram_mib: u32 = if cpu_moe { 0 } else { 1024 };

    // Always enable host-path MoE cache when cpu_moe is active so ANM hooks are live
    if cpu_moe {
        env_vars.insert("LLAMA_MOE_CACHE_IN_GRAPH".into(), "0".into());
    }

    let is_mla = model.attention_kind == AttentionKind::MlaCompressed;
    let arch_lower = model.architecture.to_lowercase();
    let quant_upper = model.quant_label.to_uppercase();
    let is_fragile_moe = model.estimated_bpw < 2.15
        || arch_lower.contains("loop")
        || quant_upper.starts_with("IQ1")
        || quant_upper.starts_with("TQ1");
    let can_auto_shadow = memory_tier == MemoryTier::ThreeTierNvmeOverflow
        && model.estimated_bpw >= 3.2
        && hw.disk_free_gb > (model.file_size_gb * 0.65 + 4.0);
    let cache_mib_val = moe_cache_mib.unwrap_or(4400);
    let shadow_vram_balanced = ((cache_mib_val * 35) / 100).clamp(600, 1800);
    let shadow_vram_fast = ((cache_mib_val * 45) / 100).clamp(600, 2200);

    // Scale router-mass & Top-1 tolerance cleanly with Top-K (Mixtral Top-2, GPT-OSS/GLM/LFM2 Top-4, Qwen/DS Top-6/8)
    let k_used = model.expert_used_count.unwrap_or(8).max(1);
    let (sg_avg, sg_layer, sg_t1miss, surg_bal, surg_fast) = if k_used <= 2 {
        ("0.92", "0.50", "0", "0.90", "0.85")
    } else if k_used <= 4 {
        ("0.88", "0.45", "1", "0.85", "0.80")
    } else {
        ("0.85", "0.35", "2", if can_auto_shadow { "0.75" } else { "0.80" }, "0.75")
    };

    // Universal ANM-v13.1 cross-session HotSet + prefill cache protection on every cached MoE
    if cpu_moe {
        env_vars.insert("ANM_HOTSET".into(), "1".into());
        env_vars.insert("ANM_CACHE_NO_EVICT_BATCH_GT".into(), "8".into());
    }

    let (strategy_name, est_kld_budget, anm_active) = if !cpu_moe {
        rationale.push("El modelo MoE cabe completamente en VRAM; se ejecuta Top-K exacto sin offloading.".into());
        ("VRAM Residente Exacto (Top-K)".to_string(), "0.000 nats".to_string(), false)
    } else if moe_dflash_v14 {
        // Phase 27 verified ANM-v14 stack (Qwen4-35B-A3B AD-IQ2_XXS on RTX 4060 8 GB):
        // Zero-Sync Unsplit CUDA Graph + Protected Cache-Biased Routing + 65K Lossless Draft Vocab + 95% HotSet.
        env_vars.insert("ANM_SPEC_GATE".into(), "0".into());
        env_vars.insert("ANM_CACHE_NO_EVICT_BATCH_GT".into(), "16".into());
        env_vars.insert("ANM_ASYNC_CPU".into(), "1".into());
        env_vars.insert("ANM_MAX_FILLS".into(), "2".into());
        env_vars.insert("ANM_PROMOTE_CRF".into(), "1.2".into());
        env_vars.insert("ANM_HOTSET".into(), "1".into());
        env_vars.insert("ANM_HOTSET_FRAC".into(), "0.95".into());
        env_vars.insert("ANM_UNSPLIT_MIN_FILL".into(), "0.90".into());
        env_vars.insert("ANM_DFLASH_VOCAB_LIMIT".into(), "65536".into());
        match mode {
            FidelityMode::Precision => {
                env_vars.insert("ANM_UNSPLIT_CPU_FALLBACK".into(), "1".into());
                env_vars.insert("ANM_UNSPLIT_EVERY".into(), "64".into());
                env_vars.insert("ANM_CACHE_BIAS".into(), "0.0".into());
                rationale.push("ANM-v14 Precisión (Zero-Drop Exact): grafo CUDA unsplit + fallback paralelo CPU para expertos fríos + DFlash2 65K vocab (0% cambio de enrutamiento, 19/20 HE-20, 58–77 tok/s).".into());
                ("ANM-v14 Precisión · DFlash2 Zero-Drop Exact".to_string(), "0.000 nats (19/20 HE-20)".to_string(), true)
            }
            FidelityMode::Balanced => {
                env_vars.insert("ANM_UNSPLIT_CPU_FALLBACK".into(), "1".into());
                env_vars.insert("ANM_UNSPLIT_EVERY".into(), "64".into());
                env_vars.insert("ANM_CACHE_BIAS".into(), "0.30".into());
                env_vars.insert("ANM_CACHE_PROT".into(), "4".into());
                env_vars.insert("ANM_CACHE_VERIFY_PROT".into(), "3".into());
                rationale.push("ANM-v14 Equilibrado (Zero-Drop Hybrid): Protected Cache-Biased Routing (Top-4/3 exactos) + fallback paralelo CPU sin descartes + DFlash2 65K vocab + HotSet 95% (18/20 HE-20, 69–93 tok/s).".into());
                ("ANM-v14 Equilibrado · DFlash2 Zero-Drop Hybrid".to_string(), "18/20 HE-20 · 0 expertos descartados".to_string(), true)
            }
            FidelityMode::Fast => {
                env_vars.insert("ANM_UNSPLIT_CPU_FALLBACK".into(), "0".into());
                env_vars.insert("ANM_UNSPLIT_EVERY".into(), "24".into());
                env_vars.insert("ANM_CACHE_BIAS".into(), "0.30".into());
                env_vars.insert("ANM_CACHE_PROT".into(), "4".into());
                env_vars.insert("ANM_CACHE_VERIFY_PROT".into(), "3".into());
                rationale.push("ANM-v14 Rápido (Unsplit u24): grafo CUDA persistente sin syncs WDDM + refresco LRU cada 24 pasos + Protected Cache-Biased Routing + DFlash2 65K vocab (18/20 HE-20, 82.4 tok/s promedio, 104.8 tok/s pico).".into());
                ("ANM-v14 Rápido · DFlash2 Unsplit 100+ tok/s".to_string(), "18/20 HE-20 (90% · pico 104.8 tok/s)".to_string(), true)
            }
            FidelityMode::Turbo => {
                env_vars.insert("ANM_UNSPLIT_CPU_FALLBACK".into(), "0".into());
                env_vars.insert("ANM_UNSPLIT_EVERY".into(), "32".into());
                env_vars.insert("ANM_CACHE_BIAS".into(), "0.35".into());
                env_vars.insert("ANM_CACHE_PROT".into(), "4".into());
                env_vars.insert("ANM_CACHE_VERIFY_PROT".into(), "3".into());
                rationale.push("ANM-v14 Turbo (Unsplit u32): máxima velocidad pura GPU con refresco cada 32 pasos y bias 0.35 (85–107 tok/s, riesgo leve de sintaxis en código estricto).".into());
                warnings.push("Modo Turbo prioriza velocidad bruta (15/20 HE-20 vs 18/20 en Rápido/Equilibrado).".into());
                ("ANM-v14 Turbo · DFlash2 Unsplit Max".to_string(), "15/20 HE-20 (borrador máximo)".to_string(), true)
            }
        }
    } else if is_fragile_moe && mode != FidelityMode::Precision {
        env_vars.insert("ANM_PROFILE".into(), "exact".into());
        warnings.push(format!(
            "Cuantización ultra-baja o arquitectura en bucle detectada ({}, {:.2} bpw): ANM-v13.1 fija Top-K exacto + HotSet automáticamente para evitar colapso.",
            model.quant_label, model.estimated_bpw
        ));
        rationale.push("ANM-v13.1 Exact Safe: Top-K exacto sin SpecGate + N1 HotSet persistente (0% pérdida de fidelidad).".into());
        ("ANM-v13.1 Exact Safe (Auto-Protegido)".to_string(), "0.000 nats (exacto)".to_string(), true)
    } else {
        match mode {
            FidelityMode::Precision => {
                env_vars.insert("ANM_PROFILE".into(), "exact".into());
                if can_auto_shadow {
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "1".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), shadow_vram_balanced.to_string());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "6".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE_W".into(), "0.30".into());
                    rationale.push(
                        "ANM-v13.1 Precisión + Batch ColdShadow AutoQ2K+N3: sombra Q2_K con promoción ponderada por router y PrefetchVirtualMemory.".into(),
                    );
                    ("ANM-v13.1 Precisión · Batch AutoQ2K+N3".to_string(), "~0.06–0.10 nats vs Q4 (HE 30/30 Qwen4-35B)".to_string(), true)
                } else {
                    rationale.push("ANM-v13.1 Precisión: Top-K exacto (0% aproximación) + N1 HotSet (arranque sin frío) + NoEvict>8.".into());
                    ("ANM-v13.1 Exact Top-K + HotSet".to_string(), "0.000 nats (exacto)".to_string(), true)
                }
            }
            FidelityMode::Balanced => {
                if can_auto_shadow {
                    // Phase 20 & 23 finding: single-pass Exact Top-K + AutoQ2K+N3 beats stacking Q4-only DualGraph/SpecGate
                    // on NVMe-spilling Q4 MoEs (19.2 vs 12.7 tok/s on Qwen3-30B Q4; 15.4–21.3 vs 11.4 on Qwen4-35B Q4).
                    env_vars.insert("ANM_PROFILE".into(), "exact".into());
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "1".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), shadow_vram_fast.to_string());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "6".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE_W".into(), "0.30".into());
                    rationale.push(
                        "ANM-v13.1 Equilibrado NVMe: single-pass Batch ColdShadow AutoQ2K+N3 + PrefetchVirtualMemory (2.88× wall-clock vs Stock en Qwen4-35B Q4, HE 30/30).".into(),
                    );
                    (
                        "ANM-v13.1 Equilibrado · Batch AutoQ2K+N3".to_string(),
                        "~0.095 nats vs Q4 (Top-1 87%, HE 30/30)".to_string(),
                        true,
                    )
                } else {
                    env_vars.insert("ANM_PROFILE".into(), "balanced".into());
                    env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                    env_vars.insert("ANM_SPECGATE_MIN_AVG_MASS".into(), sg_avg.into());
                    env_vars.insert("ANM_SPECGATE_MIN_LAYER_MASS".into(), sg_layer.into());
                    env_vars.insert("ANM_SPECGATE_MAX_TOP1_MISS".into(), sg_t1miss.into());
                    env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                    env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                    env_vars.insert("ANM_SURGICAL_TAU".into(), surg_bal.into());
                    env_vars.insert("ANM_SURGICAL_TOP1".into(), "1".into());
                    env_vars.insert("ANM_SURGICAL_ON_CONF".into(), "0".into());
                    env_vars.insert("ANM_SURGICAL_BOOKEND_BOOST".into(), "0.10".into());
                    rationale.push(format!(
                        "ANM-v13.1 Equilibrado (Top-{k_used} escalado): DualGraph + SurgicalGate {surg_bal} + Top1Miss≤{sg_t1miss} + H6 Bookend + N1 HotSet."
                    ));
                    if is_mla {
                        rationale.push(
                            "Arquitectura MLA detectada: reuso de grafo activo y compresión de KV latente.".into(),
                        );
                    }
                    (
                        format!("ANM-v13.1 Equilibrado · Top-{k_used} Dual+Surg"),
                        "94% HE-100 (Qwen30B) · adaptativo por Top-K".to_string(),
                        true,
                    )
                }
            }
            FidelityMode::Fast => {
                if can_auto_shadow {
                    // Phase 23 & 25: never stack Q4-only DualGraph/SpecGate on top of AutoQ2K on NVMe Q4 MoEs
                    // (drops speed 2x via 67% exact_fallback). Single-pass Batch AutoQ2K+N3 with higher promotion
                    // thresholds minimizes NVMe Q4 promotions while preserving single-pass throughput.
                    env_vars.insert("ANM_PROFILE".into(), "exact".into());
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "1".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), shadow_vram_fast.to_string());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "8".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE_W".into(), "0.35".into());
                    rationale.push(
                        "ANM-v13.1 Rápido NVMe: single-pass Batch ColdShadow AutoQ2K+N3 Max (menos promociones Q4 desde NVMe, sin doble pasada DualGraph).".into(),
                    );
                    (
                        "ANM-v13.1 Rápido · Batch AutoQ2K+N3 Max".to_string(),
                        "~0.095–0.11 nats vs Q4 (1 pasada)".to_string(),
                        true,
                    )
                } else {
                    env_vars.insert("ANM_PROFILE".into(), "fast".into());
                    env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                    env_vars.insert("ANM_SPECGATE_MIN_AVG_MASS".into(), sg_avg.into());
                    env_vars.insert("ANM_SPECGATE_MIN_LAYER_MASS".into(), sg_layer.into());
                    env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                    env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                    env_vars.insert("ANM_SURGICAL_TAU".into(), surg_fast.into());
                    env_vars.insert("ANM_SURGICAL_TOP1".into(), "1".into());
                    env_vars.insert("ANM_SURGICAL_ON_CONF".into(), "0".into());
                    env_vars.insert("ANM_SURGICAL_BOOKEND_BOOST".into(), "0.10".into());
                    rationale.push(format!(
                        "ANM-v13.1 Rápido (Top-{k_used} escalado): DualGraph + SurgicalGate {surg_fast} + H6 Bookend + N1 HotSet."
                    ));
                    (
                        format!("ANM-v13.1 Rápido · Dual+Surg {surg_fast}"),
                        "91% HE-100 (Qwen30B) · adaptativo por Top-K".to_string(),
                        true,
                    )
                }
            }
            FidelityMode::Turbo => {
                env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                rationale.push(
                    "Modo Turbo: ANM-v13.1 DualGraph + SpecGate v1 puro + HotSet (máxima velocidad de borrador para prosa).".into(),
                );
                warnings.push(
                    "Modo borrador rápido: mayor probabilidad de errores de sintaxis en código estricto (77% vs 94% en Equilibrado).".into(),
                );
                (
                    "ANM-v13.1 DualGraph Turbo (Borrador)".to_string(),
                    "~0.037–0.065 nats (riesgo sintaxis)".to_string(),
                    true,
                )
            }
        }
    };

    if memory_tier == MemoryTier::ThreeTierNvmeOverflow {
        warnings.push(format!(
            "El archivo ({:.1} GB) supera tu RAM física ({:.1} GB): usará streaming desde NVMe con -cram 0.",
            model.file_size_gb,
            hw.ram_total_mib as f64 / 1024.0
        ));
    }
    if model.attention_kind == AttentionKind::HybridLinear {
        rationale.push("Atención híbrida Gated DeltaNet detectada: KV reducido ~4× y rollback in-VRAM de 1 token activo.".into());
    }

    // Phase 25 silicon proof (Qwen4-35B-A3B Q4, RTX 4060): with ColdShadow active, 8-token ubatches run the
    // prompt through the batch ColdShadow path instead of streaming every Q4 expert from NVMe for each ubatch
    // (prefill 19 -> 46 tok/s, HumanEval wall 1.5x). The smaller compute buffer frees ~300 MiB VRAM for the cache.
    // Subtract non-paged sparse-indexer VRAM growth on `qwen4exp` when ctx > 16K (~1.5 MiB / 1K ctx) so 256K/1M
    // does not cross the 8 GB Windows WDDM cliff (which dropped speed from 13-27 tok/s to 5.8 tok/s at 7,898 MiB).
    let indexer_vram_mib: u64 = if arch_lower == "qwen4exp" && ctx_size > 16384 {
        (((ctx_size - 16384) as u64 / 1024) * 3) / 2
    } else {
        0
    };
    let shadow_small_ub = cpu_moe && env_vars.get("ANM_SHADOW_AUTO").map(String::as_str) == Some("1");
    let ubatch_size = if shadow_small_ub { 8 } else { ubatch_size };
    let moe_cache_mib = moe_cache_mib.map(|m| {
        let boosted = if shadow_small_ub { m + 300 } else { m };
        boosted.saturating_sub(indexer_vram_mib).max(1600)
    });
    if indexer_vram_mib > 0 {
        if let Some(cm) = moe_cache_mib {
            if let Some(sh_v) = env_vars.get_mut("ANM_SHADOW_VRAM_MIB") {
                if let Ok(cur) = sh_v.parse::<u64>() {
                    let capped = cur.min((cm * 45) / 100).max(600);
                    *sh_v = capped.to_string();
                }
            }
        }
        if !moe_dflash_v14 || ctx_size > 65536 {
            warnings.push(format!(
                "Contexto {}K en {}: el indexador disperso reserva ~{} MiB extra en VRAM (usa 64K o 32K para más velocidad en 8 GB).",
                ctx_size / 1024,
                model.architecture,
                indexer_vram_mib
            ));
        }
    }
    if shadow_small_ub {
        env_vars.insert("ANM_SHADOW_BATCH".into(), "8".into());
        env_vars.insert("ANM_PREFETCH".into(), "1".into());
        rationale.push("Prefill ColdShadow por lotes (-ub 8 + ANM_SHADOW_BATCH=8 + PrefetchVirtualMemory): los expertos fríos del prompt salen de la sombra Q2_K en VRAM, sin recorrer los Q4 desde NVMe; +300 MiB de caché con el buffer de cómputo liberado.".into());
    }

    let mut cli_args_preview = vec![
        "-ngl".into(),
        "99".into(),
        "-c".into(),
        ctx_size.to_string(),
        "-fa".into(),
        "on".into(),
        "-ctk".into(),
        cache_type_k.clone(),
        "-ctv".into(),
        cache_type_v.clone(),
        "-b".into(),
        batch_size.to_string(),
        "-ub".into(),
        ubatch_size.to_string(),
        "-t".into(),
        hw.recommended_threads.to_string(),
        "-cram".into(),
        cache_ram_mib.to_string(),
    ];
    if use_pagekv || moe_dflash_v14 {
        cli_args_preview.push("-np".into());
        cli_args_preview.push("1".into());
        cli_args_preview.push("--no-warmup".into());
    }
    if cpu_moe {
        cli_args_preview.push("--cpu-moe".into());
        if let Some(cm) = moe_cache_mib {
            cli_args_preview.push("--moe-cache-mib".into());
            cli_args_preview.push(cm.to_string());
        }
        if moe_dflash_v14 {
            cli_args_preview.push("--moe-cache-cpu-share".into());
            cli_args_preview.push("0.05".into());
            cli_args_preview.push("-ot".into());
            cli_args_preview.push(r"token_embd\.weight=CPU".into());
            if let Some(lora) = auto_repair_lora {
                cli_args_preview.push("--lora".into());
                cli_args_preview.push(lora.path.clone());
                rationale.push(format!(
                    "Repair-LoRA activado automáticamente ({}) a velocidad 100% ANM-v14 (guarda por tensor has_expert_lora: 0 expertos afectados).",
                    lora.file_name
                ));
            }
            let default_temp = match mode {
                FidelityMode::Fast | FidelityMode::Turbo => "0.0",
                FidelityMode::Precision | FidelityMode::Balanced => "0.2",
            };
            // Phase 27 verified zero-loop sampling defaults: DRY 0.8/1.75/3 eliminates chat/audit loops
            // with zero penalty on normal tokens, preserving full DFlash2 acceptance (51-66 tok/s at 64K ctx).
            for arg in [
                "--temp",
                default_temp,
                "--top-p",
                "0.95",
                "--top-k",
                "20",
                "--repeat-penalty",
                "1.0",
                "--presence-penalty",
                "0.0",
                "--dry-multiplier",
                "0.8",
                "--dry-base",
                "1.75",
                "--dry-allowed-length",
                "3",
            ] {
                cli_args_preview.push(arg.into());
            }
            rationale.push(format!(
                "Anti-bucle DRY activo en servidor (dry=0.8, base=1.75, len=3, temp={default_temp}, rp=1.0) para CLI y clientes OpenAI /v1."
            ));
        }
    }

    // Phase 23 silicon proof: on NVMe-spilling Q4 MoEs without ANM-v14 Unsplit+Bias, batch speculation slows down
    // execution; on compact low-bpw MoEs with ANM-v14 (`moe_dflash_v14`), DFlash2 reaches 82-105 tok/s at 18/20 HE-20.
    let allow_moe_spec = !cpu_moe || moe_dflash_v14;
    let effective_spec = if allow_moe_spec && spec_plan.mode != SpecMode::Off {
        for arg in &spec_plan.cli_args {
            cli_args_preview.push(arg.clone());
        }
        for (k, v) in &spec_plan.env_vars {
            env_vars.insert(k.clone(), v.clone());
        }
        rationale.push(spec_plan.rationale.clone());
        spec_plan
    } else if spec_plan.mode != SpecMode::Off {
        SpecPlan {
            mode: SpecMode::Off,
            family: spec_plan.family,
            cli_args: Vec::new(),
            env_vars: BTreeMap::new(),
            drafter_path: None,
            suggestion: spec_plan.suggestion,
            rationale: "Especulación en lote pausada en modo MoE offloaded con DualGraph/SpecGate para evitar misses extra en PCIe/NVMe.".into(),
        }
    } else {
        spec_plan
    };

    let est_vram_usage_mib = if cpu_moe {
        (nonexpert_reserve_mib + kv_mib + dflash_kv_mib + indexer_vram_mib + moe_cache_mib.unwrap_or(0) + ub_reserve_mib).min(total_vram)
    } else {
        (model_mib + kv_mib + 400).min(total_vram)
    };

    ExecutionPlan {
        model_id: model.id.clone(),
        model_name: model.display_name.clone(),
        fidelity_mode: mode,
        strategy_name,
        memory_tier,
        memory_tier_label,
        anm_active,
        ctx_size,
        batch_size,
        ubatch_size,
        threads: hw.recommended_threads,
        cache_type_k,
        cache_type_v,
        moe_cache_mib,
        cache_ram_mib,
        ngl: if hw.gpu.detected { 99 } else { 0 },
        cpu_moe,
        env_vars,
        cli_args_preview,
        est_vram_usage_mib,
        est_kv_mib: kv_mib + dflash_kv_mib,
        est_kld_budget,
        rationale,
        warnings,
        speculation: Some(effective_spec),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuInfo;

    fn mock_hw_4060() -> HardwareProfile {
        HardwareProfile {
            os: "windows x86_64".into(),
            cpu_brand: "AMD Ryzen 5 5500".into(),
            cpu_physical_cores: 6,
            cpu_logical_threads: 12,
            ram_total_mib: 16384,
            ram_available_mib: 11000,
            disk_free_gb: 150.0,
            disk_total_gb: 950.0,
            gpu: GpuInfo {
                detected: true,
                name: "RTX 4060".into(),
                vram_total_mib: 8188,
                vram_used_mib: 800,
                vram_free_mib: 7388,
                pcie_gen: Some(3),
                pcie_width: Some(8),
                est_pcie_gb_s: 6.72,
            },
            est_ram_gb_s: 20.0,
            est_nvme_gb_s: 2.3,
            recommended_threads: 6,
        }
    }

    fn mock_model(arch: &str, kind: ModelKind, attn: AttentionKind, gb: f64) -> GgufModelInfo {
        GgufModelInfo {
            id: format!("test_{arch}"),
            path: "test.gguf".into(),
            relative_path: "test.gguf".into(),
            file_name: "test.gguf".into(),
            file_size_bytes: (gb * 1024.0 * 1024.0 * 1024.0) as u64,
            file_size_gb: gb,
            gguf_version: 3,
            tensor_count: 500,
            architecture: arch.into(),
            display_name: arch.into(),
            quant_label: "IQ2_M".into(),
            file_type_id: Some(29),
            model_kind: kind.clone(),
            attention_kind: attn,
            block_count: Some(48),
            context_length: Some(32768),
            embedding_length: Some(2048),
            head_count: Some(32),
            head_count_kv: Some(4),
            expert_count: if kind == ModelKind::Moe { Some(128) } else { None },
            expert_used_count: if kind == ModelKind::Moe { Some(8) } else { None },
            expert_shared_count: None,
            full_attention_interval: None,
            kv_lora_rank: None,
            size_label: Some("30B".into()),
            adapter_support: "ANM".into(),
            anm_capable: kind == ModelKind::Moe,
            supported_by_engine: true,
            estimated_bpw: 2.7,
            estimated_kv_mib_per_1k_q4: 27.0,
            tokenizer_fingerprint: None,
            vocab_size: None,
            tokenizer_model: None,
            tokenizer_pre: None,
            mtp_layers: None,
        }
    }

    #[test]
    fn dense_model_never_gets_moe_flags() {
        let hw = mock_hw_4060();
        let m = mock_model("qwen35", ModelKind::Dense, AttentionKind::HybridLinear, 4.8);
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, Some(16384));
        assert!(!plan.anm_active);
        assert!(!plan.cpu_moe);
        assert!(plan.env_vars.is_empty());
        assert_eq!(plan.cache_type_k, "q8_0");
        assert_eq!(plan.cache_type_v, "q8_0");
        assert_eq!(plan.memory_tier, MemoryTier::VramResident);
    }

    #[test]
    fn moe_balanced_selects_dual_gpu_specgate_v2() {
        let hw = mock_hw_4060();
        let m = mock_model("qwen3moe", ModelKind::Moe, AttentionKind::StandardGqa, 10.1);
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, None);
        assert!(plan.anm_active);
        assert!(plan.cpu_moe);
        assert_eq!(plan.ctx_size, 8192);
        assert_eq!(plan.cache_type_k, "q8_0");
        assert_eq!(plan.cache_type_v, "q4_0");
        assert_eq!(plan.env_vars.get("ANM_PROFILE").map(String::as_str), Some("balanced"));
        assert_eq!(plan.env_vars.get("ANM_SPECGATE_MIN_AVG_MASS").map(String::as_str), Some("0.85"));
        assert_eq!(plan.env_vars.get("ANM_SPECGATE_CONF").map(String::as_str), Some("0.80"));
        assert_eq!(plan.env_vars.get("ANM_SPECGATE_MAX_TOP1_MISS").map(String::as_str), Some("2"));
        assert_eq!(plan.env_vars.get("ANM_DUAL_GRAPH").map(String::as_str), Some("1"));
        assert_eq!(plan.env_vars.get("ANM_SURGICAL_TAU").map(String::as_str), Some("0.80"));
        assert_eq!(plan.env_vars.get("ANM_SURGICAL_BOOKEND_BOOST").map(String::as_str), Some("0.10"));
        assert_eq!(plan.env_vars.get("ANM_HOTSET").map(String::as_str), Some("1"));
        assert!(plan.moe_cache_mib.unwrap_or(0) >= 4000);
        assert_eq!(plan.cache_ram_mib, 0);
    }

    #[test]
    fn mla_fast_uses_universal_dual_surgical_without_coldskip() {
        let hw = mock_hw_4060();
        let m = mock_model("glm4moe", ModelKind::Moe, AttentionKind::MlaCompressed, 10.2);
        let plan = build_execution_plan(&m, &hw, FidelityMode::Fast, Some(16384));
        assert_eq!(plan.env_vars.get("ANM_PROFILE").map(String::as_str), Some("fast"));
        assert_eq!(plan.env_vars.get("ANM_DUAL_GRAPH").map(String::as_str), Some("1"));
        assert_eq!(plan.env_vars.get("ANM_SURGICAL_TAU").map(String::as_str), Some("0.75"));
        assert!(!plan.env_vars.contains_key("ANM_COLD_MIN_W"));
    }

    #[test]
    fn nvme_q4_overflow_activates_universal_coldshadow_auto_q2k() {
        let hw = mock_hw_4060();
        let mut m = mock_model("qwen3moe", ModelKind::Moe, AttentionKind::StandardGqa, 17.28);
        m.estimated_bpw = 4.5;
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, Some(16384));
        assert_eq!(plan.memory_tier, MemoryTier::ThreeTierNvmeOverflow);
        assert!(!plan.warnings.is_empty());
        assert_eq!(plan.env_vars.get("ANM_PROFILE").map(String::as_str), Some("exact"));
        assert_eq!(plan.env_vars.get("ANM_SHADOW_AUTO").map(String::as_str), Some("1"));
        assert_eq!(plan.env_vars.get("ANM_SHADOW_PROMOTE").map(String::as_str), Some("6"));
        assert_eq!(plan.env_vars.get("ANM_SHADOW_PROMOTE_W").map(String::as_str), Some("0.30"));
        assert!(!plan.env_vars.contains_key("ANM_DUAL_GRAPH"));

        // 248K-vocab HybridLinear MoE (e.g. Qwen4-35B-A3B) reserves extra VRAM headroom to avoid WDDM spill.
        let mut q4 = mock_model("qwen4exp", ModelKind::Moe, AttentionKind::HybridLinear, 32.77);
        q4.estimated_bpw = 4.7;
        q4.vocab_size = Some(248_320);
        let q4_plan = build_execution_plan(&q4, &hw, FidelityMode::Balanced, Some(8192));
        // ColdShadow active: 8-token ubatches + the freed ~300 MiB compute buffer go to the expert cache.
        assert!(q4_plan.moe_cache_mib.unwrap_or(9999) <= 4300);
        assert_eq!(q4_plan.ubatch_size, 8);
        assert!(q4_plan.cli_args_preview.windows(2).any(|w| w[0] == "-ub" && w[1] == "8"));
        assert_eq!(q4_plan.env_vars.get("ANM_SHADOW_BATCH").map(String::as_str), Some("8"));
        assert_eq!(q4_plan.env_vars.get("ANM_PREFETCH").map(String::as_str), Some("1"));
        assert_eq!(plan.ubatch_size, 8);
        assert_eq!(q4_plan.speculation.as_ref().map(|s| &s.mode), Some(&SpecMode::Off));

        // Fast mode on NVMe AutoQ2K also stays single-pass (never stacks DualGraph on top of AutoQ2K).
        let q4_fast = build_execution_plan(&q4, &hw, FidelityMode::Fast, Some(8192));
        assert_eq!(q4_fast.ubatch_size, 8);
        assert_eq!(q4_fast.env_vars.get("ANM_SHADOW_AUTO").map(String::as_str), Some("1"));
        assert_eq!(q4_fast.env_vars.get("ANM_SHADOW_BATCH").map(String::as_str), Some("8"));
        assert_eq!(q4_fast.env_vars.get("ANM_PREFETCH").map(String::as_str), Some("1"));
        assert!(!q4_fast.env_vars.contains_key("ANM_DUAL_GRAPH"));

        // 256K context on qwen4exp subtracts non-paged sparse-indexer VRAM so cache stays clear of the 8 GB WDDM cliff.
        let q4_256k = build_execution_plan(&q4, &hw, FidelityMode::Balanced, Some(262_144));
        assert!(q4_256k.moe_cache_mib.unwrap_or(9999) < q4_plan.moe_cache_mib.unwrap_or(0));
        assert!(q4_256k.moe_cache_mib.unwrap_or(9999) <= 3950);
    }

    #[test]
    fn fragile_1bit_or_looped_moe_auto_clamps_to_exact_safe() {
        let hw = mock_hw_4060();
        let mut m = mock_model("inkling2_loop", ModelKind::Moe, AttentionKind::StandardGqa, 9.5);
        m.quant_label = "IQ1_S".into();
        m.estimated_bpw = 1.56;
        let plan = build_execution_plan(&m, &hw, FidelityMode::Fast, Some(8192));
        assert!(plan.anm_active);
        assert_eq!(plan.env_vars.get("ANM_PROFILE").map(String::as_str), Some("exact"));
        assert!(!plan.env_vars.contains_key("ANM_SPECGATE_CONF"));
        assert_eq!(plan.env_vars.get("ANM_HOTSET").map(String::as_str), Some("1"));
        assert!(!plan.warnings.is_empty());
    }

    #[test]
    fn dense_borderline_6gb_auto_steps_ctx_to_stay_100pct_vram() {
        let hw = mock_hw_4060();
        let mut m = mock_model("muse-glimmer", ModelKind::Dense, AttentionKind::StandardGqa, 6.71);
        m.estimated_kv_mib_per_1k_q4 = 4.4; // SWA 3/4 -> 34 MiB at 4K -> fits 100% VRAM (ngl=99, ~28 tok/s)!
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, None);
        assert_eq!(plan.memory_tier, MemoryTier::VramResident);
        assert_eq!(plan.ngl, 99);
        assert_eq!(plan.ctx_size, 4096);
        assert_eq!(plan.batch_size, 256);
        assert_eq!(plan.ubatch_size, 256);
        assert!(!plan.anm_active);
    }

    #[test]
    fn muse_glimmer_1m_context_activates_anm_pagekv_v2_on_8gb_vram() {
        let hw = mock_hw_4060();
        let mut m = mock_model("muse-glimmer", ModelKind::Dense, AttentionKind::StandardGqa, 6.71);
        m.context_length = Some(1_048_576);
        m.estimated_kv_mib_per_1k_q4 = 4.4;
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, None);
        assert_eq!(plan.memory_tier, MemoryTier::VramResident);
        assert_eq!(plan.ngl, 99);
        assert_eq!(plan.ctx_size, 1_048_576);
        assert!(plan.anm_active);
        assert_eq!(plan.env_vars.get("ANM_PAGEKV").map(String::as_str), Some("1"));
        assert_eq!(plan.env_vars.get("ANM_PAGEKV_BUDGET").map(String::as_str), Some("4096"));
        assert_eq!(plan.env_vars.get("ANM_PAGEKV_PAGE").map(String::as_str), Some("32"));
        assert!(plan.cli_args_preview.windows(2).any(|w| w == ["-np", "1"]));
        assert!(plan.est_vram_usage_mib <= 7800);
    }

    #[test]
    fn muse_glimmer_with_dflash2_uses_mmq_optimal_lossless_plan() {
        let hw = mock_hw_4060();
        let mut m = mock_model("muse-glimmer", ModelKind::Dense, AttentionKind::StandardGqa, 6.71);
        m.context_length = Some(1_048_576);
        m.vocab_size = Some(202_048);
        m.tokenizer_fingerprint = Some("8bd8fa0cd0f7ce5a".into());
        m.estimated_kv_mib_per_1k_q4 = 4.4;

        let mut d309 = mock_model("dflash", ModelKind::Draft, AttentionKind::StandardGqa, 0.31);
        d309.file_name = "Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf".into();
        d309.path = "C:/models/draft/df309.gguf".into();
        d309.vocab_size = Some(202_048);
        d309.tokenizer_fingerprint = Some("8bd8fa0cd0f7ce5a".into());

        let mut d563 = mock_model("dflash", ModelKind::Draft, AttentionKind::StandardGqa, 0.61);
        d563.file_name = "Glimmer-1.5-30B-DFlash2-563MiB-stock-mixed-IQ2_XXS.gguf".into();
        d563.path = "C:/models/draft/df563.gguf".into();
        d563.vocab_size = Some(202_048);
        d563.tokenizer_fingerprint = Some("8bd8fa0cd0f7ce5a".into());

        let mut other_df = mock_model("dflash", ModelKind::Draft, AttentionKind::StandardGqa, 0.90);
        other_df.file_name = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf".into();
        other_df.path = "C:/models/draft/qwen4.gguf".into();
        other_df.vocab_size = Some(248_320);
        other_df.tokenizer_fingerprint = Some("e3b038566c7f8673".into());

        let locals = vec![other_df, d309.clone(), d563.clone()];
        let plan = build_execution_plan_with_models(&m, &hw, FidelityMode::Balanced, None, &locals, None);
        assert_eq!(plan.ctx_size, 4096);
        assert_eq!(plan.batch_size, 64);
        assert_eq!(plan.ubatch_size, 64);
        assert_eq!(plan.cache_type_k, "q4_0");
        assert_eq!(plan.cache_type_v, "q4_0");
        assert!(!plan.anm_active);
        assert_eq!(plan.env_vars.get("ANM_SPEC_GATE").map(String::as_str), Some("0"));
        assert_eq!(
            plan.speculation.as_ref().and_then(|s| s.drafter_path.as_deref()),
            Some("C:/models/draft/df563.gguf")
        );
        assert!(plan.cli_args_preview.windows(2).any(|w| w == ["-ot", "token_embd.weight=CPU"]));
        assert!(plan.cli_args_preview.windows(2).any(|w| w == ["--spec-draft-n-max", "11"]));
        assert!(plan.cli_args_preview.windows(2).any(|w| w == ["--load-mode", "none"]));
    }

    #[test]
    fn top2_and_top4_moes_and_deepseek41_kv_scale_safely() {
        let hw = mock_hw_4060();
        let mut mixtral = mock_model("llama", ModelKind::Moe, AttentionKind::StandardGqa, 12.0);
        mixtral.expert_count = Some(8);
        mixtral.expert_used_count = Some(2);
        let p2 = build_execution_plan(&mixtral, &hw, FidelityMode::Balanced, None);
        assert_eq!(p2.env_vars.get("ANM_SPECGATE_MAX_TOP1_MISS").map(String::as_str), Some("0"));
        assert_eq!(p2.env_vars.get("ANM_SURGICAL_TAU").map(String::as_str), Some("0.90"));

        let mut gpt_oss = mock_model("gpt-oss", ModelKind::Moe, AttentionKind::StandardGqa, 12.0);
        gpt_oss.expert_count = Some(32);
        gpt_oss.expert_used_count = Some(4);
        let p4 = build_execution_plan(&gpt_oss, &hw, FidelityMode::Balanced, None);
        assert_eq!(p4.env_vars.get("ANM_SPECGATE_MAX_TOP1_MISS").map(String::as_str), Some("1"));
        assert_eq!(p4.env_vars.get("ANM_SURGICAL_TAU").map(String::as_str), Some("0.85"));

        let ds41 = mock_model("deepseek41", ModelKind::Moe, AttentionKind::StandardGqa, 12.0);
        let pds = build_execution_plan(&ds41, &hw, FidelityMode::Balanced, None);
        assert_eq!(pds.cache_type_k, pds.cache_type_v);
    }

    #[test]
    fn qwen4_moe_dflash_v14_selects_compact_drafter_and_modes() {
        let hw = mock_hw_4060();
        let mut m = mock_model("qwen4exp", ModelKind::Moe, AttentionKind::HybridLinear, 21.55);
        m.path = "C:/models/qwen4/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf".into();
        m.quant_label = "IQ2_XXS".into();
        m.estimated_bpw = 2.06;
        m.estimated_kv_mib_per_1k_q4 = 5.8;
        m.vocab_size = Some(248320);
        m.tokenizer_fingerprint = Some("e3b038566c7f8673".into());
        m.context_length = Some(1_048_576);
        m.expert_count = Some(256);
        m.expert_used_count = Some(8);

        let mut d229 = mock_model("dflash", ModelKind::Draft, AttentionKind::StandardGqa, 0.22);
        d229.path = "C:/models/qwen4/draft/dflash-229.gguf".into();
        d229.file_name = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf".into();
        d229.estimated_kv_mib_per_1k_q4 = 1.4;
        d229.vocab_size = Some(248320);
        d229.tokenizer_fingerprint = Some("e3b038566c7f8673".into());

        let mut d450 = d229.clone();
        d450.path = "C:/models/qwen4/draft/dflash2-450.gguf".into();
        d450.file_name = "dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf".into();
        d450.file_size_gb = 0.44;
        d450.file_size_bytes = (0.44 * 1024.0 * 1024.0 * 1024.0) as u64;

        let mut repair_lora = mock_model("qwen4exp", ModelKind::LoraAdapter, AttentionKind::HybridLinear, 0.004);
        repair_lora.path = "C:/models/qwen4/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf".into();
        repair_lora.file_name = "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf".into();

        let locals = vec![m.clone(), d450, d229, repair_lora.clone()];
        let p_fast = build_execution_plan_with_models(&m, &hw, FidelityMode::Fast, None, &locals, None);
        assert_eq!(p_fast.ctx_size, 65536);
        assert_eq!(p_fast.batch_size, 128);
        assert_eq!(p_fast.ubatch_size, 64);
        assert!(p_fast.moe_cache_mib.unwrap_or(9999) <= 3450);
        assert!(p_fast.moe_cache_mib.unwrap_or(0) >= 3250);
        assert!(!p_fast.env_vars.contains_key("ANM_PAGEKV"));
        assert_eq!(p_fast.env_vars.get("ANM_UNSPLIT_EVERY").map(String::as_str), Some("24"));
        assert_eq!(p_fast.env_vars.get("ANM_UNSPLIT_CPU_FALLBACK").map(String::as_str), Some("0"));
        assert_eq!(p_fast.env_vars.get("ANM_CACHE_BIAS").map(String::as_str), Some("0.30"));
        assert_eq!(p_fast.env_vars.get("ANM_DFLASH_VOCAB_LIMIT").map(String::as_str), Some("65536"));
        assert_eq!(
            p_fast.speculation.as_ref().and_then(|s| s.drafter_path.as_deref()),
            Some("C:/models/qwen4/draft/dflash-229.gguf")
        );
        assert!(p_fast.cli_args_preview.windows(2).any(|w| w == ["--lora", &repair_lora.path]));
        assert!(p_fast.cli_args_preview.windows(2).any(|w| w == ["--dry-multiplier", "0.8"]));
        assert!(p_fast.cli_args_preview.windows(2).any(|w| w == ["--temp", "0.0"]));
        assert!(p_fast.cli_args_preview.windows(2).any(|w| w == ["--spec-draft-n-max", "4"]));
        assert!(!p_fast.cli_args_preview.iter().any(|a| a == "-otd"));

        let p_bal = build_execution_plan_with_models(&m, &hw, FidelityMode::Balanced, None, &locals, None);
        assert_eq!(p_bal.ctx_size, 65536);
        assert_eq!(p_bal.env_vars.get("ANM_UNSPLIT_CPU_FALLBACK").map(String::as_str), Some("1"));
        assert_eq!(p_bal.env_vars.get("ANM_UNSPLIT_EVERY").map(String::as_str), Some("64"));
        assert!(p_bal.cli_args_preview.windows(2).any(|w| w == ["--temp", "0.2"]));

        // Explicit 128K stays exact GPU KV and safely below WDDM cliff (<= 2,650 MiB expert cache).
        let p_128k = build_execution_plan_with_models(&m, &hw, FidelityMode::Fast, Some(131_072), &locals, None);
        assert_eq!(p_128k.ctx_size, 131_072);
        assert!(!p_128k.env_vars.contains_key("ANM_PAGEKV"));
        assert!(p_128k.moe_cache_mib.unwrap_or(9999) <= 2650);

        // Explicit 4K preserves maximum expert cache (~4,144 MiB) for 100+ tok/s bursts.
        let p_4k = build_execution_plan_with_models(&m, &hw, FidelityMode::Fast, Some(4096), &locals, None);
        assert_eq!(p_4k.ctx_size, 4096);
        assert!(p_4k.moe_cache_mib.unwrap_or(0) >= 4050);
    }
}
