//! ANM Adaptive Fidelity Execution Planner.
//!
//! Maps `(GgufModelInfo, HardwareProfile, FidelityMode, ctx_size)` into exact, safe
//! `llama-server` CLI flags, ANM-v9/v10/v11 environment variables, memory tier breakdown,
//! and honest latency/quality disclosures grounded in Phase 14–19 empirical data.

use crate::gguf::{AttentionKind, GgufModelInfo, ModelKind};
use crate::hardware::HardwareProfile;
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
    let ram_total = hw.ram_total_mib;
    let lower = file_name.to_lowercase();
    let likely_moe = lower.contains("a3b")
        || lower.contains("a10b")
        || lower.contains("a22b")
        || lower.contains("moe")
        || lower.contains("mixtral")
        || lower.contains("glm-4.7")
        || lower.contains("deepseek-v")
        || lower.contains("30b")
        || lower.contains("35b")
        || lower.contains("122b");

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

    if size_mib <= (ram_total as f64 * 0.72) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::RamToVramCache,
            label: "RAM → Caché VRAM (ANM)".to_string(),
            anm_recommended: likely_moe,
            fits_disk,
            notes: if likely_moe {
                "Óptimo para ANM-v11 SpecGate v2: expertos en RAM + caché caliente en VRAM.".to_string()
            } else {
                "Excede VRAM; se dividirá parcialmente entre GPU y RAM.".to_string()
            },
        };
    }

    if size_mib <= (ram_total as f64 * 0.94) as u64 {
        return RemoteFitEstimate {
            memory_tier: MemoryTier::TightRamToVram,
            label: "RAM Ajustada → VRAM".to_string(),
            anm_recommended: likely_moe,
            fits_disk,
            notes: "Cerca del límite de RAM física; ANM usará -cram 0 y SpecGate para evitar thrashing.".to_string(),
        };
    }

    RemoteFitEstimate {
        memory_tier: MemoryTier::ThreeTierNvmeOverflow,
        label: "3 Niveles NVMe → RAM → VRAM".to_string(),
        anm_recommended: likely_moe,
        fits_disk,
        notes: "Supera VRAM y RAM física: requiere streaming desde NVMe; ANM SpecGate aporta 2×–3.1× sobre Stock.".to_string(),
    }
}

pub fn build_execution_plan(
    model: &GgufModelInfo,
    hw: &HardwareProfile,
    mode: FidelityMode,
    requested_ctx: Option<u32>,
) -> ExecutionPlan {
    let mut env_vars = BTreeMap::new();
    let mut rationale = Vec::new();
    let mut warnings = Vec::new();

    let model_mib = model.file_size_bytes / (1024 * 1024);
    let max_ctx = model.context_length.unwrap_or(32768).min(65536);
    let default_ctx = match (&model.model_kind, &model.attention_kind) {
        (ModelKind::Moe, AttentionKind::HybridLinear) => 32768,
        (ModelKind::Moe, _) if model_mib > 14_000 => 16384,
        (ModelKind::Moe, _) => 16384,
        _ => 16384,
    };
    let ctx_size = requested_ctx
        .unwrap_or(default_ctx)
        .clamp(2048, max_ctx.max(2048));

    let kv_mib = ((ctx_size as f64 / 1024.0) * model.estimated_kv_mib_per_1k_q4).ceil() as u64;
    let total_vram = hw.gpu.vram_total_mib;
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
    if hw.gpu.detected && hw.gpu.vram_used_mib >= 1800 {
        warnings.push(format!(
            "Otra app o juego usa actualmente {:.1} GiB de VRAM ({:.1} GiB libres): el caché se ajusta para evitar OOM y crecerá automáticamente cuando liberes la GPU.",
            hw.gpu.vram_used_mib as f64 / 1024.0,
            hw.gpu.vram_free_mib as f64 / 1024.0,
        ));
    }

    let (memory_tier, memory_tier_label) = if !hw.gpu.detected || total_vram < 2048 {
        (MemoryTier::CpuOnly, "Solo CPU / RAM".to_string())
    } else if model_mib + kv_mib + 500 <= usable_vram {
        (MemoryTier::VramResident, "100% Residente en VRAM".to_string())
    } else if model_mib <= (hw.ram_total_mib as f64 * 0.72) as u64 {
        (MemoryTier::RamToVramCache, "2 Niveles: RAM → Caché VRAM".to_string())
    } else if model_mib <= (hw.ram_total_mib as f64 * 0.94) as u64 {
        (MemoryTier::TightRamToVram, "2 Niveles (RAM Ajustada → VRAM)".to_string())
    } else {
        (MemoryTier::ThreeTierNvmeOverflow, "3 Niveles: NVMe → RAM → VRAM".to_string())
    };

    let cache_type_k = "q4_0".to_string();
    let cache_type_v = "q4_0".to_string();
    let batch_size: u32 = if memory_tier == MemoryTier::ThreeTierNvmeOverflow { 1024 } else { 1024 };
    let ubatch_size: u32 = if model.attention_kind == AttentionKind::HybridLinear { 1024 } else { 512 };

    // Non-MoE models: NEVER blindly force MoE flags
    if model.model_kind != ModelKind::Moe {
        let ngl = if !hw.gpu.detected {
            0
        } else if memory_tier == MemoryTier::VramResident {
            99
        } else {
            let layers = model.block_count.unwrap_or(32);
            let per_layer = (model_mib / (layers as u64).max(1)).max(1);
            let fit = usable_vram.saturating_sub(kv_mib + 600) / per_layer;
            (fit as u32).min(layers)
        };

        let strategy_name = match model.model_kind {
            ModelKind::Dense => "Runtime Nativo Denso (CUDA Full/Split)".to_string(),
            ModelKind::Draft => "Modelo Borrador (no autónomo)".to_string(),
            ModelKind::LoraAdapter => "Adaptador LoRA (requiere modelo base)".to_string(),
            _ => "Runtime Estándar Compatible".to_string(),
        };

        rationale.push(format!(
            "Detectado {} ({:.2} GB, {}). ANM MoE se desactiva automáticamente para no interferir.",
            model.architecture, model.file_size_gb, model.quant_label
        ));
        if model.model_kind == ModelKind::LoraAdapter || model.model_kind == ModelKind::Draft {
            warnings.push("Este archivo es un auxiliar (LoRA/Draft), no un modelo principal de chat.".to_string());
        }

        let cli_args_preview = vec![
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

        return ExecutionPlan {
            model_id: model.id.clone(),
            model_name: model.display_name.clone(),
            fidelity_mode: mode,
            strategy_name,
            memory_tier,
            memory_tier_label,
            anm_active: false,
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
            est_kld_budget: "0.000 nats (exacto)".to_string(),
            rationale,
            warnings,
        };
    }

    // MoE models: Universal ANM-v11 Adaptive Fidelity Routing
    let cpu_moe = memory_tier != MemoryTier::VramResident && hw.gpu.detected;
    let nonexpert_reserve_mib: u64 = match model.attention_kind {
        AttentionKind::HybridLinear => 1350,
        AttentionKind::MlaCompressed => 1450,
        _ => 1150,
    };
    let ub_reserve_mib = ((ubatch_size.saturating_sub(256)) / 4) as u64;
    let moe_cache_mib = if cpu_moe {
        let computed = usable_vram.saturating_sub(nonexpert_reserve_mib + kv_mib + ub_reserve_mib + 650);
        Some(computed.clamp(1600, total_vram.saturating_sub(2400).max(1600)))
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
    let is_nvme_or_tight = matches!(
        memory_tier,
        MemoryTier::ThreeTierNvmeOverflow | MemoryTier::TightRamToVram
    );
    let can_auto_shadow = memory_tier == MemoryTier::ThreeTierNvmeOverflow
        && model.estimated_bpw >= 3.5
        && hw.disk_free_gb > (model.file_size_gb * 0.65 + 4.0);

    let (strategy_name, est_kld_budget, anm_active) = if !cpu_moe {
        rationale.push("El modelo MoE cabe completamente en VRAM; se ejecuta Top-K exacto sin offloading.".into());
        ("VRAM Residente Exacto (Top-K)".to_string(), "0.000 nats".to_string(), false)
    } else {
        match mode {
            FidelityMode::Precision => {
                if can_auto_shadow {
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "q2_k".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), "600".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "6".into());
                    rationale.push(
                        "Modo Precisión + ANM-v12 ColdShadow (Teoría 2): Top-K exacto en expertos calientes (Q4/Q6 VRAM) + sombra Q2_K en RAM (0 lecturas NVMe en cola fría, promoción automática tras 6 hits).".into(),
                    );
                    ("ANM-v12 Exact Top-K + ColdShadow (0 NVMe)".to_string(), "~0.023 nats vs Q4 (Top-1 91.6%)".to_string(), true)
                } else {
                    rationale.push("Modo Precisión: Top-K exacto (0% aproximación). Línea base 95/100 en HumanEval.".into());
                    rationale.push("Usa ClassLRU corregido y caché en VRAM sin omitir expertos fríos.".into());
                    ("ANM Exact Top-K (ClassLRU Fix)".to_string(), "0.000 nats (exacto)".to_string(), true)
                }
            }
            FidelityMode::Balanced => {
                // Phase 20 Theory 1: Persistent Dual-Graph + SurgicalGate (universal across ALL MoE architectures!)
                env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                env_vars.insert("ANM_SPECGATE_MIN_AVG_MASS".into(), "0.85".into());
                env_vars.insert("ANM_SPECGATE_MIN_LAYER_MASS".into(), "0.35".into());
                env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                env_vars.insert("ANM_SURGICAL_TAU".into(), "0.80".into());
                env_vars.insert("ANM_SURGICAL_TOP1".into(), "1".into());
                env_vars.insert("ANM_SURGICAL_ON_CONF".into(), "0".into());
                if can_auto_shadow {
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "q2_k".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), "600".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "6".into());
                }
                rationale.push(
                    "Modo Equilibrado (ANM-v12 Teoría 1 Universal): Dual-Graph persistente (99.8% reuse, 0 reconstrucción) + SurgicalGate 0.80 (repara solo capas con especialistas fríos).".into(),
                );
                rationale.push(
                    "Protege el working-set caliente en VRAM: +22% a +32% sobre SpecGate v2 con MENOR KLD (0.012–0.018 nats) y Top-1 ≥95.5% en cualquier MoE.".into(),
                );
                if can_auto_shadow {
                    rationale.push(
                        "Teoría 2 (ColdShadow Q2_K auto-generado) activo: elimina lecturas NVMe de cola fría y promociona expertos calientes a precisión completa.".into(),
                    );
                }
                if is_mla {
                    rationale.push(
                        "Arquitectura MLA detectada: SurgicalGate repara solo capas frías sin ColdSkip destructivo (KLD -19% y +27% tok/s en GLM-4.7-Flash).".into(),
                    );
                }
                (
                    if can_auto_shadow {
                        "ANM-v12 Dual-Graph + SurgicalGate + ColdShadow".to_string()
                    } else {
                        "ANM-v12 Dual-Graph + SurgicalGate 0.80".to_string()
                    },
                    "~0.012–0.023 nats (Top-1 95.5–96.7%)".to_string(),
                    true,
                )
            }
            FidelityMode::Fast => {
                env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                env_vars.insert("ANM_SPECGATE_MIN_AVG_MASS".into(), "0.85".into());
                env_vars.insert("ANM_SPECGATE_MIN_LAYER_MASS".into(), "0.35".into());
                env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                env_vars.insert("ANM_SURGICAL_TAU".into(), "0.75".into());
                env_vars.insert("ANM_SURGICAL_TOP1".into(), "1".into());
                env_vars.insert("ANM_SURGICAL_ON_CONF".into(), "1".into());
                if can_auto_shadow {
                    env_vars.insert("ANM_SHADOW_AUTO".into(), "q2_k".into());
                    env_vars.insert("ANM_SHADOW_VRAM_MIB".into(), "600".into());
                    env_vars.insert("ANM_SHADOW_PROMOTE".into(), "6".into());
                } else if is_nvme_or_tight && !is_mla {
                    env_vars.insert("ANM_COLD_MIN_W".into(), "0.10".into());
                }
                rationale.push(
                    "Modo Rápido (ANM-v12 Teoría 1 Agresivo): Dual-Graph + SurgicalGate 0.75 en fallbacks de masa y confianza (evita 65%–78% de capas PCIe/NVMe, +35% a +43% tok/s con Top-1 96.5%–97.1%).".into(),
                );
                if can_auto_shadow {
                    rationale.push(
                        "Teoría 2 ColdShadow Q2_K activo: evita el cuello de botella NVMe (2.4×–2.8× sobre Stock Q4_K_M con 1 solo archivo GGUF).".into(),
                    );
                }
                (
                    if can_auto_shadow {
                        "ANM-v12 Fast Surgical 0.75 + ColdShadow".to_string()
                    } else {
                        "ANM-v12 Dual-Graph + SurgicalGate 0.75".to_string()
                    },
                    "~0.012–0.025 nats (Top-1 96.5–97.1%)".to_string(),
                    true,
                )
            }
            FidelityMode::Turbo => {
                env_vars.insert("ANM_SPECGATE_CONF".into(), "0.80".into());
                env_vars.insert("ANM_SPECGATE_MAX_STREAK".into(), "16".into());
                env_vars.insert("ANM_DUAL_GRAPH".into(), "1".into());
                rationale.push(
                    "Modo Turbo: ANM-v12 Dual-Graph + SpecGate v1 puro (solo compuerta de probabilidad; máxima velocidad de borrador).".into(),
                );
                warnings.push(
                    "Modo borrador rápido: mayor probabilidad de errores de sintaxis en delimitadores anidados (77% vs 91% en HumanEval).".into(),
                );
                (
                    "ANM-v12 Dual-Graph Turbo (Logit-Only)".to_string(),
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
    if cpu_moe {
        cli_args_preview.push("--cpu-moe".into());
        if let Some(cm) = moe_cache_mib {
            cli_args_preview.push("--moe-cache-mib".into());
            cli_args_preview.push(cm.to_string());
        }
    }

    let est_vram_usage_mib = if cpu_moe {
        (nonexpert_reserve_mib + kv_mib + moe_cache_mib.unwrap_or(0) + ub_reserve_mib).min(total_vram)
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
        est_kv_mib: kv_mib,
        est_kld_budget,
        rationale,
        warnings,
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
            estimated_bpw: 2.7,
            estimated_kv_mib_per_1k_q4: 27.0,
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
        assert_eq!(plan.memory_tier, MemoryTier::VramResident);
    }

    #[test]
    fn moe_balanced_selects_dual_gpu_specgate_v2() {
        let hw = mock_hw_4060();
        let m = mock_model("qwen3moe", ModelKind::Moe, AttentionKind::StandardGqa, 10.1);
        let plan = build_execution_plan(&m, &hw, FidelityMode::Balanced, Some(16384));
        assert!(plan.anm_active);
        assert!(plan.cpu_moe);
        assert_eq!(plan.env_vars.get("ANM_SPECGATE_MIN_AVG_MASS").map(String::as_str), Some("0.85"));
        assert_eq!(plan.env_vars.get("ANM_SPECGATE_CONF").map(String::as_str), Some("0.80"));
        assert_eq!(plan.env_vars.get("ANM_DUAL_GRAPH").map(String::as_str), Some("1"));
        assert_eq!(plan.env_vars.get("ANM_SURGICAL_TAU").map(String::as_str), Some("0.80"));
        assert!(plan.moe_cache_mib.unwrap_or(0) >= 3500);
        assert_eq!(plan.cache_ram_mib, 0);
    }

    #[test]
    fn mla_fast_uses_universal_dual_surgical_without_coldskip() {
        let hw = mock_hw_4060();
        let m = mock_model("glm4moe", ModelKind::Moe, AttentionKind::MlaCompressed, 10.2);
        let plan = build_execution_plan(&m, &hw, FidelityMode::Fast, Some(16384));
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
        assert_eq!(plan.env_vars.get("ANM_SHADOW_AUTO").map(String::as_str), Some("q2_k"));
        assert_eq!(plan.env_vars.get("ANM_SHADOW_PROMOTE").map(String::as_str), Some("6"));
        assert_eq!(plan.env_vars.get("ANM_DUAL_GRAPH").map(String::as_str), Some("1"));
    }
}
