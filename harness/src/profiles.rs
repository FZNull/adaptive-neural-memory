//! Persistent per-model execution profiles, API key management, and verified Phase 18/19 benchmark loader.

use crate::planner::FidelityMode;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const CURRENT_PROFILE_SCHEMA: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedModelProfile {
    pub model_id: String,
    pub preferred_mode: FidelityMode,
    pub preferred_ctx: u32,
    pub last_measured_tps: Option<f64>,
    pub updated_at_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub profiles: BTreeMap<String, SavedModelProfile>,
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            schema_version: CURRENT_PROFILE_SCHEMA,
            profiles: BTreeMap::new(),
        }
    }
}

pub fn anm_data_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("anm");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn load_or_create_v1_api_key() -> String {
    let key_path = anm_data_dir().join("api_key");
    if let Ok(existing) = fs::read_to_string(&key_path) {
        let trimmed = existing.trim();
        if trimmed.len() >= 24 {
            return trimmed.to_string();
        }
    }
    let mut bytes = [0u8; 24];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    let key = format!("anm_{}", hex::encode(bytes));
    let _ = fs::write(&key_path, format!("{key}\n"));
    key
}

pub fn load_profiles() -> ProfileStore {
    let p = anm_data_dir().join("harness_profiles.json");
    let loaded: Option<ProfileStore> = fs::read_to_string(p)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    match loaded {
        Some(store) if store.schema_version >= CURRENT_PROFILE_SCHEMA => store,
        _ => ProfileStore::default(),
    }
}

pub fn save_profiles(store: &ProfileStore) -> std::io::Result<()> {
    let mut stamped = store.clone();
    stamped.schema_version = CURRENT_PROFILE_SCHEMA;
    let p = anm_data_dir().join("harness_profiles.json");
    let raw = serde_json::to_string_pretty(&stamped)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(p, raw)
}

#[derive(Debug, Clone, Serialize)]
pub struct HumanEvalRow {
    pub label: String,
    pub passed: u64,
    pub total: u64,
    pub pass_pct: f64,
    pub avg_tps: f64,
    pub wall_s: f64,
    pub syntax_errors: u64,
    pub assertion_errors: u64,
    pub runtime_errors: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MultiArchRow {
    pub model: String,
    pub stock_tps: f64,
    pub v9_tps: f64,
    pub sg065_tps: f64,
    pub sg080_cs_tps: f64,
    pub best_speedup: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkEvidence {
    pub humaneval: Vec<HumanEvalRow>,
    pub multi_arch: Vec<MultiArchRow>,
    pub source_files: Vec<String>,
}

fn read_json(path: &Path) -> Option<Value> {
    fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok())
}

pub fn load_benchmark_evidence(repo_root: &Path) -> BenchmarkEvidence {
    let mut humaneval = Vec::new();
    let mut multi_arch = Vec::new();
    let mut source_files = Vec::new();

    let he_files = [
        ("Stock Top-8 (Exacto)", "results/phase18/humaneval_100_stock_top8.json"),
        ("ANM-v13.1 Equilibrado (Top1Miss≤2 + HotSet)", "results/phase21/humaneval_100_anm_v13_1_top1miss2.json"),
        ("ANM-v13.1 Rápido (DualGraph + SurgicalGate)", "results/phase21/humaneval_100_anm_v13_dual_surg.json"),
        ("ANM-v11 SpecGate v2 (Dual GPU)", "results/phase19/humaneval_100_anm_v11_specgate_v2_100.json"),
        ("ANM-v10 Mass0.90 + Bookend2", "results/phase18/humaneval_100_anm_v10_best.json"),
        ("ANM-v9 ColdSkip 0.10", "results/phase18/humaneval_100_anm_v9_coldskip.json"),
        ("Q4_K_M 17.3 GB · Stock Top-8 (N=25)", "results/phase21/humaneval_25_q4km_stock.json"),
        ("Q4_K_M 17.3 GB · ANM-v13.1 Equilibrado AutoQ2K+N3 (N=25)", "results/phase21/humaneval_25_q4km_anm_v13_1_top1miss2.json"),
        ("Q4_K_M 17.3 GB · ANM-v13.1 Rápido AutoQ2K+N3 (N=25)", "results/phase21/humaneval_25_q4km_anm_v13.json"),
    ];

    for (label, rel) in he_files {
        let full = repo_root.join(rel);
        if let Some(val) = read_json(&full) {
            if let Some(s) = val.get("summary") {
                source_files.push(rel.to_string());
                let eb = s.get("error_breakdown");
                humaneval.push(HumanEvalRow {
                    label: label.to_string(),
                    passed: s.get("passed_count").and_then(Value::as_u64).unwrap_or(0),
                    total: s.get("total").and_then(Value::as_u64).unwrap_or(100),
                    pass_pct: s.get("pass_at_1_pct").and_then(Value::as_f64).unwrap_or(0.0),
                    avg_tps: s.get("avg_decode_tps").and_then(Value::as_f64).unwrap_or(0.0),
                    wall_s: s.get("total_wall_s").and_then(Value::as_f64).unwrap_or(0.0),
                    syntax_errors: eb.and_then(|e| e.get("syntax")).and_then(Value::as_u64).unwrap_or(0),
                    assertion_errors: eb.and_then(|e| e.get("assertion")).and_then(Value::as_u64).unwrap_or(0),
                    runtime_errors: eb.and_then(|e| e.get("runtime")).and_then(Value::as_u64).unwrap_or(0),
                });
            }
        }
    }

    // Phase 24 & 25 verified Qwen4-35B-A3B UD-Q4_K_M (32.77 GB NVMe) HumanEval/0..29 rows
    let p24_25_files = [
        ("Qwen4-35B Q4 32.8 GB · Stock (N=30)", "results/phase24/qwen4_35b_quality_warm.json", "stock_3988"),
        ("Qwen4-35B Q4 32.8 GB · ANM Fase 24 AutoQ2K ub=512 (N=30)", "results/phase25/FINAL_ctrl_phase24equiv.json", "FINAL_ctrl_phase24equiv"),
        ("Qwen4-35B Q4 32.8 GB · ANM Fase 25 Batch ColdShadow ub=8 + Prefetch (N=30)", "results/phase25/FINAL_G_ub8_cache4288.json", "FINAL_G_ub8_cache4288"),
    ];
    for (label, rel, cfg_key) in p24_25_files {
        if let Some(val) = read_json(&repo_root.join(rel)) {
            if let Some(he) = val
                .get("part_b_server")
                .and_then(|p| p.get(cfg_key))
                .and_then(|c| c.get("humaneval"))
            {
                source_files.push(rel.to_string());
                let eb = he.get("errors");
                humaneval.push(HumanEvalRow {
                    label: label.to_string(),
                    passed: he.get("n_passed").and_then(Value::as_u64).unwrap_or(0),
                    total: he.get("n_done").and_then(Value::as_u64).unwrap_or(30),
                    pass_pct: he.get("pass_at_1_pct").and_then(Value::as_f64).unwrap_or(0.0),
                    avg_tps: he.get("weighted_decode_tps").and_then(Value::as_f64).unwrap_or(0.0),
                    wall_s: he.get("wall_total_s").and_then(Value::as_f64).unwrap_or(0.0),
                    syntax_errors: eb.and_then(|e| e.get("syntax")).and_then(Value::as_u64).unwrap_or(0),
                    assertion_errors: eb.and_then(|e| e.get("assertion")).and_then(Value::as_u64).unwrap_or(0),
                    runtime_errors: eb.and_then(|e| e.get("runtime")).and_then(Value::as_u64).unwrap_or(0),
                });
            }
        }
    }

    let rel19 = "results/phase19/exp19_2_specgate_bench.json";
    if let Some(val) = read_json(&repo_root.join(rel19)) {
        if let Some(live) = val.get("live").and_then(Value::as_object) {
            source_files.push(rel19.to_string());
            let order = [
                ("Qwen3_30B_Q4KM", "Qwen3-30B Q4_K_M (17.3 GB NVMe)"),
                ("Qwen3_30B_IQ3XXS", "Qwen3-30B IQ3_XXS (12.0 GB RAM)"),
                ("GLM47_Flash_IQ2M", "GLM-4.7-Flash IQ2_M (MLA MoE)"),
                ("Qwen3_Coder_30B_IQ2M", "Qwen3-Coder-30B IQ2_M"),
                ("Qwen35_35B_IQ2M", "Qwen3.5-35B IQ2_M (DeltaNet)"),
            ];
            for (key, display) in order {
                if let Some(entry) = live.get(key) {
                    let get_tps = |cfg: &str| {
                        entry
                            .get(cfg)
                            .and_then(|c| c.get("avg_tok_s"))
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                    };
                    let stock = get_tps("Stock_Top8");
                    let v9 = get_tps("ANM_v9_ColdSkip0.10");
                    let sg65 = get_tps("SpecGate_0.65_S24");
                    let sg80 = get_tps("SpecGate_0.80_ColdSkip0.10");
                    let best = v9.max(sg65).max(sg80);
                    let speedup = if stock > 0.0 {
                        ((best / stock) * 100.0).round() / 100.0
                    } else {
                        1.0
                    };
                    multi_arch.push(MultiArchRow {
                        model: display.to_string(),
                        stock_tps: stock,
                        v9_tps: v9,
                        sg065_tps: sg65,
                        sg080_cs_tps: sg80,
                        best_speedup: speedup,
                    });
                }
            }
        }
    }

    BenchmarkEvidence {
        humaneval,
        multi_arch,
        source_files,
    }
}
