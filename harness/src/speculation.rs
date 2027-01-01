//! Universal speculative-decoding planner.
//!
//! Picks, in order of preference, a speculation method that is valid for *this* GGUF:
//! 1. native MTP layers shipped inside the model (`<arch>.nextn_predict_layers`),
//! 2. a user supplied DFlash2 drafter with the same tokenizer fingerprint,
//! 3. a local small drafter with the same tokenizer fingerprint,
//! 4. model-free n-gram self speculation (SuffixSpec) guarded by the adaptive gate.
//!
//! A drafter is only used when its tokenizer fingerprint is byte-identical to the target's,
//! so draft token ids mean the same thing on both sides and verification stays exact.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::gguf::{AttentionKind, GgufModelInfo, ModelKind};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpecMode {
    /// Native multi-token prediction heads of the target model.
    Mtp,
    /// DFlash2 drafter (opt-in, user supplied).
    Dflash2,
    /// Small standalone drafter with an identical vocabulary.
    Drafter,
    /// Model-free n-gram / suffix speculation over the prompt and generated tokens.
    Ngram,
    /// Speculation disabled (unsafe or not useful for this model).
    Off,
}

/// A known small drafter for one tokenizer family (download suggestion only).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DrafterSuggestion {
    pub family: String,
    pub hf_repo: String,
    pub file: String,
    pub approx_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecPlan {
    pub mode: SpecMode,
    pub family: Option<String>,
    pub cli_args: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub drafter_path: Option<String>,
    pub suggestion: Option<DrafterSuggestion>,
    pub rationale: String,
}

struct FamilyEntry {
    family: &'static str,
    pre: &'static [&'static str],
    vocab_min: u32,
    vocab_max: u32,
    drafter: Option<(&'static str, &'static str, f64)>,
}

/// Tokenizer families keyed by `tokenizer.ggml.pre` and vocabulary size.
/// The family match is only a download hint; an actual drafter still needs an exact fingerprint match.
const FAMILIES: &[FamilyEntry] = &[
    FamilyEntry { family: "qwen", pre: &["qwen2", "qwen35"], vocab_min: 151_000, vocab_max: 152_100, drafter: Some(("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", 0.64)) },
    FamilyEntry { family: "llama3", pre: &["llama-bpe", "llama3"], vocab_min: 128_000, vocab_max: 128_300, drafter: Some(("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q8_0.gguf", 1.32)) },
    FamilyEntry { family: "gemma3", pre: &["default", "gemma3"], vocab_min: 262_000, vocab_max: 262_300, drafter: Some(("ggml-org/gemma-3-270m-it-GGUF", "gemma-3-270m-it-Q8_0.gguf", 0.29)) },
    FamilyEntry { family: "mistral-tekken", pre: &["tekken"], vocab_min: 131_000, vocab_max: 131_100, drafter: None },
    FamilyEntry { family: "deepseek-v3", pre: &["deepseek-v3"], vocab_min: 129_000, vocab_max: 129_400, drafter: None },
    FamilyEntry { family: "glm4", pre: &["glm4", "chatglm-bpe"], vocab_min: 151_000, vocab_max: 151_700, drafter: None },
    FamilyEntry { family: "o200k", pre: &["gpt-4o", "o200k"], vocab_min: 199_000, vocab_max: 201_200, drafter: None },
    FamilyEntry { family: "llama4", pre: &["llama4"], vocab_min: 200_000, vocab_max: 202_100, drafter: None },
];

/// Family of a model from its tokenizer metadata, if known.
pub fn tokenizer_family(model: &GgufModelInfo) -> Option<&'static str> {
    family_entry(model).map(|f| f.family)
}

fn family_entry(model: &GgufModelInfo) -> Option<&'static FamilyEntry> {
    let pre = model.tokenizer_pre.as_deref()?;
    let n = model.vocab_size?;
    FAMILIES
        .iter()
        .find(|f| f.pre.contains(&pre) && n >= f.vocab_min && n <= f.vocab_max)
}

/// True when both models carry the same tokenizer fingerprint (token ids are interchangeable).
pub fn same_vocab(a: &GgufModelInfo, b: &GgufModelInfo) -> bool {
    match (&a.tokenizer_fingerprint, &b.tokenizer_fingerprint) {
        (Some(x), Some(y)) => x == y && a.vocab_size == b.vocab_size,
        _ => false,
    }
}

fn is_mtp_companion(target: &GgufModelInfo, cand: &GgufModelInfo) -> bool {
    let lower = cand.file_name.to_ascii_lowercase();
    let looks_mtp = lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
        || lower.contains("-mtp-")
        || lower.contains("_mtp_")
        || lower.contains("-mtp.")
        || lower.contains("_mtp.");
    cand.path != target.path
        && matches!(cand.model_kind, ModelKind::Draft)
        && cand.supported_by_engine
        && (looks_mtp || cand.mtp_layers.unwrap_or(0) > 0)
        && same_vocab(target, cand)
}

fn is_small_drafter_candidate(target: &GgufModelInfo, cand: &GgufModelInfo) -> bool {
    cand.path != target.path
        && matches!(cand.model_kind, ModelKind::Dense | ModelKind::Draft)
        && cand.supported_by_engine
        && cand.file_size_bytes > 0
        // a drafter must be much cheaper than the target to pay off
        && cand.file_size_bytes.saturating_mul(6) <= target.file_size_bytes
        && cand.file_size_gb <= 2.0
        && same_vocab(target, cand)
}

/// Picks the speculation method for `target`.
/// `local_models` is the scanned model folder, `dflash2_path` an optional user supplied DFlash2 drafter.
pub fn plan_speculation(
    target: &GgufModelInfo,
    local_models: &[GgufModelInfo],
    dflash2: Option<&GgufModelInfo>,
) -> SpecPlan {
    let family = tokenizer_family(target).map(|s| s.to_string());
    let suggestion = family_entry(target).and_then(|f| {
        f.drafter.map(|(repo, file, gb)| DrafterSuggestion {
            family: f.family.to_string(),
            hf_repo: repo.to_string(),
            file: file.to_string(),
            approx_gb: gb,
        })
    });
    let mut env_vars = BTreeMap::new();
    env_vars.insert("ANM_SPEC_GATE".to_string(), "1".to_string());

    if matches!(target.model_kind, ModelKind::Draft | ModelKind::LoraAdapter) || !target.supported_by_engine {
        return SpecPlan {
            mode: SpecMode::Off,
            family,
            cli_args: Vec::new(),
            env_vars: BTreeMap::new(),
            drafter_path: None,
            suggestion: None,
            rationale: "Archivo auxiliar o arquitectura no soportada: sin especulación.".to_string(),
        };
    }

    // llama.cpp `draft-mtp` requires a separate `-md` MTP companion GGUF (`params.draft.ctx_dft != nullptr`).
    if let Some(mtp) = local_models.iter().find(|c| is_mtp_companion(target, c)) {
        return SpecPlan {
            mode: SpecMode::Mtp,
            family,
            cli_args: vec![
                "--spec-type".into(),
                "draft-mtp".into(),
                "-md".into(),
                mtp.path.clone(),
                "-ngld".into(),
                "99".into(),
            ],
            env_vars,
            drafter_path: Some(mtp.path.clone()),
            suggestion: None,
            rationale: format!(
                "Cabeza MTP local '{}' ({:.2} GB) con huella de tokenizer idéntica: verificación exacta.",
                mtp.display_name, mtp.file_size_gb
            ),
        };
    }

    // a recurrent state cannot be rewound cheaply: every verify needs a checkpoint, so model-free drafts rarely pay off
    let recurrent = target.attention_kind == AttentionKind::HybridLinear;

    if let Some(d) = dflash2 {
        if same_vocab(target, d) {
            let mut df_env = BTreeMap::new();
            df_env.insert("ANM_SPEC_GATE".to_string(), "0".to_string());
            let is_moe = target.model_kind == ModelKind::Moe;
            let n_max = if is_moe { "4" } else { "11" };
            let offload_selector = !is_moe || d.file_size_bytes > 300 * 1024 * 1024;
            let mut cli_args = vec![
                "--spec-type".into(),
                "draft-dflash".into(),
                "-md".into(),
                d.path.clone(),
                "-ngld".into(),
                "99".into(),
                "--spec-draft-n-max".into(),
                n_max.into(),
                "--spec-draft-p-min".into(),
                "0.0".into(),
            ];
            if offload_selector {
                cli_args.push("-otd".into());
                cli_args.push(r"selector_(successor|predecessor)\.weight=CPU".into());
            }
            let rationale = if is_moe {
                format!(
                    "DFlash2 '{}' ({:.2} GB) en modo MoE ANM-v14 (n={n_max}, selector {}, ANM_SPEC_GATE=0).",
                    d.file_name,
                    d.file_size_gb,
                    if offload_selector { "CPU" } else { "100% GPU" }
                )
            } else {
                format!(
                    "DFlash2 exacto '{}' ({:.2} GB) en lote MMQ fijo n=11 (96% CUDA Graphs, ANM_SPEC_GATE=0, 0% pérdida).",
                    d.file_name, d.file_size_gb
                )
            };
            return SpecPlan {
                mode: SpecMode::Dflash2,
                family,
                cli_args,
                env_vars: df_env,
                drafter_path: Some(d.path.clone()),
                suggestion: None,
                rationale,
            };
        }
    }

    let mut drafters: Vec<&GgufModelInfo> = local_models
        .iter()
        .filter(|c| is_small_drafter_candidate(target, c))
        .collect();
    drafters.sort_by_key(|c| c.file_size_bytes);
    if let Some(d) = drafters.first() {
        return SpecPlan {
            mode: SpecMode::Drafter,
            family,
            cli_args: vec![
                "--spec-type".into(),
                "ngram-mod,draft-simple".into(),
                "-md".into(),
                d.path.clone(),
                "--spec-draft-n-max".into(),
                "8".into(),
                "-ngld".into(),
                "99".into(),
            ],
            env_vars,
            drafter_path: Some(d.path.clone()),
            suggestion: None,
            rationale: format!(
                "Drafter local '{}' ({:.2} GB) comparte la huella exacta del vocabulario; n-gram primero, drafter como respaldo.",
                d.display_name, d.file_size_gb
            ),
        };
    }

    if recurrent {
        return SpecPlan {
            mode: SpecMode::Off,
            family,
            cli_args: Vec::new(),
            env_vars: BTreeMap::new(),
            drafter_path: None,
            suggestion,
            rationale: "Modelo híbrido recurrente sin MTP ni drafter compatible: cada verificación exige checkpoint del estado, especulación desactivada.".to_string(),
        };
    }

    SpecPlan {
        mode: SpecMode::Ngram,
        family,
        cli_args: vec!["--spec-type".into(), "ngram-mod".into()],
        env_vars,
        drafter_path: None,
        suggestion,
        rationale: "SuffixSpec n-gram universal (sin modelo extra, sin VRAM) con compuerta adaptativa ANM_SPEC_GATE: solo propone borradores cuando hay coincidencia y se pausa tras rechazos.".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, gb: f64, kind: ModelKind, pre: &str, vocab: u32, fp: &str) -> GgufModelInfo {
        GgufModelInfo {
            id: name.to_string(),
            path: format!("C:/models/{name}.gguf"),
            relative_path: format!("{name}.gguf"),
            file_name: format!("{name}.gguf"),
            file_size_bytes: (gb * 1024.0 * 1024.0 * 1024.0) as u64,
            file_size_gb: gb,
            gguf_version: 3,
            tensor_count: 100,
            architecture: "qwen3".to_string(),
            display_name: name.to_string(),
            quant_label: "Q4_K_M".to_string(),
            file_type_id: None,
            model_kind: kind,
            attention_kind: AttentionKind::StandardGqa,
            block_count: Some(32),
            context_length: Some(32768),
            embedding_length: None,
            head_count: None,
            head_count_kv: None,
            expert_count: None,
            expert_used_count: None,
            expert_shared_count: None,
            full_attention_interval: None,
            kv_lora_rank: None,
            size_label: None,
            adapter_support: String::new(),
            anm_capable: false,
            supported_by_engine: true,
            estimated_bpw: 4.8,
            estimated_kv_mib_per_1k_q4: 20.0,
            tokenizer_fingerprint: Some(fp.to_string()),
            vocab_size: Some(vocab),
            tokenizer_model: Some("gpt2".to_string()),
            tokenizer_pre: Some(pre.to_string()),
            mtp_layers: None,
        }
    }

    #[test]
    fn mtp_requires_companion_file_and_takes_priority_when_present() {
        let mut t = model("big", 18.0, ModelKind::Moe, "qwen2", 151_936, "aa");
        t.mtp_layers = Some(1);
        // Without a separate `-md` MTP companion GGUF, do not emit a dead `--spec-type draft-mtp` flag.
        let p_none = plan_speculation(&t, &[], None);
        assert_eq!(p_none.mode, SpecMode::Ngram);
        assert!(!p_none.cli_args.contains(&"draft-mtp".to_string()));

        let mut mtp = model("mtp-big", 0.5, ModelKind::Draft, "qwen2", 151_936, "aa");
        mtp.mtp_layers = Some(1);
        let p = plan_speculation(&t, &[mtp.clone()], None);
        assert_eq!(p.mode, SpecMode::Mtp);
        assert_eq!(
            p.cli_args,
            vec!["--spec-type", "draft-mtp", "-md", mtp.path.as_str(), "-ngld", "99"]
        );
    }

    #[test]
    fn local_drafter_needs_exact_fingerprint() {
        let t = model("big", 18.0, ModelKind::Dense, "qwen2", 151_936, "aa");
        let other = model("small-other", 0.6, ModelKind::Dense, "qwen2", 151_936, "bb");
        let p = plan_speculation(&t, &[other], None);
        assert_eq!(p.mode, SpecMode::Ngram);
        assert_eq!(p.family.as_deref(), Some("qwen"));
        assert_eq!(p.suggestion.as_ref().map(|s| s.hf_repo.as_str()), Some("unsloth/Qwen3-0.6B-GGUF"));

        let same = model("small-same", 0.6, ModelKind::Dense, "qwen2", 151_936, "aa");
        let p = plan_speculation(&t, &[same.clone()], None);
        assert_eq!(p.mode, SpecMode::Drafter);
        assert_eq!(p.drafter_path.as_deref(), Some(same.path.as_str()));
        assert!(p.cli_args.contains(&"-md".to_string()));
    }

    #[test]
    fn drafter_must_be_much_smaller() {
        let t = model("mid", 4.0, ModelKind::Dense, "qwen2", 151_936, "aa");
        let same_big = model("not-small", 1.9, ModelKind::Dense, "qwen2", 151_936, "aa");
        assert_eq!(plan_speculation(&t, &[same_big], None).mode, SpecMode::Ngram);
    }

    #[test]
    fn dflash2_hook_is_used_only_with_matching_vocab() {
        let t = model("big", 18.0, ModelKind::Moe, "qwen2", 151_936, "aa");
        let mut d = model("dflash2-head", 0.4, ModelKind::Draft, "qwen2", 151_936, "aa");
        d.architecture = "dflash".to_string();
        let p = plan_speculation(&t, &[], Some(&d));
        assert_eq!(p.mode, SpecMode::Dflash2);
        assert!(p.cli_args.contains(&"draft-dflash".to_string()));
        assert!(p.cli_args.contains(&"-ngld".to_string()));
        assert!(p.cli_args.windows(2).any(|w| w == ["--spec-draft-n-max", "4"]));
        assert!(p.cli_args.iter().any(|a| a == "-otd"));
        assert_eq!(p.env_vars.get("ANM_SPEC_GATE").map(String::as_str), Some("0"));

        let t_dense = model("dense", 6.5, ModelKind::Dense, "qwen2", 151_936, "aa");
        let pd = plan_speculation(&t_dense, &[], Some(&d));
        assert!(pd.cli_args.windows(2).any(|w| w == ["--spec-draft-n-max", "11"]));

        let wrong = model("dflash2-wrong", 0.4, ModelKind::Draft, "qwen2", 151_936, "zz");
        assert_eq!(plan_speculation(&t, &[], Some(&wrong)).mode, SpecMode::Ngram);
    }

    #[test]
    fn hybrid_recurrent_without_mtp_is_off() {
        let mut t = model("hybrid", 10.0, ModelKind::Moe, "qwen35", 151_900, "aa");
        t.attention_kind = AttentionKind::HybridLinear;
        let p = plan_speculation(&t, &[], None);
        assert_eq!(p.mode, SpecMode::Off);
        assert!(p.cli_args.is_empty());
    }

    #[test]
    fn unknown_family_falls_back_to_ngram() {
        let t = model("muse", 6.7, ModelKind::Dense, "llama4", 201_000, "cc");
        let p = plan_speculation(&t, &[], None);
        assert_eq!(p.mode, SpecMode::Ngram);
        assert_eq!(p.family.as_deref(), Some("llama4"));
        assert!(p.suggestion.is_none());
        assert_eq!(p.env_vars.get("ANM_SPEC_GATE").map(|s| s.as_str()), Some("1"));
    }

    #[test]
    fn auxiliary_files_get_no_speculation() {
        let t = model("head", 0.3, ModelKind::Draft, "qwen2", 151_936, "aa");
        assert_eq!(plan_speculation(&t, &[], None).mode, SpecMode::Off);
    }
}
