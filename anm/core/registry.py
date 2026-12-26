"""Universal Model Registry & Auto-Profile Discovery for ANM-v8.2 Pure Core.

Defaults to verified 32K native GPU context (`Q4_0` KV) with optional `8k` Turbo mode,
live-VRAM-safe MoE hot-cache budgets (respects Firefox/video playback), hybrid `-ncmoe` / `-ot`
pinning support, and automatic discovery of Phase 12 3-tier NVMe models (`IQ3_XXS` / `Q4_K_M`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

DEFAULT_SESSION_PRIMING: tuple[str, ...] = (
    "Escribe una funcion breve en Python que calcule la media de una lista y explique brevemente su complejidad en espanol.",
)


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    display_name: str
    family: str  # "qwen3_coder_moe" | "qwen3_moe" | "qwen35" | "deepseek" | "glm" | "qwen25" | "generic"
    arch_kind: str  # "sparse_moe" | "hybrid_linear" | "dense" | "mla_moe"
    model_path: Path
    ctx_size: int = 32768
    threads: int = 4
    cache_type_k: str = "q4_0"
    cache_type_v: str = "q4_0"
    batch_size: int = 2048
    ubatch_size: int = 256
    no_op_offload: bool = False
    # MoE dynamic hot-expert VRAM cache + hybrid layer-pinning options
    cpu_moe: bool = False
    n_cpu_moe: Optional[int] = None
    moe_cache_mib: Optional[int] = None
    nonexpert_reserve_mib: int = 1050
    moe_cache_cpu_share: Optional[float] = None
    moe_cache_fit: bool = False
    load_mode: Optional[str] = None
    override_tensors: tuple[str, ...] = ()
    # Dynamic Top-K / GGUF KV overrides
    override_kv: tuple[str, ...] = ()
    # Speculative decoding options
    spec_type: Optional[str] = None
    draft_model_path: Optional[Path] = None
    draft_n_max: Optional[int] = None
    draft_p_min: Optional[float] = None
    draft_n_ubatch: Optional[int] = None
    # Thinking / reasoning support
    supports_thinking_toggle: bool = False
    always_thinks: bool = False
    needs_warmup: bool = False
    priming_prompts: tuple[str, ...] = DEFAULT_SESSION_PRIMING
    # Optional LoRA specialists
    lora_paths: tuple[Path, ...] = ()
    lora_domain_ids: dict[str, int] = field(default_factory=dict)


def apply_ctx_mode(profile: ModelProfile, ctx_mode: str = "32k") -> ModelProfile:
    """Switch cleanly between `32k` (Long Context default) and `8k` (Turbo Max Hot-Cache)."""
    mode = (ctx_mode or "32k").lower().strip()
    if mode not in ("8k", "16k", "32k"):
        return profile
    if profile.family in ("qwen3_coder_moe", "qwen3_moe"):
        has_draft = profile.draft_model_path is not None
        if mode == "8k":
            return replace(profile, ctx_size=8192, moe_cache_mib=4900 if has_draft else 5300)
        if mode == "16k":
            return replace(profile, ctx_size=16384, moe_cache_mib=4500 if has_draft else 5000)
        return replace(profile, ctx_size=32768, moe_cache_mib=4000 if has_draft else 4400)
    if profile.family in ("qwen35", "qwen35_moe"):
        target = {"8k": 8192, "16k": 16384, "32k": 32768}[mode]
        return replace(profile, ctx_size=target)
    return profile


def discover_models(root: Path) -> dict[str, ModelProfile]:
    """Scan `models/` and return all ready-to-run universal model profiles."""
    m = root / "models"
    profiles: dict[str, ModelProfile] = {}

    # 1. Qwen3.5-35B-A3B (10.61 GiB) — NEW FLAGSHIP! Hybrid Gated-DeltaNet + Sparse MoE (51 tok/s @ 24K filled, 66 tok/s short, PPL 7.46!)
    q35_35b = m / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf"
    if q35_35b.exists():
        profiles["qwen35_35b_moe"] = ModelProfile(
            model_id="qwen35_35b_moe",
            display_name="Qwen3.5-35B-A3B · 32K Hybrid DeltaNet+MoE Top-6 (51 tok/s @ 24K!)",
            family="qwen35_moe",
            arch_kind="sparse_moe",
            model_path=q35_35b,
            ctx_size=32768,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            ubatch_size=1024,
            cpu_moe=True,
            moe_cache_mib=4600,
            nonexpert_reserve_mib=1800,
            moe_cache_cpu_share=0.0,
            override_kv=("qwen35moe.expert_used_count=int:6",),
            supports_thinking_toggle=True,
            needs_warmup=True,
        )

    # 2. Qwen3-Coder-30B-A3B (10.09 GiB) — 32K Native VRAM + Top-6 + Gated DFlash p=0.55 + ub=1024 / draft_ub=256
    q3c_30b = m / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf"
    q3c_df = m / "drafts" / "Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf"
    if q3c_30b.exists():
        profiles["qwen3_coder_30b"] = ModelProfile(
            model_id="qwen3_coder_30b",
            display_name="Qwen3-Coder-30B · 32K + Top-6 + DFlash p=0.55 (ub1024)",
            family="qwen3_coder_moe",
            arch_kind="sparse_moe",
            model_path=q3c_30b,
            ctx_size=32768,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            ubatch_size=1024,
            cpu_moe=True,
            moe_cache_mib=4000 if q3c_df.exists() else 4400,
            moe_cache_cpu_share=0.0,
            override_kv=("qwen3moe.expert_used_count=int:6",),
            spec_type="draft-dflash" if q3c_df.exists() else None,
            draft_model_path=q3c_df if q3c_df.exists() else None,
            draft_n_max=8 if q3c_df.exists() else None,
            draft_p_min=0.55 if q3c_df.exists() else None,
            draft_n_ubatch=256 if q3c_df.exists() else None,
            needs_warmup=True,
        )

    # 3. Qwen3-30B-A3B-Instruct-2507 (10.10 GiB) — 32K Native VRAM + Top-6 + ub=1024 (66-70 tok/s short, 25 tok/s @ 24K)
    q3_30b = m / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    if q3_30b.exists():
        profiles["qwen3_30b_moe"] = ModelProfile(
            model_id="qwen3_30b_moe",
            display_name="Qwen3-30B-A3B · 32K + Top-6 (ub1024 · 2.4x Prefill)",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=q3_30b,
            ctx_size=32768,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            ubatch_size=1024,
            cpu_moe=True,
            moe_cache_mib=4400,
            moe_cache_cpu_share=0.0,
            override_kv=("qwen3moe.expert_used_count=int:6",),
            needs_warmup=True,
        )

    # 2b/2c. Phase 12 High-Quality & 3-Tier NVMe Qwen3-30B variants (IQ3_XXS 12.9 GB & Q4_K_M 18.6 GB)
    p12_dir = m / "phase12_3tier"
    q3_iq3 = p12_dir / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf"
    if q3_iq3.exists():
        profiles["qwen3_30b_iq3"] = ModelProfile(
            model_id="qwen3_30b_iq3",
            display_name="Qwen3-30B-A3B IQ3_XXS (12.9 GB) · Alta Calidad + Top-6",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=q3_iq3,
            ctx_size=16384,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            cpu_moe=True,
            moe_cache_mib=4600,
            moe_cache_cpu_share=0.0,
            load_mode="mmap",
            override_kv=("qwen3moe.expert_used_count=int:6",),
            needs_warmup=True,
        )
    q3_q4 = p12_dir / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    if q3_q4.exists():
        profiles["qwen3_30b_q4_nvme"] = ModelProfile(
            model_id="qwen3_30b_q4_nvme",
            display_name="Qwen3-30B-A3B Q4_K_M (18.6 GB) · 3-Niveles NVMe→RAM→VRAM",
            family="qwen3_moe",
            arch_kind="sparse_moe",
            model_path=q3_q4,
            ctx_size=16384,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            cpu_moe=True,
            moe_cache_mib=4600,
            moe_cache_cpu_share=0.0,
            load_mode="mmap",
            override_kv=("qwen3moe.expert_used_count=int:6",),
            needs_warmup=True,
        )

    # 3. Qwen3.5-9B (Hybrid Gated-DeltaNet) + matched DFlash2 @ 32K (147-190 tok/s!)
    q35_9b = m / "qwen35" / "Qwen3.5-9B-IQ4_XS.gguf"
    q35_9b_df = m / "qwen35" / "qwen3.5-9b-dflash2-Q4_K_M.gguf"
    if q35_9b.exists():
        profiles["qwen35_9b"] = ModelProfile(
            model_id="qwen35_9b",
            display_name="Qwen3.5-9B · 32K Gated DeltaNet + DFlash2 (147-190 tok/s)",
            family="qwen35",
            arch_kind="hybrid_linear",
            model_path=q35_9b,
            ctx_size=32768,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            spec_type="draft-dflash2" if q35_9b_df.exists() else "ngram-cache",
            draft_model_path=q35_9b_df if q35_9b_df.exists() else None,
            draft_n_max=16 if q35_9b_df.exists() else None,
            draft_p_min=0.50 if q35_9b_df.exists() else None,
            supports_thinking_toggle=True,
            needs_warmup=True,
        )

    # 4. DeepSeek-R1-0528-Qwen3-8B + matched DFlash2
    ds_8b = m / "deepseek" / "DeepSeek-R1-0528-Qwen3-8B-IQ4_XS.gguf"
    ds_8b_df = m / "deepseek" / "deepseek-r1-0528-qwen3-8b-dflash2-5l-Q4_K_M.gguf"
    if ds_8b.exists():
        profiles["deepseek_r1_8b"] = ModelProfile(
            model_id="deepseek_r1_8b",
            display_name="DeepSeek-R1-0528-8B · Reasoning + DFlash2",
            family="deepseek",
            arch_kind="dense",
            model_path=ds_8b,
            ctx_size=16384,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            spec_type="draft-dflash2" if ds_8b_df.exists() else "ngram-cache",
            draft_model_path=ds_8b_df if ds_8b_df.exists() else None,
            draft_n_max=16 if ds_8b_df.exists() else None,
            draft_p_min=0.50 if ds_8b_df.exists() else None,
            supports_thinking_toggle=False,
            always_thinks=True,
            needs_warmup=True,
        )

    # 5. GLM-4.7-Flash (Zhipu MLA + 30B-A3B Sparse MoE)
    glm_30b = m / "glm" / "GLM-4.7-Flash-UD-IQ2_M.gguf"
    if glm_30b.exists():
        profiles["glm47_flash"] = ModelProfile(
            model_id="glm47_flash",
            display_name="GLM-4.7-Flash · 30B-A3B MLA+MoE Hot-Cache",
            family="glm",
            arch_kind="mla_moe",
            model_path=glm_30b,
            ctx_size=16384,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            moe_cache_fit=True,
            supports_thinking_toggle=True,
            needs_warmup=True,
        )

    # 6. Qwen3.5-4B (Ultra-Light 32K + DFlash2)
    q35_4b = m / "qwen35" / "Qwen3.5-4B-Q4_K_M.gguf"
    q35_4b_df = m / "qwen35" / "qwen3.5-4b-dflash2-Q4_K_M.gguf"
    if q35_4b.exists():
        profiles["qwen35_4b"] = ModelProfile(
            model_id="qwen35_4b",
            display_name="Qwen3.5-4B · Ultra-Light 32K + DFlash2",
            family="qwen35",
            arch_kind="hybrid_linear",
            model_path=q35_4b,
            ctx_size=32768,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            spec_type="draft-dflash2" if q35_4b_df.exists() else "ngram-cache",
            draft_model_path=q35_4b_df if q35_4b_df.exists() else None,
            draft_n_max=16 if q35_4b_df.exists() else None,
            draft_p_min=0.50 if q35_4b_df.exists() else None,
            supports_thinking_toggle=True,
            needs_warmup=True,
        )

    # 7. Qwen2.5-7B + 3 STaR LoRA Specialists
    q25_7b = m / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    draft_05b = m / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    if q25_7b.exists():
        ld = m / "loras"
        lpaths: list[Path] = []
        lmap: dict[str, int] = {}
        for dom, fn in [
            ("systems", "anm_roofline_star_r16.gguf"),
            ("code", "anm_code_star_r8.gguf"),
            ("data", "anm_data_star_r8.gguf"),
        ]:
            lp = ld / fn
            if lp.exists():
                lmap[dom] = len(lpaths)
                lpaths.append(lp)
        profiles["qwen25_7b_loras"] = ModelProfile(
            model_id="qwen25_7b_loras",
            display_name="Qwen2.5-7B + 3 STaR LoRAs",
            family="qwen25",
            arch_kind="dense",
            model_path=q25_7b,
            ctx_size=8192,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            spec_type="ngram-cache,draft-simple" if draft_05b.exists() else "ngram-cache",
            draft_model_path=draft_05b if draft_05b.exists() else None,
            draft_n_max=10 if draft_05b.exists() else None,
            draft_p_min=0.4 if draft_05b.exists() else None,
            lora_paths=tuple(lpaths),
            lora_domain_ids=lmap,
            needs_warmup=True,
        )

    custom_dir = m / "custom"
    if custom_dir.exists():
        for gg in sorted(custom_dir.glob("*.gguf")):
            cid = "custom_" + gg.stem.lower().replace("-", "_").replace(".", "_")[:24]
            sz_gb = gg.stat().st_size / 1e9
            is_moe = any(k in gg.name.lower() for k in ("moe", "a3b", "a4b", "mixtral", "glm-4.7"))
            profiles[cid] = ModelProfile(
                model_id=cid,
                display_name=f"{gg.stem} ({sz_gb:.1f} GB · Auto)",
                family="generic",
                arch_kind="sparse_moe" if is_moe else "dense",
                model_path=gg,
                ctx_size=16384 if sz_gb < 14.0 else 8192,
                cache_type_k="q4_0",
                cache_type_v="q4_0",
                moe_cache_fit=is_moe,
                spec_type=None if is_moe else "ngram-cache",
                needs_warmup=True,
            )

    return profiles
