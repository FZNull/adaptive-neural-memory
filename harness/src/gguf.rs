//! Zero-load binary GGUF v2/v3 metadata parser.
//!
//! Reads architecture, layer count, MoE expert geometry, hybrid DeltaNet/SSM and MLA
//! indicators, quantization type, and parameter estimates directly from the `.gguf` header
//! in <1 ms without mapping model weights into RAM or VRAM.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Moe,
    Dense,
    Draft,
    LoraAdapter,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    StandardGqa,
    HybridLinear,
    MlaCompressed,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufModelInfo {
    pub id: String,
    pub path: String,
    pub relative_path: String,
    pub file_name: String,
    pub file_size_bytes: u64,
    pub file_size_gb: f64,
    pub gguf_version: u32,
    pub tensor_count: u64,
    pub architecture: String,
    pub display_name: String,
    pub quant_label: String,
    pub file_type_id: Option<u32>,
    pub model_kind: ModelKind,
    pub attention_kind: AttentionKind,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub expert_shared_count: Option<u32>,
    pub full_attention_interval: Option<u32>,
    pub kv_lora_rank: Option<u32>,
    pub size_label: Option<String>,
    pub adapter_support: String,
    pub anm_capable: bool,
    pub estimated_bpw: f64,
    pub estimated_kv_mib_per_1k_q4: f64,
}

#[derive(Debug, Clone)]
enum GgufVal {
    U64(u64),
    I64(i64),
    Str(String),
    Skipped,
}

impl GgufVal {
    fn as_u32(&self) -> Option<u32> {
        match self {
            GgufVal::U64(v) => u32::try_from(*v).ok(),
            GgufVal::I64(v) if *v >= 0 => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            GgufVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn skip_bytes(r: &mut BufReader<File>, n: u64) -> io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    if n <= i64::MAX as u64 {
        r.seek_relative(n as i64)
    } else {
        r.seek(SeekFrom::Current(n as i64)).map(|_| ())
    }
}

fn read_string(r: &mut BufReader<File>, max_keep: usize) -> io::Result<Option<String>> {
    let len = read_u64(r)? as usize;
    if len > max_keep {
        skip_bytes(r, len as u64)?;
        return Ok(None);
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn scalar_byte_len(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_value(r: &mut BufReader<File>, vtype: u32) -> io::Result<()> {
    if let Some(sz) = scalar_byte_len(vtype) {
        skip_bytes(r, sz)?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            skip_bytes(r, len)?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = scalar_byte_len(elem_type) {
                let skip = count.saturating_mul(sz);
                skip_bytes(r, skip)?;
            } else {
                for _ in 0..count {
                    skip_value(r, elem_type)?;
                }
            }
            Ok(())
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF value type: {vtype}"),
        )),
    }
}

fn read_value(r: &mut BufReader<File>, vtype: u32, keep: bool) -> io::Result<GgufVal> {
    if !keep {
        skip_value(r, vtype)?;
        return Ok(GgufVal::Skipped);
    }
    match vtype {
        0 => Ok(GgufVal::U64(read_u8(r)? as u64)),
        1 => Ok(GgufVal::I64(read_u8(r)? as i8 as i64)),
        2 => Ok(GgufVal::U64(read_u16(r)? as u64)),
        3 => Ok(GgufVal::I64(read_u16(r)? as i16 as i64)),
        4 => Ok(GgufVal::U64(read_u32(r)? as u64)),
        5 => Ok(GgufVal::I64(read_u32(r)? as i32 as i64)),
        6 => {
            let _ = read_f32(r)?;
            Ok(GgufVal::Skipped)
        }
        7 => {
            let _ = read_u8(r)?;
            Ok(GgufVal::Skipped)
        }
        8 => Ok(match read_string(r, 4096)? {
            Some(s) => GgufVal::Str(s),
            None => GgufVal::Skipped,
        }),
        9 => {
            skip_value(r, 9)?;
            Ok(GgufVal::Skipped)
        }
        10 => Ok(GgufVal::U64(read_u64(r)?)),
        11 => Ok(GgufVal::I64(read_u64(r)? as i64)),
        12 => {
            let _ = read_f64(r)?;
            Ok(GgufVal::Skipped)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF value type: {vtype}"),
        )),
    }
}

fn should_keep_key(key: &str) -> bool {
    key.starts_with("general.")
        || key.starts_with("adapter.")
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".attention.kv_lora_rank")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".expert_shared_count")
        || key.ends_with(".full_attention_interval")
        || key.ends_with(".ssm.state_size")
}

pub fn file_type_to_label(ft: u32) -> Option<&'static str> {
    match ft {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4_MOE"),
        _ => None,
    }
}

pub fn infer_quant_from_filename(name: &str) -> String {
    let up = name.to_uppercase();
    const KNOWN: &[&str] = &[
        "MXFP4_MOE",
        "UD-IQ2_XXS",
        "UD-IQ2_XS",
        "UD-IQ2_M",
        "UD-IQ2_S",
        "UD-IQ3_XXS",
        "UD-IQ3_XS",
        "UD-IQ4_XS",
        "UD-Q2_K_XL",
        "UD-Q3_K_XL",
        "UD-Q4_K_XL",
        "UD-Q5_K_XL",
        "UD-Q6_K_XL",
        "UD-Q8_K_XL",
        "UD-Q4_K_M",
        "Q2_K_XL",
        "Q3_K_XL",
        "Q4_K_XL",
        "Q5_K_XL",
        "Q6_K_XL",
        "Q8_K_XL",
        "IQ1_S",
        "IQ1_M",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ2_M",
        "IQ3_XXS",
        "IQ3_XS",
        "IQ3_S",
        "IQ3_M",
        "IQ4_XS",
        "IQ4_NL",
        "Q2_K_S",
        "Q2_K_L",
        "Q2_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K_S",
        "Q4_K_M",
        "Q4_K_L",
        "Q4_0",
        "Q5_K_S",
        "Q5_K_M",
        "Q5_K_L",
        "Q6_K",
        "Q8_0",
        "BF16",
        "F16",
    ];
    for tag in KNOWN {
        if up.contains(tag) {
            return tag.trim_start_matches("UD-").to_string();
        }
    }
    "UNKNOWN".to_string()
}

/// Parses split GGUF shard filenames such as `Model-Q4_K_M-00001-of-00003.gguf`
/// (with optional subdirectory prefix). Returns `(base_stem_without_shard, index, total, digit_width)`.
pub fn parse_gguf_shard_info(path_or_name: &str) -> Option<(String, u32, u32, usize)> {
    let lower = path_or_name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &path_or_name[..path_or_name.len() - 5];
    let lower_stem = &lower[..lower.len() - 5];
    let of_pos = lower_stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if !(2..=6).contains(&total_str.len()) || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let before_of = &stem[..of_pos];
    let dash_pos = before_of.rfind('-')?;
    let index_str = &before_of[dash_pos + 1..];
    if !(2..=6).contains(&index_str.len()) || !index_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let base = &before_of[..dash_pos];
    if base.is_empty() || base.ends_with('/') || base.ends_with('\\') {
        return None;
    }
    let index: u32 = index_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if index == 0 || total <= 1 || index > total {
        return None;
    }
    Some((base.to_string(), index, total, index_str.len()))
}

/// Removes `-00001-of-0000N` from a shard filename/stem while preserving `.gguf` if `keep_ext` is true.
pub fn strip_gguf_shard_suffix(name: &str, keep_ext: bool) -> String {
    if let Some((base, _, _, _)) = parse_gguf_shard_info(name) {
        if keep_ext {
            format!("{base}.gguf")
        } else {
            base
        }
    } else if keep_ext {
        name.to_string()
    } else {
        name.strip_suffix(".gguf")
            .or_else(|| name.strip_suffix(".GGUF"))
            .unwrap_or(name)
            .to_string()
    }
}

pub fn estimated_bpw_for_quant(quant: &str) -> f64 {
    let q = quant.to_uppercase();
    if q.contains("IQ1_S") {
        1.56
    } else if q.contains("IQ1_M") {
        1.75
    } else if q.contains("IQ2_XXS") {
        2.06
    } else if q.contains("IQ2_XS") {
        2.31
    } else if q.contains("IQ2_S") {
        2.50
    } else if q.contains("IQ2_M") {
        2.70
    } else if q.contains("Q2_K") {
        3.00
    } else if q.contains("IQ3_XXS") {
        3.06
    } else if q.contains("IQ3_XS") {
        3.30
    } else if q.contains("Q3_K") || q.contains("IQ3") {
        3.60
    } else if q.contains("IQ4_XS") || q.contains("MXFP4") {
        4.25
    } else if q.contains("Q4_0") || q.contains("Q4_K_S") {
        4.50
    } else if q.contains("Q4_K") || q.contains("IQ4") {
        4.85
    } else if q.contains("Q5_") {
        5.65
    } else if q.contains("Q6_K") {
        6.56
    } else if q.contains("Q8_0") {
        8.50
    } else if q.contains("BF16") || q.contains("F16") {
        16.0
    } else {
        4.50
    }
}

fn find_arch_u32(kv: &HashMap<String, GgufVal>, arch: &str, suffix: &str) -> Option<u32> {
    let exact = format!("{arch}.{suffix}");
    if let Some(v) = kv.get(&exact).and_then(|v| v.as_u32()) {
        return Some(v);
    }
    let tail = format!(".{suffix}");
    kv.iter()
        .find(|(k, _)| k.ends_with(&tail))
        .and_then(|(_, v)| v.as_u32())
}

pub fn inspect_gguf(path: &Path, models_root: &Path) -> io::Result<GgufModelInfo> {
    let meta = fs::metadata(path)?;
    let file_size_bytes = meta.len();
    let file_size_gb = (file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;

    let file = File::open(path)?;
    let mut r = BufReader::with_capacity(64 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF file"));
    }
    let gguf_version = read_u32(&mut r)?;
    if !(2..=3).contains(&gguf_version) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF version: {gguf_version}"),
        ));
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    for _ in 0..kv_count {
        let key_opt = read_string(&mut r, 512)?;
        let vtype = read_u32(&mut r)?;
        if let Some(key) = key_opt {
            let keep = should_keep_key(&key);
            let val = read_value(&mut r, vtype, keep)?;
            if keep {
                kv.insert(key, val);
            }
        } else {
            skip_value(&mut r, vtype)?;
        }
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.gguf")
        .to_string();
    let relative_path = path
        .strip_prefix(models_root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");

    let arch = kv
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let general_type = kv
        .get("general.type")
        .and_then(|v| v.as_str())
        .unwrap_or("model")
        .to_lowercase();
    let raw_display = kv
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| strip_gguf_shard_suffix(&file_name, false));
    let display_name = strip_gguf_shard_suffix(&format!("{raw_display}.gguf"), false);
    let file_type_id = kv.get("general.file_type").and_then(|v| v.as_u32());
    let fn_quant = infer_quant_from_filename(&file_name);
    let quant_label = if fn_quant != "UNKNOWN" {
        fn_quant
    } else if let Some(ft) = file_type_id.and_then(file_type_to_label) {
        ft.to_string()
    } else {
        "UNKNOWN".to_string()
    };

    let block_count = find_arch_u32(&kv, &arch, "block_count");
    let context_length = find_arch_u32(&kv, &arch, "context_length");
    let embedding_length = find_arch_u32(&kv, &arch, "embedding_length");
    let head_count = find_arch_u32(&kv, &arch, "attention.head_count");
    let head_count_kv = find_arch_u32(&kv, &arch, "attention.head_count_kv");
    let key_length = find_arch_u32(&kv, &arch, "attention.key_length");
    let value_length = find_arch_u32(&kv, &arch, "attention.value_length");
    let expert_count = find_arch_u32(&kv, &arch, "expert_count");
    let expert_used_count = find_arch_u32(&kv, &arch, "expert_used_count");
    let expert_shared_count = find_arch_u32(&kv, &arch, "expert_shared_count");
    let full_attention_interval = find_arch_u32(&kv, &arch, "full_attention_interval");
    let kv_lora_rank = find_arch_u32(&kv, &arch, "attention.kv_lora_rank");
    let has_ssm = find_arch_u32(&kv, &arch, "ssm.state_size").is_some();
    let size_label = kv
        .get("general.size_label")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let lower_path = relative_path.to_lowercase();
    let model_kind = if general_type == "adapter" || kv.contains_key("adapter.type") || lower_path.contains("lora") {
        ModelKind::LoraAdapter
    } else if lower_path.contains("dflash")
        || lower_path.starts_with("drafts/")
        || (file_size_gb < 1.1 && expert_count.unwrap_or(0) == 0 && block_count.unwrap_or(99) <= 28)
    {
        ModelKind::Draft
    } else if expert_count.unwrap_or(0) > 1 {
        ModelKind::Moe
    } else if block_count.unwrap_or(0) > 0 {
        ModelKind::Dense
    } else {
        ModelKind::Unknown
    };

    let attention_kind = if has_ssm || full_attention_interval.unwrap_or(0) > 1 || arch.contains("35") {
        AttentionKind::HybridLinear
    } else if kv_lora_rank.unwrap_or(0) > 0 || arch.contains("deepseek") || arch.contains("glm4moe") {
        AttentionKind::MlaCompressed
    } else if block_count.is_some() {
        AttentionKind::StandardGqa
    } else {
        AttentionKind::Unknown
    };

    let anm_capable = model_kind == ModelKind::Moe;
    let adapter_support = match (&model_kind, &attention_kind) {
        (ModelKind::Moe, AttentionKind::HybridLinear) => {
            format!("ANM-v11 Universal MoE + DeltaNet Rollback ({arch})")
        }
        (ModelKind::Moe, AttentionKind::MlaCompressed) => {
            format!("ANM-v11 Universal MoE + MLA ({arch})")
        }
        (ModelKind::Moe, _) => format!("ANM-v11 Universal MoE ({arch})"),
        (ModelKind::Dense, _) => format!("Runtime Estándar Denso ({arch})"),
        (ModelKind::Draft, _) => format!("Borrador Especulativo ({arch})"),
        (ModelKind::LoraAdapter, _) => "Adaptador LoRA GGUF".to_string(),
        (ModelKind::Unknown, _) => format!("Sin soporte ANM ({arch})"),
    };

    // Estimate KV cache size in MiB per 1,024 tokens at Q4_0 (~0.5625 bytes/elem)
    let n_layers = block_count.unwrap_or(32) as f64;
    let attn_layer_ratio = match attention_kind {
        AttentionKind::HybridLinear => {
            let interval = full_attention_interval.unwrap_or(4).max(2) as f64;
            1.0 / interval
        }
        _ => 1.0,
    };
    let kv_heads = head_count_kv.or(head_count).unwrap_or(4) as f64;
    let d_head = key_length
        .or(value_length)
        .unwrap_or_else(|| {
            embedding_length
                .zip(head_count)
                .map(|(e, h)| (e / h.max(1)).max(64))
                .unwrap_or(128)
        }) as f64;
    let kv_bytes_per_tok = (n_layers * attn_layer_ratio) * (kv_heads * d_head * 2.0) * 0.5625;
    let estimated_kv_mib_per_1k_q4 = ((kv_bytes_per_tok * 1024.0) / (1024.0 * 1024.0) * 10.0).round() / 10.0;

    let id = relative_path
        .trim_end_matches(".gguf")
        .replace(['/', ' ', '.'], "_")
        .to_lowercase();

    Ok(GgufModelInfo {
        id,
        path: path.to_string_lossy().into_owned(),
        relative_path,
        file_name,
        file_size_bytes,
        file_size_gb,
        gguf_version,
        tensor_count,
        architecture: arch,
        display_name,
        quant_label: quant_label.clone(),
        file_type_id,
        model_kind,
        attention_kind,
        block_count,
        context_length,
        embedding_length,
        head_count,
        head_count_kv,
        expert_count,
        expert_used_count,
        expert_shared_count,
        full_attention_interval,
        kv_lora_rank,
        size_label,
        adapter_support,
        anm_capable,
        estimated_bpw: estimated_bpw_for_quant(&quant_label),
        estimated_kv_mib_per_1k_q4,
    })
}

pub fn scan_models_dir(models_root: &Path) -> Vec<GgufModelInfo> {
    let mut found: Vec<PathBuf> = Vec::new();
    fn walk(dir: &Path, acc: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, acc);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                acc.push(p);
            }
        }
    }
    walk(models_root, &mut found);
    found.sort();

    // Aggregate sibling shard sizes & presence counts so multi-shard GGUFs appear once with total size.
    let mut shard_totals: HashMap<(PathBuf, String, u32), (u64, u32)> = HashMap::new();
    for path in &found {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some((base, _idx, total, _w)) = parse_gguf_shard_info(fname) {
            let parent = path.parent().unwrap_or(models_root).to_path_buf();
            let sz = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let entry = shard_totals
                .entry((parent, base.to_ascii_lowercase(), total))
                .or_insert((0, 0));
            entry.0 = entry.0.saturating_add(sz);
            entry.1 = entry.1.saturating_add(1);
        }
    }

    let mut out = Vec::new();
    for path in found {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let shard_info = parse_gguf_shard_info(fname);
        if let Some((_, idx, _, _)) = shard_info {
            if idx > 1 {
                // Skip continuation shards (-00002-of-..., -00003-of-...)
                continue;
            }
        }
        if let Ok(mut info) = inspect_gguf(&path, models_root) {
            if let Some((base, _idx, total, _w)) = shard_info {
                let parent = path.parent().unwrap_or(models_root).to_path_buf();
                if let Some(&(combined_bytes, present_count)) =
                    shard_totals.get(&(parent, base.to_ascii_lowercase(), total))
                {
                    info.file_size_bytes = combined_bytes;
                    info.file_size_gb =
                        (combined_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round()
                            / 100.0;
                    if present_count < total {
                        info.adapter_support = format!(
                            "{} · Incompleto ({present_count}/{total} partes)",
                            info.adapter_support
                        );
                    }
                }
            }
            out.push(info);
        }
    }
    // Sort MoE first (largest first), then Dense, then Draft, then LoRA
    out.sort_by(|a, b| {
        let rank = |k: &ModelKind| match k {
            ModelKind::Moe => 0,
            ModelKind::Dense => 1,
            ModelKind::Draft => 2,
            ModelKind::LoraAdapter => 3,
            ModelKind::Unknown => 4,
        };
        rank(&a.model_kind)
            .cmp(&rank(&b.model_kind))
            .then_with(|| b.file_size_bytes.cmp(&a.file_size_bytes))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_moe_gguf_header_with_large_array_skip() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&480u64.to_le_bytes()); // tensors
        buf.extend_from_slice(&6u64.to_le_bytes()); // kv count

        // 1: general.architecture = "qwen3moe"
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "qwen3moe");

        // 2: tokenizer.ggml.tokens = array of 3 strings (must be skipped cleanly)
        write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // elem string
        buf.extend_from_slice(&3u64.to_le_bytes());
        write_gguf_str(&mut buf, "hello");
        write_gguf_str(&mut buf, "world");
        write_gguf_str(&mut buf, "!");

        // 3: qwen3moe.block_count = 48
        write_gguf_str(&mut buf, "qwen3moe.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&48u32.to_le_bytes());

        // 4: qwen3moe.expert_count = 128
        write_gguf_str(&mut buf, "qwen3moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());

        // 5: qwen3moe.expert_used_count = 8
        write_gguf_str(&mut buf, "qwen3moe.expert_used_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        // 6: general.file_type = 29 (IQ2_M)
        write_gguf_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&29u32.to_le_bytes());

        let tmp = std::env::temp_dir().join("anm_test_moe_header.gguf");
        let mut f = File::create(&tmp).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let info = inspect_gguf(&tmp, &std::env::temp_dir()).unwrap();
        let _ = fs::remove_file(&tmp);

        assert_eq!(info.architecture, "qwen3moe");
        assert_eq!(info.model_kind, ModelKind::Moe);
        assert!(info.anm_capable);
        assert_eq!(info.block_count, Some(48));
        assert_eq!(info.expert_count, Some(128));
        assert_eq!(info.expert_used_count, Some(8));
        assert_eq!(info.quant_label, "IQ2_M");
    }

    fn build_minimal_moe_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&100u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());

        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "qwen3moe");

        write_gguf_str(&mut buf, "qwen3moe.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());

        write_gguf_str(&mut buf, "qwen3moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());
        buf
    }

    #[test]
    fn shard_parser_and_scan_skips_shard_2_and_sums_sizes() {
        let parsed = parse_gguf_shard_info("Q4/SampleMoE-35B-IQ2_XXS-00001-of-00002.gguf").unwrap();
        assert_eq!(parsed, ("Q4/SampleMoE-35B-IQ2_XXS".to_string(), 1, 2, 5));
        assert!(parse_gguf_shard_info("Qwen3-30B-IQ2_M.gguf").is_none());
        assert_eq!(
            strip_gguf_shard_suffix("SampleMoE-35B-IQ2_XXS-00001-of-00002.gguf", false),
            "SampleMoE-35B-IQ2_XXS"
        );

        let dir = std::env::temp_dir().join("anm_shard_scan_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut shard1 = build_minimal_moe_gguf_bytes();
        shard1.resize(4096, 0);
        let mut shard2 = build_minimal_moe_gguf_bytes();
        shard2.resize(6144, 0);

        fs::write(dir.join("SampleMoE-35B-IQ2_XXS-00001-of-00002.gguf"), &shard1).unwrap();
        fs::write(dir.join("SampleMoE-35B-IQ2_XXS-00002-of-00002.gguf"), &shard2).unwrap();

        let models = scan_models_dir(&dir);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].file_size_bytes, 4096 + 6144);
        assert_eq!(models[0].display_name, "SampleMoE-35B-IQ2_XXS");
        assert!(!models[0].adapter_support.contains("Incompleto"));
    }
}
