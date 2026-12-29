//! Hugging Face Hub API client & resumable streaming multi-shard GGUF downloader.
//!
//! Supports live search of GGUF repositories, multi-shard GGUF grouping (`-00001-of-0000N`)
//! with combined hardware fit scoring BEFORE download, resumable sequential multi-shard
//! HTTP Range downloads into `models/hf/`, live MB/s + ETA progress, cancellation, and cleanup.

use crate::gguf::{
    infer_quant_from_filename, inspect_gguf_bytes, is_auxiliary_filename, parse_gguf_shard_info,
    strip_gguf_shard_suffix, RemoteGgufProbe,
};
use crate::hardware::HardwareProfile;
use crate::planner::{
    estimate_remote_fit_with_probe, estimate_remote_gguf_fit, MemoryTier, RemoteFitEstimate,
};
use futures_util::{stream, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;
use tokio::sync::{watch, RwLock};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoHit {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub tags: Vec<String>,
    pub gated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfGgufFile {
    pub repo_id: String,
    pub path: String,
    pub file_name: String,
    pub shard_paths: Vec<String>,
    pub shard_count: usize,
    pub is_auxiliary: bool,
    pub size_bytes: u64,
    pub size_gb: f64,
    pub quant_label: String,
    pub fit: RemoteFitEstimate,
    pub already_local: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<RemoteGgufProbe>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Queued,
    Downloading,
    Completed,
    Cancelled,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJob {
    pub job_id: String,
    pub repo_id: String,
    pub file_path: String,
    pub display_name: String,
    pub shard_paths: Vec<String>,
    pub shard_count: usize,
    pub current_shard: usize,
    pub target_path: String,
    pub state: DownloadState,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub progress_pct: f64,
    pub speed_mb_s: f64,
    pub eta_seconds: Option<u64>,
    pub error: Option<String>,
}

struct ActiveJob {
    info: DownloadJob,
    cancel_tx: watch::Sender<bool>,
}

#[derive(Clone)]
pub struct HfManager {
    client: Client,
    models_root: PathBuf,
    jobs: Arc<RwLock<HashMap<String, ActiveJob>>>,
    probe_cache: Arc<RwLock<HashMap<String, RemoteGgufProbe>>>,
}

#[derive(Deserialize)]
struct RawHfModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gated: serde_json::Value,
}

#[derive(Deserialize)]
struct RawTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<RawLfsInfo>,
}

#[derive(Deserialize)]
struct RawLfsInfo {
    size: u64,
}

pub fn validate_repo_id(repo_id: &str) -> Result<(), String> {
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err("repo_id debe tener formato 'organizacion/modelo'.".into());
    }
    let ok = |s: &str| {
        !s.contains("..")
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if !ok(parts[0]) || !ok(parts[1]) {
        return Err("repo_id contiene caracteres no permitidos.".into());
    }
    Ok(())
}

pub fn validate_gguf_subpath(file_path: &str) -> Result<String, String> {
    if file_path.is_empty()
        || file_path.starts_with('/')
        || file_path.contains('\\')
        || file_path.contains("..")
        || file_path.contains('\0')
    {
        return Err("Ruta de archivo GGUF inválida.".into());
    }
    if !file_path.to_lowercase().ends_with(".gguf") {
        return Err("Solo se permiten archivos .gguf.".into());
    }
    let leaf = Path::new(file_path)
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "Nombre de archivo GGUF inválido.".to_string())?;
    if !leaf
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
    {
        return Err("El nombre del archivo GGUF contiene caracteres no seguros.".into());
    }
    Ok(leaf.to_string())
}

pub fn is_auxiliary_gguf(file_name: &str) -> bool {
    is_auxiliary_filename(file_name)
}

/// Expands a single shard path like `Q4/Model-00001-of-00003.gguf` into all ordered sibling shard paths.
pub fn expand_shard_paths(file_path: &str) -> Vec<String> {
    if let Some((base, _idx, total, width)) = parse_gguf_shard_info(file_path) {
        (1..=total)
            .map(|i| format!("{base}-{i:0width$}-of-{total:0width$}.gguf"))
            .collect()
    } else {
        vec![file_path.to_string()]
    }
}

/// Pure grouping & hardware-fit ranking over raw `(path, size_bytes)` HF tree entries.
pub fn group_raw_gguf_entries(
    repo_id: &str,
    entries: Vec<(String, u64)>,
    target_dir: &Path,
    hw: &HardwareProfile,
) -> Vec<HfGgufFile> {
    let mut shard_groups: BTreeMap<(String, u32), Vec<(u32, String, u64)>> = BTreeMap::new();
    let mut singles: Vec<(String, u64)> = Vec::new();

    for (path, size_bytes) in entries {
        if !path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        if let Some((base, index, total, _width)) = parse_gguf_shard_info(&path) {
            shard_groups
                .entry((base.to_ascii_lowercase(), total))
                .or_default()
                .push((index, path, size_bytes));
        } else {
            singles.push((path, size_bytes));
        }
    }

    let mut files: Vec<HfGgufFile> = Vec::new();

    for ((_key, _total), mut parts) in shard_groups {
        parts.sort_by_key(|(idx, _, _)| *idx);
        let primary_path = parts[0].1.clone();
        let primary_leaf = Path::new(&primary_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&primary_path)
            .to_string();
        let clean_name = strip_gguf_shard_suffix(&primary_leaf, true);
        let shard_paths: Vec<String> = parts.iter().map(|(_, p, _)| p.clone()).collect();
        let shard_count = shard_paths.len();
        let size_bytes: u64 = parts.iter().map(|(_, _, sz)| *sz).sum();
        let size_gb = (size_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
        let is_auxiliary = is_auxiliary_gguf(&clean_name);
        let quant_label = resolve_quant_label(&clean_name, is_auxiliary);
        let fit = estimate_remote_gguf_fit(&clean_name, size_bytes, hw);
        let already_local = shard_paths.iter().all(|sp| {
            Path::new(sp)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|leaf| target_dir.join(leaf).exists())
                .unwrap_or(false)
        });

        files.push(HfGgufFile {
            repo_id: repo_id.to_string(),
            path: primary_path,
            file_name: clean_name,
            shard_paths,
            shard_count,
            is_auxiliary,
            size_bytes,
            size_gb,
            quant_label,
            fit,
            already_local,
            probe: None,
        });
    }

    for (path, size_bytes) in singles {
        let size_gb = (size_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
        let file_name = Path::new(&path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&path)
            .to_string();
        let is_auxiliary = is_auxiliary_gguf(&file_name);
        let quant_label = resolve_quant_label(&file_name, is_auxiliary);
        let fit = estimate_remote_gguf_fit(&file_name, size_bytes, hw);
        let already_local = target_dir.join(&file_name).exists();

        files.push(HfGgufFile {
            repo_id: repo_id.to_string(),
            path: path.clone(),
            file_name,
            shard_paths: vec![path],
            shard_count: 1,
            is_auxiliary,
            size_bytes,
            size_gb,
            quant_label,
            fit,
            already_local,
            probe: None,
        });
    }

    sort_hf_files(&mut files);
    files
}

fn sort_hf_files(files: &mut [HfGgufFile]) {
    files.sort_by(|a, b| {
        let tier_rank = |f: &HfGgufFile| -> u8 {
            if f.is_auxiliary {
                return 5;
            }
            if let Some(ref p) = f.probe {
                if !p.supported_by_engine {
                    return 4;
                }
            }
            if !f.fit.fits_disk {
                return 3;
            }
            match f.fit.memory_tier {
                MemoryTier::VramResident
                | MemoryTier::RamToVramCache
                | MemoryTier::TightRamToVram => 0,
                MemoryTier::ThreeTierNvmeOverflow => 1,
                MemoryTier::CpuOnly => 2,
            }
        };
        tier_rank(a)
            .cmp(&tier_rank(b))
            .then_with(|| a.size_bytes.cmp(&b.size_bytes))
    });
}

fn resolve_quant_label(file_name: &str, is_auxiliary: bool) -> String {
    let q = infer_quant_from_filename(file_name);
    if q != "UNKNOWN" {
        return q;
    }
    if is_auxiliary {
        let lower = file_name.to_ascii_lowercase();
        if lower.contains("mmproj") || lower.contains("projector") {
            return "MMPROJ".to_string();
        }
        if lower.contains("imatrix") {
            return "IMATRIX".to_string();
        }
        if lower.contains("lora") {
            return "LORA".to_string();
        }
        if lower.contains("mtp") {
            return "MTP".to_string();
        }
        if lower.contains("dspark") {
            return "DSPARK".to_string();
        }
        if lower.contains("patch") {
            return "PATCH".to_string();
        }
        if lower.contains("eagle") || lower.contains("dflash") || lower.contains("draft") {
            return "DRAFT".to_string();
        }
        return "AUX".to_string();
    }
    q
}

impl HfManager {
    pub fn new(models_root: PathBuf) -> Self {
        let client = Client::builder()
            .user_agent("anm-harness/0.3 (adaptive-neural-memory)")
            .connect_timeout(Duration::from_secs(15))
            .build()
            .expect("HTTP client build");
        Self {
            client,
            models_root,
            jobs: Arc::new(RwLock::new(HashMap::new())),
            probe_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    fn auth_header(&self) -> Option<String> {
        std::env::var("HF_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty())
            .map(|t| format!("Bearer {}", t.trim()))
    }

    pub async fn search_gguf_repos(&self, query: &str, limit: usize) -> Result<Vec<HfRepoHit>, String> {
        let q = query.trim();
        let lim = limit.clamp(1, 30);
        let url = if q.is_empty() {
            format!(
                "https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit={lim}"
            )
        } else {
            let encoded = urlencoding::encode(q);
            format!(
                "https://huggingface.co/api/models?search={encoded}&filter=gguf&sort=downloads&direction=-1&limit={lim}"
            )
        };

        let mut req = self.client.get(&url).timeout(Duration::from_secs(20));
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("Error conectando con Hugging Face: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Hugging Face devolvió HTTP {}", resp.status()));
        }
        let rows: Vec<RawHfModel> = resp
            .json()
            .await
            .map_err(|e| format!("Error decodificando respuesta HF: {e}"))?;

        Ok(rows
            .into_iter()
            .map(|r| {
                let gated = match r.gated {
                    serde_json::Value::Bool(b) => b,
                    serde_json::Value::String(ref s) => !s.is_empty() && s != "false",
                    _ => false,
                };
                HfRepoHit {
                    id: r.id,
                    downloads: r.downloads,
                    likes: r.likes,
                    last_modified: r.last_modified,
                    tags: r.tags.into_iter().take(6).collect(),
                    gated,
                }
            })
            .collect())
    }

    pub async fn list_repo_gguf_files(
        &self,
        repo_id: &str,
        hw: &HardwareProfile,
    ) -> Result<Vec<HfGgufFile>, String> {
        validate_repo_id(repo_id)?;
        let url = format!("https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true");
        let mut req = self.client.get(&url).timeout(Duration::from_secs(20));
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", auth);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("Error consultando archivos de {repo_id}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Hugging Face tree devolvió HTTP {}", resp.status()));
        }
        let entries: Vec<RawTreeEntry> = resp
            .json()
            .await
            .map_err(|e| format!("Error leyendo árbol HF: {e}"))?;

        let raw_ggufs: Vec<(String, u64)> = entries
            .into_iter()
            .filter(|e| e.entry_type == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
            .map(|e| {
                let size_bytes = e.lfs.as_ref().map(|l| l.size).unwrap_or(e.size);
                (e.path, size_bytes)
            })
            .collect();

        let target_dir = self.repo_local_dir(repo_id);
        let mut files = group_raw_gguf_entries(repo_id, raw_ggufs, &target_dir, hw);

        // Pre-inspect top non-auxiliary candidate headers via HTTP Range (<= 256 KB each, 4x concurrent)
        // so the UI shows verified MoE/Dense/Auxiliary/Unsupported badges BEFORE downloading.
        let indices_to_probe: Vec<usize> = files
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.is_auxiliary)
            .take(6)
            .map(|(i, _)| i)
            .collect();

        if !indices_to_probe.is_empty() {
            let repo_owned = repo_id.to_string();
            let hw_clone = hw.clone();
            let probe_jobs: Vec<(usize, String, u64)> = indices_to_probe
                .into_iter()
                .map(|i| (i, files[i].path.clone(), files[i].size_bytes))
                .collect();

            let probed: Vec<(usize, Option<(RemoteGgufProbe, RemoteFitEstimate)>)> =
                stream::iter(probe_jobs)
                    .map(|(idx, fpath, sz)| {
                        let mgr = self.clone();
                        let repo = repo_owned.clone();
                        let hwc = hw_clone.clone();
                        async move {
                            let res = mgr.probe_remote_gguf(&repo, &fpath, sz, &hwc).await.ok();
                            (idx, res)
                        }
                    })
                    .buffer_unordered(4)
                    .collect()
                    .await;

            let mut first_verified_main: Option<RemoteGgufProbe> = None;
            for (idx, res) in probed {
                if let Some((probe, fit)) = res {
                    if !probe.is_auxiliary && first_verified_main.is_none() {
                        first_verified_main = Some(probe.clone());
                    }
                    if probe.is_auxiliary {
                        files[idx].is_auxiliary = true;
                    }
                    if files[idx].quant_label == "UNKNOWN" && probe.quant_label != "UNKNOWN" {
                        files[idx].quant_label = probe.quant_label.clone();
                    }
                    files[idx].fit = fit;
                    files[idx].probe = Some(probe);
                }
            }

            // Propagate verified repo architecture to remaining unprobed main quants in the same repo
            if let Some(ref base_probe) = first_verified_main {
                for f in &mut files {
                    if !f.is_auxiliary && f.probe.is_none() {
                        let mut inherited = base_probe.clone();
                        inherited.quant_label = f.quant_label.clone();
                        inherited.estimated_bpw = crate::gguf::estimated_bpw_for_quant(&f.quant_label);
                        f.fit = estimate_remote_fit_with_probe(&inherited, f.size_bytes, hw);
                        f.probe = Some(inherited);
                    }
                }
            }
            sort_hf_files(&mut files);
        }

        Ok(files)
    }

    /// Fetches the first 256 KB (or 1 MB fallback) of a remote GGUF via HTTP Range and parses its binary header.
    pub async fn probe_remote_gguf(
        &self,
        repo_id: &str,
        file_path: &str,
        total_size_bytes: u64,
        hw: &HardwareProfile,
    ) -> Result<(RemoteGgufProbe, RemoteFitEstimate), String> {
        validate_repo_id(repo_id)?;
        let leaf = validate_gguf_subpath(file_path)?;
        let cache_key = format!("{repo_id}::{file_path}");
        if let Some(cached) = self.probe_cache.read().await.get(&cache_key).cloned() {
            let fit = estimate_remote_fit_with_probe(&cached, total_size_bytes, hw);
            return Ok((cached, fit));
        }

        let encoded_path = file_path
            .split('/')
            .map(|seg| urlencoding::encode(seg).into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{encoded_path}");

        let fetch_prefix = |end_byte: u64| {
            let mut req = self
                .client
                .get(&url)
                .header("Range", format!("bytes=0-{end_byte}"))
                .timeout(Duration::from_secs(6));
            if let Some(auth) = self.auth_header() {
                req = req.header("Authorization", auth);
            }
            async move {
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("Error consultando cabecera remota: {e}"))?;
                let status = resp.status();
                if !status.is_success() {
                    return Err(format!("Hugging Face devolvió HTTP {status} al leer cabecera."));
                }
                let partial = status.as_u16() == 206;
                let bytes = resp
                    .bytes()
                    .await
                    .map_err(|e| format!("Error leyendo bytes de cabecera GGUF: {e}"))?;
                Ok::<(Vec<u8>, bool), String>((bytes.to_vec(), partial))
            }
        };

        let (bytes, was_partial) = fetch_prefix(262_143).await?;
        let mut probe = inspect_gguf_bytes(&bytes, &leaf, total_size_bytes)
            .map_err(|e| format!("Cabecera GGUF remota inválida: {e}"))?;

        if was_partial
            && probe.truncated
            && (probe.architecture == "unknown" || probe.block_count.is_none())
        {
            if let Ok((more_bytes, _)) = fetch_prefix(1_048_575).await {
                if let Ok(better) = inspect_gguf_bytes(&more_bytes, &leaf, total_size_bytes) {
                    probe = better;
                }
            }
        }

        let fit = estimate_remote_fit_with_probe(&probe, total_size_bytes, hw);
        self.probe_cache
            .write()
            .await
            .insert(cache_key, probe.clone());
        Ok((probe, fit))
    }

    fn repo_local_dir(&self, repo_id: &str) -> PathBuf {
        let slug = repo_id.replace('/', "__");
        self.models_root.join("hf").join(slug)
    }

    pub async fn list_downloads(&self) -> Vec<DownloadJob> {
        let map = self.jobs.read().await;
        let mut out: Vec<DownloadJob> = map.values().map(|a| a.info.clone()).collect();
        // Active jobs first, then alphabetically by job_id
        out.sort_by(|a, b| {
            let active_rank = |s: &DownloadState| match s {
                DownloadState::Downloading => 0,
                DownloadState::Queued => 1,
                DownloadState::Error => 2,
                DownloadState::Cancelled => 3,
                DownloadState::Completed => 4,
            };
            active_rank(&a.state)
                .cmp(&active_rank(&b.state))
                .then_with(|| a.job_id.cmp(&b.job_id))
        });
        out
    }

    pub async fn clear_finished_downloads(&self) -> Vec<DownloadJob> {
        {
            let mut map = self.jobs.write().await;
            map.retain(|_, job| {
                matches!(
                    job.info.state,
                    DownloadState::Queued | DownloadState::Downloading
                )
            });
        }
        self.list_downloads().await
    }

    pub async fn cancel_download(&self, job_id: &str) -> Result<(), String> {
        let map = self.jobs.read().await;
        let job = map
            .get(job_id)
            .ok_or_else(|| format!("Descarga '{job_id}' no encontrada."))?;
        let _ = job.cancel_tx.send(true);
        Ok(())
    }

    pub async fn start_download(
        &self,
        repo_id: String,
        file_path: String,
        shard_paths: Option<Vec<String>>,
        expected_total_bytes: Option<u64>,
    ) -> Result<DownloadJob, String> {
        validate_repo_id(&repo_id)?;
        let _ = validate_gguf_subpath(&file_path)?;

        let mut shards: Vec<String> = match shard_paths {
            Some(list) if !list.is_empty() => {
                let mut valid = Vec::with_capacity(list.len());
                for p in list {
                    let _ = validate_gguf_subpath(&p)?;
                    if !valid.contains(&p) {
                        valid.push(p);
                    }
                }
                valid
            }
            _ => expand_shard_paths(&file_path),
        };
        if shards.is_empty() {
            shards.push(file_path.clone());
        }
        // Keep shards in natural shard order when parseable
        shards.sort_by_key(|p| {
            parse_gguf_shard_info(p)
                .map(|(_, idx, _, _)| idx)
                .unwrap_or(1)
        });

        let primary_path = shards[0].clone();
        let primary_leaf = validate_gguf_subpath(&primary_path)?;
        let display_name = strip_gguf_shard_suffix(&primary_leaf, false);

        let dir = self.repo_local_dir(&repo_id);
        fs::create_dir_all(&dir)
            .await
            .map_err(|e| format!("No se pudo crear directorio de descarga: {e}"))?;
        let final_primary_path = dir.join(&primary_leaf);
        let job_id = format!("{repo_id}::{primary_path}");

        {
            let map = self.jobs.read().await;
            if let Some(existing) = map.get(&job_id) {
                if existing.info.state == DownloadState::Downloading
                    || existing.info.state == DownloadState::Queued
                {
                    return Ok(existing.info.clone());
                }
            }
        }

        let shard_count = shards.len();
        let initial_total = expected_total_bytes.unwrap_or(0);
        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        let initial = DownloadJob {
            job_id: job_id.clone(),
            repo_id: repo_id.clone(),
            file_path: primary_path,
            display_name,
            shard_paths: shards.clone(),
            shard_count,
            current_shard: 1,
            target_path: final_primary_path.to_string_lossy().into_owned(),
            state: DownloadState::Queued,
            bytes_downloaded: 0,
            total_bytes: initial_total,
            progress_pct: 0.0,
            speed_mb_s: 0.0,
            eta_seconds: None,
            error: None,
        };

        {
            let mut map = self.jobs.write().await;
            map.insert(
                job_id.clone(),
                ActiveJob {
                    info: initial.clone(),
                    cancel_tx,
                },
            );
        }

        let client = self.client.clone();
        let auth = self.auth_header();
        let jobs = self.jobs.clone();
        let jid = job_id.clone();

        tokio::spawn(async move {
            let mut combined_total = initial_total;
            let mut completed_prior_bytes: u64 = 0;
            let mut session_bytes: u64 = 0;
            let started_at = Instant::now();
            let mut last_tick = Instant::now();

            for (idx, shard_rel_path) in shards.iter().enumerate() {
                let shard_num = idx + 1;
                if *cancel_rx.borrow() {
                    let mut map = jobs.write().await;
                    if let Some(j) = map.get_mut(&jid) {
                        j.info.state = DownloadState::Cancelled;
                        j.info.speed_mb_s = 0.0;
                        j.info.eta_seconds = None;
                    }
                    return;
                }

                let leaf = match validate_gguf_subpath(shard_rel_path) {
                    Ok(l) => l,
                    Err(e) => {
                        let mut map = jobs.write().await;
                        if let Some(j) = map.get_mut(&jid) {
                            j.info.state = DownloadState::Error;
                            j.info.error = Some(e);
                            j.info.speed_mb_s = 0.0;
                            j.info.eta_seconds = None;
                        }
                        return;
                    }
                };
                let final_path = dir.join(&leaf);
                let part_path = dir.join(format!("{leaf}.part"));

                // For multi-shard downloads, skip shards already finalized on disk (resumes partial sets).
                if shard_count > 1 && final_path.exists() && !part_path.exists() {
                    if let Ok(meta) = fs::metadata(&final_path).await {
                        if meta.len() > 0 {
                            completed_prior_bytes = completed_prior_bytes.saturating_add(meta.len());
                            let mut map = jobs.write().await;
                            if let Some(j) = map.get_mut(&jid) {
                                j.info.state = DownloadState::Downloading;
                                j.info.current_shard = shard_num;
                                j.info.bytes_downloaded = completed_prior_bytes;
                                j.info.total_bytes = combined_total.max(completed_prior_bytes);
                                if j.info.total_bytes > 0 {
                                    j.info.progress_pct = ((completed_prior_bytes as f64
                                        / j.info.total_bytes as f64)
                                        * 1000.0)
                                        .round()
                                        / 10.0;
                                }
                            }
                            continue;
                        }
                    }
                }

                let encoded_path = shard_rel_path
                    .split('/')
                    .map(|seg| urlencoding::encode(seg).into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                let url = format!("https://huggingface.co/{repo_id}/resolve/main/{encoded_path}");

                let existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);
                let mut req = client.get(&url);
                if let Some(ref a) = auth {
                    req = req.header("Authorization", a.as_str());
                }
                if existing_len > 0 {
                    req = req.header("Range", format!("bytes={existing_len}-"));
                }

                let mut resp = match req.send().await {
                    Ok(r) => r,
                    Err(e) => {
                        let mut map = jobs.write().await;
                        if let Some(j) = map.get_mut(&jid) {
                            j.info.state = DownloadState::Error;
                            j.info.error = Some(format!("Error de red (parte {shard_num}/{shard_count}): {e}"));
                            j.info.speed_mb_s = 0.0;
                            j.info.eta_seconds = None;
                        }
                        return;
                    }
                };

                // Recover cleanly if a stale .part triggers HTTP 416 Range Not Satisfiable
                if resp.status().as_u16() == 416 && existing_len > 0 {
                    let mut retry = client.get(&url);
                    if let Some(ref a) = auth {
                        retry = retry.header("Authorization", a.as_str());
                    }
                    resp = match retry.send().await {
                        Ok(r) => r,
                        Err(e) => {
                            let mut map = jobs.write().await;
                            if let Some(j) = map.get_mut(&jid) {
                                j.info.state = DownloadState::Error;
                                j.info.error = Some(format!("Error reintentando parte {shard_num}: {e}"));
                                j.info.speed_mb_s = 0.0;
                                j.info.eta_seconds = None;
                            }
                            return;
                        }
                    };
                }

                if !resp.status().is_success() {
                    let status = resp.status();
                    let mut map = jobs.write().await;
                    if let Some(j) = map.get_mut(&jid) {
                        j.info.state = DownloadState::Error;
                        j.info.error = Some(format!(
                            "HTTP {status} descargando parte {shard_num}/{shard_count} desde Hugging Face."
                        ));
                        j.info.speed_mb_s = 0.0;
                        j.info.eta_seconds = None;
                    }
                    return;
                }

                let resuming = resp.status().as_u16() == 206 && existing_len > 0;
                let start_offset = if resuming { existing_len } else { 0 };
                let content_len = resp.content_length().unwrap_or(0);
                let shard_total = start_offset.saturating_add(content_len);
                if shard_count == 1 || combined_total < completed_prior_bytes.saturating_add(shard_total) {
                    combined_total = combined_total.max(completed_prior_bytes.saturating_add(shard_total));
                }

                let mut file = match if resuming {
                    OpenOptions::new().create(true).append(true).open(&part_path).await
                } else {
                    OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(&part_path)
                        .await
                } {
                    Ok(f) => f,
                    Err(e) => {
                        let mut map = jobs.write().await;
                        if let Some(j) = map.get_mut(&jid) {
                            j.info.state = DownloadState::Error;
                            j.info.error = Some(format!("Error abriendo archivo local: {e}"));
                            j.info.speed_mb_s = 0.0;
                            j.info.eta_seconds = None;
                        }
                        return;
                    }
                };

                let mut shard_downloaded = start_offset;
                {
                    let overall = completed_prior_bytes.saturating_add(shard_downloaded);
                    let mut map = jobs.write().await;
                    if let Some(j) = map.get_mut(&jid) {
                        j.info.state = DownloadState::Downloading;
                        j.info.current_shard = shard_num;
                        j.info.bytes_downloaded = overall;
                        j.info.total_bytes = combined_total;
                        if combined_total > 0 {
                            j.info.progress_pct =
                                ((overall as f64 / combined_total as f64) * 1000.0).round() / 10.0;
                        }
                    }
                }

                let mut stream = resp.bytes_stream();
                loop {
                    tokio::select! {
                        _ = cancel_rx.changed() => {
                            if *cancel_rx.borrow() {
                                let _ = file.flush().await;
                                let mut map = jobs.write().await;
                                if let Some(j) = map.get_mut(&jid) {
                                    j.info.state = DownloadState::Cancelled;
                                    j.info.speed_mb_s = 0.0;
                                    j.info.eta_seconds = None;
                                }
                                return;
                            }
                        }
                        chunk = stream.next() => {
                            match chunk {
                                Some(Ok(bytes)) => {
                                    if let Err(e) = file.write_all(&bytes).await {
                                        let mut map = jobs.write().await;
                                        if let Some(j) = map.get_mut(&jid) {
                                            j.info.state = DownloadState::Error;
                                            j.info.error = Some(format!("Error escribiendo disco: {e}"));
                                            j.info.speed_mb_s = 0.0;
                                            j.info.eta_seconds = None;
                                        }
                                        return;
                                    }
                                    shard_downloaded = shard_downloaded.saturating_add(bytes.len() as u64);
                                    session_bytes = session_bytes.saturating_add(bytes.len() as u64);
                                    if last_tick.elapsed() >= Duration::from_millis(250) {
                                        let overall = completed_prior_bytes.saturating_add(shard_downloaded);
                                        let elapsed = started_at.elapsed().as_secs_f64().max(0.05);
                                        let bytes_per_sec = session_bytes as f64 / elapsed;
                                        let speed_mb_s =
                                            ((bytes_per_sec / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
                                        let total_eff = combined_total.max(overall);
                                        let pct = if total_eff > 0 {
                                            ((overall as f64 / total_eff as f64) * 1000.0).round() / 10.0
                                        } else {
                                            0.0
                                        };
                                        let eta = if bytes_per_sec > 1024.0 && total_eff > overall {
                                            Some(((total_eff - overall) as f64 / bytes_per_sec).ceil() as u64)
                                        } else {
                                            None
                                        };
                                        let mut map = jobs.write().await;
                                        if let Some(j) = map.get_mut(&jid) {
                                            j.info.bytes_downloaded = overall;
                                            j.info.total_bytes = total_eff;
                                            j.info.progress_pct = pct.min(99.9);
                                            j.info.speed_mb_s = speed_mb_s;
                                            j.info.eta_seconds = eta;
                                        }
                                        last_tick = Instant::now();
                                    }
                                }
                                Some(Err(e)) => {
                                    let _ = file.flush().await;
                                    let mut map = jobs.write().await;
                                    if let Some(j) = map.get_mut(&jid) {
                                        j.info.state = DownloadState::Error;
                                        j.info.error = Some(format!("Stream interrumpido (reanudable): {e}"));
                                        j.info.speed_mb_s = 0.0;
                                        j.info.eta_seconds = None;
                                    }
                                    return;
                                }
                                None => break,
                            }
                        }
                    }
                }

                let _ = file.flush().await;
                drop(file);

                if let Err(e) = fs::rename(&part_path, &final_path).await {
                    let mut map = jobs.write().await;
                    if let Some(j) = map.get_mut(&jid) {
                        j.info.state = DownloadState::Error;
                        j.info.error = Some(format!("Error moviendo archivo final: {e}"));
                        j.info.speed_mb_s = 0.0;
                        j.info.eta_seconds = None;
                    }
                    return;
                }

                completed_prior_bytes = completed_prior_bytes.saturating_add(shard_downloaded);
            }

            let mut map = jobs.write().await;
            if let Some(j) = map.get_mut(&jid) {
                j.info.state = DownloadState::Completed;
                j.info.bytes_downloaded = completed_prior_bytes;
                j.info.total_bytes = combined_total.max(completed_prior_bytes);
                j.info.progress_pct = 100.0;
                j.info.speed_mb_s = 0.0;
                j.info.eta_seconds = Some(0);
            }
        });

        Ok(initial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuInfo;

    fn mock_hw() -> HardwareProfile {
        HardwareProfile {
            os: "windows x86_64".into(),
            cpu_brand: "Ryzen".into(),
            cpu_physical_cores: 6,
            cpu_logical_threads: 12,
            ram_total_mib: 16384,
            ram_available_mib: 12000,
            disk_free_gb: 120.0,
            disk_total_gb: 500.0,
            gpu: GpuInfo {
                detected: true,
                name: "RTX 4060".into(),
                vram_total_mib: 8188,
                vram_used_mib: 500,
                vram_free_mib: 7688,
                pcie_gen: Some(3),
                pcie_width: Some(8),
                est_pcie_gb_s: 6.72,
            },
            est_ram_gb_s: 20.0,
            est_nvme_gb_s: 2.3,
            recommended_threads: 6,
        }
    }

    #[test]
    fn repo_and_subpath_validation_rejects_traversal() {
        assert!(validate_repo_id("unsloth/Qwen3-30B-A3B-GGUF").is_ok());
        assert!(validate_repo_id("../etc/passwd").is_err());
        assert!(validate_repo_id("onlyone").is_err());

        assert!(validate_gguf_subpath("Qwen3-30B-UD-IQ2_M.gguf").is_ok());
        assert!(validate_gguf_subpath("../../evil.gguf").is_err());
        assert!(validate_gguf_subpath("script.exe").is_err());
        assert!(validate_gguf_subpath("/abs/model.gguf").is_err());
    }

    #[test]
    fn groups_multishard_ggufs_tracks_partial_local_and_sorts_aux_last() {
        let dir = std::env::temp_dir().join("anm_hf_group_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let gb = 1024u64 * 1024 * 1024;
        let entries = vec![
            (
                "IQ2_XXS/SampleMoE-35B-IQ2_XXS-00001-of-00002.gguf".to_string(),
                6 * gb,
            ),
            (
                "IQ2_XXS/SampleMoE-35B-IQ2_XXS-00002-of-00002.gguf".to_string(),
                5 * gb,
            ),
            ("mmproj-BF16.gguf".to_string(), gb),
            ("SampleMoE-35B-Repair-LoRA.gguf".to_string(), gb / 10),
            ("SampleMoE-35B-Q4_K_M.gguf".to_string(), 20 * gb),
        ];

        // Only shard 1 present locally -> already_local MUST be false
        std::fs::write(dir.join("SampleMoE-35B-IQ2_XXS-00001-of-00002.gguf"), b"part1").unwrap();
        let grouped = group_raw_gguf_entries("SampleOrg/SampleMoE-35B-GGUF", entries.clone(), &dir, &mock_hw());
        assert_eq!(grouped.len(), 4);

        // Recommended RAM->VRAM (11 GB) first, then NVMe overflow (20 GB), then auxiliary LoRA & mmproj last
        assert_eq!(grouped[0].file_name, "SampleMoE-35B-IQ2_XXS.gguf");
        assert_eq!(grouped[0].shard_count, 2);
        assert_eq!(grouped[0].size_bytes, 11 * gb);
        assert!(!grouped[0].already_local);
        assert!(!grouped[0].is_auxiliary);

        assert_eq!(grouped[1].file_name, "SampleMoE-35B-Q4_K_M.gguf");
        assert_eq!(grouped[1].shard_count, 1);

        assert!(grouped[2].is_auxiliary);
        assert_eq!(grouped[2].quant_label, "LORA");
        assert_eq!(grouped[3].file_name, "mmproj-BF16.gguf");
        assert!(grouped[3].is_auxiliary);

        // Once shard 2 also exists locally -> already_local becomes true
        std::fs::write(dir.join("SampleMoE-35B-IQ2_XXS-00002-of-00002.gguf"), b"part2").unwrap();
        let grouped_complete = group_raw_gguf_entries("SampleOrg/SampleMoE-35B-GGUF", entries, &dir, &mock_hw());
        assert!(grouped_complete[0].already_local);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expands_sibling_shards_from_primary_path() {
        let expanded = expand_shard_paths("Q4_K_M/Model-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(
            expanded,
            vec![
                "Q4_K_M/Model-Q4_K_M-00001-of-00003.gguf",
                "Q4_K_M/Model-Q4_K_M-00002-of-00003.gguf",
                "Q4_K_M/Model-Q4_K_M-00003-of-00003.gguf",
            ]
        );
        assert_eq!(expand_shard_paths("Single.gguf"), vec!["Single.gguf"]);
    }

    #[test]
    fn auxiliary_detector_catches_mtp_dspark_and_patch_traps() {
        assert!(is_auxiliary_gguf("mtp-Qwen3.8-Flash-Next-Q8_0.gguf"));
        assert!(is_auxiliary_gguf("DeepSeek-V4.1-Flash-1214-DSpark.gguf"));
        assert!(is_auxiliary_gguf("DeepSeek-V4.1-Maya patch.gguf"));
        assert!(is_auxiliary_gguf("patch-00001-of-00004.gguf"));
        assert!(!is_auxiliary_gguf("gpt-oss-20b-MXFP4.gguf"));
        assert_eq!(resolve_quant_label("mtp-Qwen3.8.gguf", true), "MTP");
        assert_eq!(resolve_quant_label("DeepSeek-DSpark.gguf", true), "DSPARK");
    }
}
