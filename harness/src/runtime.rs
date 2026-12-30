//! Managed `llama-server` process supervisor + ANM-v11 live telemetry parser.
//!
//! Starts in standby mode (0 MB VRAM, zero GPU activity) until the user explicitly loads a model.
//! Uses a per-process random internal API key and cleanly terminates the child process on unload.

use crate::gguf::{GgufModelInfo, ModelKind};
use crate::planner::ExecutionPlan;
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::RwLock;

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// Kernel-enforced Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).
    /// Guarantees assigned child processes terminate immediately if the job is dropped
    /// or if the parent exits, crashes, or is force-killed on Windows.
    pub struct KillOnCloseJob {
        handle: HANDLE,
    }

    // Kernel job HANDLEs are process-wide and safe to transfer across threads.
    unsafe impl Send for KillOnCloseJob {}
    unsafe impl Sync for KillOnCloseJob {}

    impl KillOnCloseJob {
        pub fn attach_raw_handle(process_handle: *mut c_void) -> Result<Self, String> {
            unsafe {
                let job = CreateJobObjectW(null(), null());
                if job.is_null() {
                    return Err(format!(
                        "CreateJobObjectW failed: {}",
                        std::io::Error::last_os_error()
                    ));
                }

                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

                let ok_set = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok_set == 0 {
                    let err = std::io::Error::last_os_error();
                    CloseHandle(job);
                    return Err(format!("SetInformationJobObject failed: {err}"));
                }

                let ok_assign = AssignProcessToJobObject(job, process_handle as HANDLE);
                if ok_assign == 0 {
                    let err = std::io::Error::last_os_error();
                    CloseHandle(job);
                    return Err(format!("AssignProcessToJobObject failed: {err}"));
                }

                Ok(Self { handle: job })
            }
        }
    }

    impl Drop for KillOnCloseJob {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RuntimePhase {
    Idle,
    Starting,
    Ready,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AnmTelemetry {
    pub specgate_line: Option<String>,
    pub coldskip_line: Option<String>,
    pub hotset_line: Option<String>,
    pub shadow_line: Option<String>,
    pub pagekv_line: Option<String>,
    pub profile_line: Option<String>,
    pub progress_line: Option<String>,
    pub last_decode_tps: Option<f64>,
    pub last_prompt_tps: Option<f64>,
}

/// Translates raw `llama-server` stderr logs into an actionable Spanish root-cause error.
pub fn classify_server_crash(logs: &[String], status_str: &str) -> String {
    for line in logs.iter().rev() {
        let low = line.to_ascii_lowercase();
        if low.contains("unknown model architecture") {
            return format!("Arquitectura no soportada por este motor llama.cpp: {}", line.trim());
        }
        if low.contains("out of memory")
            || low.contains("cudamalloc failed")
            || low.contains("cuda_error_out_of_memory")
            || low.contains("failed to allocate")
        {
            return "Memoria VRAM/RAM insuficiente (OOM) al cargar el modelo. Reduce el contexto (4K–8K) o cierra apps que consuman GPU.".to_string();
        }
        if low.contains("type_k") && low.contains("type_v") {
            return format!("Incompatibilidad de cuantización KV para esta arquitectura: {}", line.trim());
        }
        if low.contains("failed to open")
            || low.contains("split") && low.contains("missing")
            || low.contains("corrupted")
        {
            return format!("Archivo GGUF incompleto o corrupto (faltan shards): {}", line.trim());
        }
        if low.contains("missing tensor") || low.contains("tensor not found") {
            return format!("Faltan tensores esperados en el GGUF (posible archivo auxiliar o versión incompatible): {}", line.trim());
        }
    }
    if let Some(detail) = logs.iter().rev().find(|l| {
        let low = l.to_ascii_lowercase();
        (low.contains("error:") || low.contains("fatal") || low.contains("failed to load"))
            && !low.contains("[anm-harness]")
    }) {
        return format!("llama-server falló ({status_str}): {}", detail.trim());
    }
    format!("llama-server terminó inesperadamente ({status_str}). Revisa los logs.")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeSnapshot {
    pub phase: RuntimePhase,
    pub server_bin: String,
    pub server_bin_exists: bool,
    pub patched_anm_engine: bool,
    pub active_model: Option<GgufModelInfo>,
    pub active_plan: Option<ExecutionPlan>,
    pub internal_port: Option<u16>,
    pub boot_ms: Option<u64>,
    pub error: Option<String>,
    pub telemetry: AnmTelemetry,
    pub recent_logs: Vec<String>,
}

struct ManagedRuntime {
    phase: RuntimePhase,
    child: Option<Child>,
    #[cfg(windows)]
    job: Option<win_job::KillOnCloseJob>,
    active_model: Option<GgufModelInfo>,
    active_plan: Option<ExecutionPlan>,
    internal_port: Option<u16>,
    internal_api_key: String,
    boot_ms: Option<u64>,
    error: Option<String>,
    telemetry: AnmTelemetry,
    logs: VecDeque<String>,
}

#[derive(Clone)]
pub struct RuntimeManager {
    server_bin: PathBuf,
    patched_anm_engine: bool,
    client: Client,
    inner: Arc<RwLock<ManagedRuntime>>,
}

pub fn resolve_llama_server_bin(repo_root: &Path) -> (PathBuf, bool) {
    if let Ok(override_path) = std::env::var("ANM_LLAMA_SERVER_BIN") {
        let p = PathBuf::from(override_path);
        if p.exists() {
            return (p, true);
        }
    }
    let patched = repo_root
        .join("_llama_src")
        .join("build")
        .join("bin")
        .join("llama-server.exe");
    if patched.exists() && patched.parent().map(|d| d.join("llama.dll").exists()).unwrap_or(false) {
        return (patched, true);
    }
    let stock = repo_root.join("bin").join("llama-cpp").join("llama-server.exe");
    (stock, false)
}

fn free_local_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18088)
}

fn random_key() -> String {
    let mut b = [0u8; 24];
    rand::rngs::OsRng.fill_bytes(&mut b);
    hex::encode(b)
}

impl RuntimeManager {
    pub fn new(repo_root: &Path) -> Self {
        let (server_bin, patched_anm_engine) = resolve_llama_server_bin(repo_root);
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("runtime HTTP client");

        Self {
            server_bin,
            patched_anm_engine,
            client,
            inner: Arc::new(RwLock::new(ManagedRuntime {
                phase: RuntimePhase::Idle,
                child: None,
                #[cfg(windows)]
                job: None,
                active_model: None,
                active_plan: None,
                internal_port: None,
                internal_api_key: random_key(),
                boot_ms: None,
                error: None,
                telemetry: AnmTelemetry::default(),
                logs: VecDeque::with_capacity(120),
            })),
        }
    }

    pub async fn snapshot(&self) -> RuntimeSnapshot {
        let g = self.inner.read().await;
        RuntimeSnapshot {
            phase: g.phase.clone(),
            server_bin: self.server_bin.to_string_lossy().into_owned(),
            server_bin_exists: self.server_bin.exists(),
            patched_anm_engine: self.patched_anm_engine,
            active_model: g.active_model.clone(),
            active_plan: g.active_plan.clone(),
            internal_port: g.internal_port,
            boot_ms: g.boot_ms,
            error: g.error.clone(),
            telemetry: g.telemetry.clone(),
            recent_logs: g.logs.iter().cloned().collect(),
        }
    }

    pub async fn unload(&self) {
        let mut g = self.inner.write().await;
        #[cfg(windows)]
        let had_job = g.job.is_some();
        #[cfg(not(windows))]
        let had_job = false;

        if g.child.is_none() && !had_job && g.phase == RuntimePhase::Idle {
            return;
        }

        // Drop the Windows Job Object first so the kernel terminates the entire child tree.
        #[cfg(windows)]
        drop(g.job.take());

        if let Some(mut child) = g.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        g.phase = RuntimePhase::Idle;
        g.active_model = None;
        g.active_plan = None;
        g.internal_port = None;
        g.boot_ms = None;
        g.error = None;
        g.telemetry = AnmTelemetry::default();
        g.logs.push_back("[anm-harness] Runtime descargado. GPU liberada (0 MiB).".into());
    }

    pub async fn load(&self, model: GgufModelInfo, plan: ExecutionPlan) -> Result<RuntimeSnapshot, String> {
        if !self.server_bin.exists() {
            return Err(format!(
                "No se encontró llama-server.exe en {}",
                self.server_bin.display()
            ));
        }
        if !model.supported_by_engine {
            return Err(format!(
                "Arquitectura '{}' no soportada por este motor llama.cpp/ANM. Actualiza el motor o elige un modelo compatible.",
                model.architecture
            ));
        }
        if matches!(model.model_kind, ModelKind::Draft | ModelKind::LoraAdapter) {
            return Err(format!(
                "'{}' es un archivo auxiliar ({}) y no puede ejecutarse como modelo principal de chat.",
                model.file_name, model.adapter_support
            ));
        }
        if model.adapter_support.contains("Incompleto") {
            return Err(format!(
                "Modelo multi-shard incompleto ({}). Descarga las partes faltantes desde la pestaña Descargar antes de cargarlo.",
                model.adapter_support
            ));
        }

        // Unload any previously loaded model cleanly first
        self.unload().await;

        let port = free_local_port();
        let api_key = random_key();
        let started = Instant::now();

        let mut cmd = Command::new(&self.server_bin);
        cmd.kill_on_drop(true);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.arg("-m")
            .arg(&model.path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--api-key")
            .arg(&api_key)
            .arg("--jinja")
            .arg("--reasoning-format")
            .arg("auto")
            .arg("--no-slots");

        // Ensure sibling llama.dll / CUDA DLLs resolve reliably regardless of launcher cwd
        if let Some(bin_dir) = self.server_bin.parent() {
            let cur_path = std::env::var("PATH").unwrap_or_default();
            let sep = if cfg!(windows) { ";" } else { ":" };
            cmd.env("PATH", format!("{}{sep}{cur_path}", bin_dir.display()));
        }

        // Clear any inherited ANM / MoE-cache env vars from the user's shell so only the planned config applies.
        for (k, _) in std::env::vars() {
            if k.starts_with("ANM_") || k.starts_with("LLAMA_MOE_CACHE") {
                cmd.env_remove(&k);
            }
        }

        for arg in &plan.cli_args_preview {
            cmd.arg(arg);
        }
        for (k, v) in &plan.env_vars {
            cmd.env(k, v);
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Error iniciando llama-server: {e}"))?;

        #[cfg(windows)]
        let (job, job_warn) = match child
            .raw_handle()
            .ok_or_else(|| "raw_handle() no disponible tras spawn".to_string())
            .and_then(win_job::KillOnCloseJob::attach_raw_handle)
        {
            Ok(j) => (Some(j), None),
            Err(e) => (None, Some(e)),
        };

        let stderr = child.stderr.take();
        {
            let mut g = self.inner.write().await;
            g.phase = RuntimePhase::Starting;
            g.child = Some(child);
            #[cfg(windows)]
            {
                g.job = job;
            }
            g.active_model = Some(model.clone());
            g.active_plan = Some(plan.clone());
            g.internal_port = Some(port);
            g.internal_api_key = api_key.clone();
            g.error = None;
            g.logs.clear();
            g.logs.push_back(format!(
                "[anm-harness] Cargando {} con {} (puerto interno {port})",
                model.file_name, plan.strategy_name
            ));
            #[cfg(windows)]
            if let Some(w) = job_warn {
                g.logs.push_back(format!("[anm-harness] Aviso Win32 Job Object: {w}"));
            }
        }

        // Background stderr reader for live ANM telemetry
        if let Some(err_stream) = stderr {
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(err_stream).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let mut g = inner.write().await;
                    if line.contains("[ANM-v11 SpecGate]") || line.contains("[ANM-SpecGate]") {
                        g.telemetry.specgate_line = Some(line.clone());
                    } else if line.contains("[ANM-v9 Cold-Skip]") || line.contains("[ANM-v10") || line.contains("[ANM-SurgicalGate]") {
                        g.telemetry.coldskip_line = Some(line.clone());
                    } else if line.contains("[ANM-v13 HotSet]") {
                        g.telemetry.hotset_line = Some(line.clone());
                    } else if line.contains("[ANM-ColdShadow]") {
                        g.telemetry.shadow_line = Some(line.clone());
                    } else if line.contains("[ANM-PageKV]") {
                        g.telemetry.pagekv_line = Some(line.clone());
                    } else if line.contains("[ANM-Profile]") || line.contains("[ANM-Timing]") {
                        g.telemetry.profile_line = Some(line.clone());
                    } else if line.contains("[ANM-Progress]") {
                        g.telemetry.progress_line = Some(line.clone());
                    }
                    if g.logs.len() >= 100 {
                        g.logs.pop_front();
                    }
                    g.logs.push_back(line);
                }
            });
        }

        // Poll /health until ready or process exits (max 600s to allow one-time Auto-Q2K ColdShadow build on 30-50 GB NVMe models)
        let health_url = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(600);
        loop {
            if Instant::now() >= deadline {
                self.unload().await;
                let mut g = self.inner.write().await;
                g.phase = RuntimePhase::Error;
                g.error = Some("Tiempo de espera agotado al cargar el modelo (600s).".into());
                return Err("Timeout cargando modelo.".into());
            }

            // Check if child crashed early
            {
                let mut g = self.inner.write().await;
                if let Some(child) = g.child.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        g.phase = RuntimePhase::Error;
                        g.child = None;
                        #[cfg(windows)]
                        {
                            g.job = None;
                        }
                        let snapshot_logs: Vec<String> = g.logs.iter().cloned().collect();
                        let msg = classify_server_crash(&snapshot_logs, &status.to_string());
                        g.error = Some(msg.clone());
                        return Err(msg);
                    }
                } else {
                    return Err("Carga cancelada por el usuario.".into());
                }
            }

            if let Ok(resp) = self
                .client
                .get(&health_url)
                .header("Authorization", format!("Bearer {api_key}"))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let boot_ms = started.elapsed().as_millis() as u64;
                    let mut g = self.inner.write().await;
                    g.phase = RuntimePhase::Ready;
                    g.boot_ms = Some(boot_ms);
                    g.logs.push_back(format!("[anm-harness] Motor listo en {boot_ms} ms."));
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(350)).await;
        }

        Ok(self.snapshot().await)
    }

    pub async fn proxy_chat_completion(
        &self,
        body: serde_json::Value,
    ) -> Result<reqwest::Response, String> {
        let (port, api_key) = {
            let g = self.inner.read().await;
            if g.phase != RuntimePhase::Ready {
                return Err("Ningún modelo está cargado actualmente. Carga un modelo desde la biblioteca.".into());
            }
            (
                g.internal_port.ok_or_else(|| "Puerto interno no disponible.".to_string())?,
                g.internal_api_key.clone(),
            )
        };

        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        self.client
            .post(&url)
            .header("Authorization", format!("Bearer {api_key}"))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Error enviando solicitud al motor llama-server: {e}"))
    }

    pub async fn record_measured_tps(&self, decode_tps: Option<f64>, prompt_tps: Option<f64>) {
        let mut g = self.inner.write().await;
        if decode_tps.is_some() {
            g.telemetry.last_decode_tps = decode_tps;
        }
        if prompt_tps.is_some() {
            g.telemetry.last_prompt_tps = prompt_tps;
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn win32_job_kills_child_immediately_on_drop() {
        let mut cmd = Command::new("ping");
        cmd.args(["-n", "30", "127.0.0.1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().expect("spawn ping sleeper");
        let handle = child.raw_handle().expect("child raw handle");
        let job = win_job::KillOnCloseJob::attach_raw_handle(handle).expect("attach Win32 job");

        // Confirm the ~29s sleeper stays alive while the Job Object handle is open.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(child.try_wait().unwrap().is_none(), "child should still be running");

        // Dropping the Job Object triggers the exact Windows kernel path (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
        // which terminates job members with exit code 0) that runs on parent exit, crash, or force-kill.
        let drop_at = Instant::now();
        drop(job);

        tokio::time::timeout(Duration::from_secs(2), child.wait())
            .await
            .expect("Windows kernel should terminate child immediately when job handle closes")
            .expect("wait on terminated child");
        assert!(
            drop_at.elapsed() < Duration::from_secs(2),
            "29s sleeper should have been killed immediately on job close"
        );
    }

    #[test]
    fn crash_classifier_extracts_actionable_root_causes() {
        let arch_logs = vec![
            "llama_model_load: error loading model: unknown model architecture: 'future_x99'".to_string(),
        ];
        assert!(classify_server_crash(&arch_logs, "exit code: 1").contains("Arquitectura no soportada"));

        let oom_logs = vec!["ggml_cuda_op_mul_mat: cudaMalloc failed: out of memory".to_string()];
        assert!(classify_server_crash(&oom_logs, "exit code: 1").contains("OOM"));

        let missing_logs = vec!["llama_model_load: error loading model: missing tensor 'blk.0.attn_q.weight'".to_string()];
        assert!(classify_server_crash(&missing_logs, "exit code: 1").contains("Faltan tensores"));
    }
}
