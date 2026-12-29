//! Hardened Axum HTTP API + OpenAI-compatible `/v1/*` proxy + DeepSeek-Harness-style Desktop API.
//!
//! Security guarantees (matching Phase 14 hardening):
//! - Localhost-only binding (`127.0.0.1`), strict `Host` check against DNS rebinding.
//! - Zero `Access-Control-Allow-Origin: *`, rejects `Sec-Fetch-Site: cross-site` and cross-origin requests.
//! - `/api/*` requires per-launch `X-ANM-Token` verified in constant time.
//! - `/v1/*` requires persistent Bearer key (`%LOCALAPPDATA%/anm/api_key`).

use crate::agent::{
    load_provider_config, run_agent_turn, run_agent_turn_stream, save_provider_config,
    AgentTurnOptions, ProviderConfig, ThinkingMode, ToolsMode,
};
use crate::gguf::{scan_models_dir, GgufModelInfo};
use crate::hardware::{probe_hardware, HardwareProfile};
use crate::hf::{DownloadJob, HfManager};
use crate::planner::{build_execution_plan_with_models, ExecutionPlan, FidelityMode};
use crate::plugins::{
    create_custom_plugin, delete_custom_plugin, execute_tool, list_plugins, set_plugin_enabled,
    CreatePluginRequest, PluginDescriptor, ToolExecutionResult,
};
use crate::profiles::{
    load_benchmark_evidence, load_profiles, save_profiles, BenchmarkEvidence, ProfileStore,
    SavedModelProfile,
};
use crate::runtime::{RuntimeManager, RuntimeSnapshot};
use crate::sessions::{
    append_step, create_session, delete_session, fork_session, list_sessions, load_session, now_ms,
    SessionDetail, SessionMeta, StepKind, TrajectoryStep,
};
use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{stream, TryStreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct AppState {
    pub repo_root: PathBuf,
    pub models_dir: PathBuf,
    pub ui_dist_dir: PathBuf,
    pub session_token: String,
    pub v1_api_key: String,
    pub listen_port: u16,
    pub is_desktop: bool,
    pub hf: HfManager,
    pub runtime: RuntimeManager,
    pub profiles: Arc<RwLock<ProfileStore>>,
    pub provider: Arc<RwLock<ProviderConfig>>,
    pub cached_hw: Arc<RwLock<HardwareProfile>>,
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn host_is_local(host: &str, port: u16) -> bool {
    let lower = host.trim().to_ascii_lowercase();
    lower == format!("127.0.0.1:{port}")
        || lower == format!("localhost:{port}")
        || lower == "127.0.0.1"
        || lower == "localhost"
}

fn origin_is_local(origin: &str, port: u16) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    lower == format!("http://127.0.0.1:{port}")
        || lower == format!("http://localhost:{port}")
        || lower == "http://127.0.0.1:5173"
        || lower == "http://localhost:5173"
}

async fn security_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();
    if let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) {
        if !host_is_local(host, state.listen_port) {
            return (StatusCode::FORBIDDEN, "Host header rejected (DNS rebinding guard)").into_response();
        }
    }
    if let Some(sfs) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok()) {
        if sfs.eq_ignore_ascii_case("cross-site") {
            return (StatusCode::FORBIDDEN, "Cross-site request blocked").into_response();
        }
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        if origin == "null" || !origin_is_local(origin, state.listen_port) {
            return (StatusCode::FORBIDDEN, "Origin rejected").into_response();
        }
    }

    let path = req.uri().path();
    if path.starts_with("/api/") {
        let provided = headers
            .get("x-anm-token")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !ct_eq(provided.as_bytes(), state.session_token.as_bytes()) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "Falta X-ANM-Token de sesión válido."})),
            )
                .into_response();
        }
    } else if path.starts_with("/v1/") {
        let auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let bearer = auth.strip_prefix("Bearer ").unwrap_or("");
        let token_hdr = headers
            .get("x-anm-token")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let valid_v1 = ct_eq(bearer.as_bytes(), state.v1_api_key.as_bytes());
        let valid_session = ct_eq(token_hdr.as_bytes(), state.session_token.as_bytes());
        if !valid_v1 && !valid_session {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "Invalid Bearer API key for /v1 endpoint."})),
            )
                .into_response();
        }
    }

    next.run(req).await
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        // Studio SPA + static assets
        .route("/", get(serve_index))
        .route("/assets/{*file}", get(serve_asset))
        // Bootstrap, Hardware, Local GGUF Models, Adaptive Planner, Benchmarks
        .route("/api/bootstrap", get(api_bootstrap))
        .route("/api/hardware", get(api_hardware))
        .route("/api/models", get(api_models))
        .route("/api/models/plan", post(api_model_plan))
        .route("/api/profiles", get(api_get_profiles).post(api_save_profile))
        .route("/api/provider", get(api_get_provider).post(api_save_provider))
        .route("/api/benchmarks", get(api_benchmarks))
        // Sessions, Trajectory Inspector, Forking & Autonomous Agent Loop
        .route("/api/sessions", get(api_list_sessions).post(api_create_session))
        .route("/api/sessions/{id}", get(api_get_session).delete(api_delete_session))
        .route("/api/sessions/{id}/fork", post(api_fork_session))
        .route("/api/sessions/{id}/run", post(api_run_agent))
        .route("/api/sessions/{id}/stream", post(api_stream_agent))
        // Modular Plugins ("Everything is a Plugin") & Creator Mode + Direct Tool Test
        .route("/api/plugins", get(api_list_plugins))
        .route("/api/plugins/toggle", post(api_toggle_plugin))
        .route("/api/plugins/create", post(api_create_plugin))
        .route("/api/plugins/{id}", delete(api_delete_plugin))
        .route("/api/tools/run", post(api_run_tool_direct))
        // Hugging Face Hub
        .route("/api/hf/search", get(api_hf_search))
        .route("/api/hf/files", get(api_hf_files))
        .route("/api/hf/probe", get(api_hf_probe))
        .route("/api/hf/downloads", get(api_hf_downloads))
        .route("/api/hf/download", post(api_hf_start_download))
        .route("/api/hf/cancel", post(api_hf_cancel_download))
        .route("/api/hf/clear", post(api_hf_clear_downloads))
        // Managed Local ANM-v11 Runtime
        .route("/api/runtime/status", get(api_runtime_status))
        .route("/api/runtime/load", post(api_runtime_load))
        .route("/api/runtime/unload", post(api_runtime_unload))
        // OpenAI-compatible external API
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .layer(middleware::from_fn_with_state(state.clone(), security_middleware))
        .with_state(state)
}

async fn serve_index(State(state): State<AppState>) -> Response {
    let idx = state.ui_dist_dir.join("index.html");
    match tokio::fs::read_to_string(&idx).await {
        Ok(html) => {
            let desktop_flag = if state.is_desktop { "1" } else { "0" };
            let meta_tag = format!(
                "<meta name=\"anm-session-token\" content=\"{}\" />\n  <meta name=\"anm-desktop\" content=\"{desktop_flag}\" />",
                state.session_token
            );
            let injected = if html.contains("</head>") {
                html.replacen("</head>", &format!("  {meta_tag}\n</head>"), 1)
            } else {
                format!("{meta_tag}{html}")
            };
            let mut resp = Html(injected).into_response();
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-store, max-age=0"),
            );
            resp
        }
        Err(_) => (
            StatusCode::OK,
            Html(format!(
                "<!doctype html><html><body style='font-family:system-ui;padding:40px;max-width:680px;margin:auto'>\
                <h1>ANM Harness API activa</h1>\
                <p>Compila <code>harness/ui</code> con <code>npm run build</code> (puerto {}). </p>\
                </body></html>",
                state.listen_port
            )),
        )
            .into_response(),
    }
}

async fn serve_asset(
    State(state): State<AppState>,
    AxumPath(file): AxumPath<String>,
) -> Response {
    if file.contains("..") || file.contains('\\') || file.starts_with('/') {
        return (StatusCode::BAD_REQUEST, "Invalid asset path").into_response();
    }
    let path = state.ui_dist_dir.join("assets").join(&file);
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mime = match Path::new(&file).extension().and_then(|e| e.to_str()) {
                Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
                Some("css") => "text/css; charset=utf-8",
                Some("svg") => "image/svg+xml",
                Some("png") => "image/png",
                Some("woff2") => "font/woff2",
                Some("json") => "application/json",
                _ => "application/octet-stream",
            };
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "Asset not found").into_response(),
    }
}

#[derive(Serialize)]
struct BootstrapPayload {
    hardware: HardwareProfile,
    models: Vec<GgufModelInfo>,
    runtime: RuntimeSnapshot,
    profiles: ProfileStore,
    provider: ProviderConfig,
    plugins: Vec<PluginDescriptor>,
    sessions: Vec<SessionMeta>,
    benchmarks: BenchmarkEvidence,
    openai_endpoint: String,
    v1_api_key_preview: String,
    v1_api_key: String,
    models_dir: String,
    default_workspace: String,
}

async fn api_bootstrap(State(state): State<AppState>) -> Json<BootstrapPayload> {
    let hw = probe_hardware(&state.models_dir);
    *state.cached_hw.write().await = hw.clone();
    let models = scan_models_dir(&state.models_dir);
    let runtime = state.runtime.snapshot().await;
    let profiles = state.profiles.read().await.clone();
    let provider = state.provider.read().await.clone();
    let plugins = list_plugins();
    let mut sessions = list_sessions();
    if sessions.is_empty() {
        if let Ok(first) = create_session(
            Some("Sesión inicial".into()),
            state.repo_root.to_string_lossy().into_owned(),
            None,
        ) {
            sessions.push(first.meta);
        }
    }
    let benchmarks = load_benchmark_evidence(&state.repo_root);
    let preview = if state.v1_api_key.len() > 12 {
        format!(
            "{}...{}",
            &state.v1_api_key[..8],
            &state.v1_api_key[state.v1_api_key.len() - 4..]
        )
    } else {
        "anm_***".to_string()
    };

    Json(BootstrapPayload {
        hardware: hw,
        models,
        runtime,
        profiles,
        provider,
        plugins,
        sessions,
        benchmarks,
        openai_endpoint: format!("http://127.0.0.1:{}/v1", state.listen_port),
        v1_api_key_preview: preview,
        v1_api_key: state.v1_api_key.clone(),
        models_dir: state.models_dir.to_string_lossy().into_owned(),
        default_workspace: state.repo_root.to_string_lossy().into_owned(),
    })
}

async fn api_hardware(State(state): State<AppState>) -> Json<HardwareProfile> {
    let hw = probe_hardware(&state.models_dir);
    *state.cached_hw.write().await = hw.clone();
    Json(hw)
}

async fn api_models(State(state): State<AppState>) -> Json<Vec<GgufModelInfo>> {
    Json(scan_models_dir(&state.models_dir))
}

#[derive(Deserialize)]
struct PlanRequest {
    model_id: String,
    #[serde(default)]
    mode: FidelityMode,
    ctx_size: Option<u32>,
}

async fn api_model_plan(
    State(state): State<AppState>,
    Json(req): Json<PlanRequest>,
) -> Result<Json<ExecutionPlan>, (StatusCode, Json<Value>)> {
    let models = scan_models_dir(&state.models_dir);
    let model = models
        .iter()
        .find(|m| m.id == req.model_id)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("Modelo '{}' no encontrado.", req.model_id)})),
            )
        })?;
    let hw = state.cached_hw.read().await.clone();
    Ok(Json(build_execution_plan_with_models(
        &model,
        &hw,
        req.mode,
        req.ctx_size,
        &models,
        None,
    )))
}

async fn api_get_profiles(State(state): State<AppState>) -> Json<ProfileStore> {
    Json(state.profiles.read().await.clone())
}

#[derive(Deserialize)]
struct SaveProfileReq {
    model_id: String,
    preferred_mode: FidelityMode,
    preferred_ctx: u32,
    last_measured_tps: Option<f64>,
}

async fn api_save_profile(
    State(state): State<AppState>,
    Json(req): Json<SaveProfileReq>,
) -> Result<Json<SavedModelProfile>, (StatusCode, Json<Value>)> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let prof = SavedModelProfile {
        model_id: req.model_id.clone(),
        preferred_mode: req.preferred_mode,
        preferred_ctx: req.preferred_ctx,
        last_measured_tps: req.last_measured_tps,
        updated_at_unix: now,
    };
    let mut store = state.profiles.write().await;
    store.profiles.insert(req.model_id, prof.clone());
    save_profiles(&store).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("No se pudo guardar perfil: {e}")})),
        )
    })?;
    Ok(Json(prof))
}

async fn api_get_provider(State(state): State<AppState>) -> Json<ProviderConfig> {
    Json(state.provider.read().await.clone())
}

async fn api_save_provider(
    State(state): State<AppState>,
    Json(cfg): Json<ProviderConfig>,
) -> Result<Json<ProviderConfig>, (StatusCode, Json<Value>)> {
    save_provider_config(&cfg)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))))?;
    *state.provider.write().await = cfg.clone();
    Ok(Json(cfg))
}

// --- Sessions & Trajectories ---

async fn api_list_sessions() -> Json<Vec<SessionMeta>> {
    Json(list_sessions())
}

#[derive(Deserialize)]
struct CreateSessionReq {
    title: Option<String>,
    workspace_dir: Option<String>,
}

async fn api_create_session(
    State(state): State<AppState>,
    Json(req): Json<CreateSessionReq>,
) -> Result<Json<SessionDetail>, (StatusCode, Json<Value>)> {
    let ws = req
        .workspace_dir
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| state.repo_root.to_string_lossy().into_owned());
    create_session(req.title, ws, None)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

async fn api_get_session(
    AxumPath(id): AxumPath<String>,
) -> Result<Json<SessionDetail>, (StatusCode, Json<Value>)> {
    load_session(&id)
        .map(Json)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(json!({"error": e}))))
}

async fn api_delete_session(
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    delete_session(&id)
        .map(|_| Json(json!({"ok": true})))
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

#[derive(Deserialize)]
struct ForkReq {
    up_to_seq: Option<u64>,
}

async fn api_fork_session(
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ForkReq>,
) -> Result<Json<SessionDetail>, (StatusCode, Json<Value>)> {
    fork_session(&id, req.up_to_seq)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

#[derive(Deserialize)]
struct RunAgentReq {
    prompt: String,
    #[serde(default = "default_temp")]
    temperature: f64,
    #[serde(default = "default_max_tok")]
    max_tokens: u32,
    #[serde(default)]
    thinking_mode: ThinkingMode,
    #[serde(default)]
    tools_mode: ToolsMode,
}

fn default_temp() -> f64 {
    0.2
}
fn default_max_tok() -> u32 {
    4096
}

async fn api_run_agent(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<RunAgentReq>,
) -> Result<Json<SessionDetail>, (StatusCode, Json<Value>)> {
    let provider = state.provider.read().await.clone();
    let opts = AgentTurnOptions {
        thinking_mode: req.thinking_mode,
        tools_mode: req.tools_mode,
    };
    run_agent_turn(
        &id,
        &req.prompt,
        req.temperature,
        req.max_tokens,
        opts,
        &provider,
        &state.runtime,
        &state.models_dir,
        &state.hf,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

async fn api_stream_agent(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<RunAgentReq>,
) -> Response {
    let provider = state.provider.read().await.clone();
    let runtime = state.runtime.clone();
    let models_dir = state.models_dir.clone();
    let hf = state.hf.clone();
    let opts = AgentTurnOptions {
        thinking_mode: req.thinking_mode,
        tools_mode: req.tools_mode,
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    tokio::spawn(async move {
        run_agent_turn_stream(
            id,
            req.prompt,
            req.temperature,
            req.max_tokens,
            opts,
            provider,
            runtime,
            models_dir,
            hf,
            tx,
        )
        .await;
    });

    let body_stream = stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|chunk| (Ok::<_, std::io::Error>(chunk), rx))
    });
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    (StatusCode::OK, headers, Body::from_stream(body_stream)).into_response()
}

// --- Modular Plugins & Creator Mode ---

async fn api_list_plugins() -> Json<Vec<PluginDescriptor>> {
    Json(list_plugins())
}

#[derive(Deserialize)]
struct TogglePluginReq {
    plugin_id: String,
    enabled: bool,
}

async fn api_toggle_plugin(
    Json(req): Json<TogglePluginReq>,
) -> Result<Json<Vec<PluginDescriptor>>, (StatusCode, Json<Value>)> {
    set_plugin_enabled(&req.plugin_id, req.enabled)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

async fn api_create_plugin(
    Json(req): Json<CreatePluginRequest>,
) -> Result<Json<PluginDescriptor>, (StatusCode, Json<Value>)> {
    create_custom_plugin(req)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

async fn api_delete_plugin(
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Vec<PluginDescriptor>>, (StatusCode, Json<Value>)> {
    delete_custom_plugin(&id)
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

#[derive(Deserialize)]
struct DirectToolReq {
    tool_name: String,
    #[serde(default)]
    args: Value,
    session_id: Option<String>,
    workspace_dir: Option<String>,
}

async fn api_run_tool_direct(
    State(state): State<AppState>,
    Json(req): Json<DirectToolReq>,
) -> Json<ToolExecutionResult> {
    let ws = req
        .workspace_dir
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| state.repo_root.clone());

    let res = execute_tool(&req.tool_name, &req.args, &ws, &state.models_dir, &state.hf).await;
    if let Some(sid) = req.session_id {
        let _ = append_step(
            &sid,
            TrajectoryStep {
                seq: 0,
                timestamp_ms: now_ms(),
                kind: StepKind::ToolCall,
                title: format!("Ejecución directa: {}", req.tool_name),
                content: serde_json::to_string_pretty(&req.args).unwrap_or_default(),
                tool_name: Some(req.tool_name.clone()),
                duration_ms: None,
                tokens: None,
                decode_tps: None,
                payload: Some(req.args),
            },
        );
        let _ = append_step(
            &sid,
            TrajectoryStep {
                seq: 0,
                timestamp_ms: now_ms(),
                kind: StepKind::ToolResult,
                title: if res.ok {
                    format!("Salida de {}", req.tool_name)
                } else {
                    format!("Error en {}", req.tool_name)
                },
                content: res.output.clone(),
                tool_name: Some(req.tool_name.clone()),
                duration_ms: Some(res.duration_ms),
                tokens: None,
                decode_tps: None,
                payload: Some(json!({"ok": res.ok})),
            },
        );
    }
    Json(res)
}

// --- Hugging Face Hub ---

#[derive(Deserialize)]
struct HfSearchQuery {
    #[serde(default)]
    q: String,
    limit: Option<usize>,
}

async fn api_hf_search(
    State(state): State<AppState>,
    Query(q): Query<HfSearchQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let hits = state
        .hf
        .search_gguf_repos(&q.q, q.limit.unwrap_or(15))
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))))?;
    Ok(Json(json!({"repos": hits})))
}

#[derive(Deserialize)]
struct HfFilesQuery {
    repo: String,
}

async fn api_hf_files(
    State(state): State<AppState>,
    Query(q): Query<HfFilesQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let hw = state.cached_hw.read().await.clone();
    let files = state
        .hf
        .list_repo_gguf_files(&q.repo, &hw)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))))?;
    Ok(Json(json!({"files": files})))
}

#[derive(Deserialize)]
struct HfProbeQuery {
    repo: String,
    file: String,
    #[serde(default)]
    size: u64,
}

async fn api_hf_probe(
    State(state): State<AppState>,
    Query(q): Query<HfProbeQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let hw = state.cached_hw.read().await.clone();
    let (probe, fit) = state
        .hf
        .probe_remote_gguf(&q.repo, &q.file, q.size, &hw)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))))?;
    Ok(Json(json!({ "probe": probe, "fit": fit })))
}

async fn api_hf_downloads(State(state): State<AppState>) -> Json<Vec<DownloadJob>> {
    Json(state.hf.list_downloads().await)
}

#[derive(Deserialize)]
struct StartDownloadReq {
    repo_id: String,
    file_path: String,
    #[serde(default)]
    shard_paths: Option<Vec<String>>,
    #[serde(default)]
    total_bytes: Option<u64>,
}

async fn api_hf_start_download(
    State(state): State<AppState>,
    Json(req): Json<StartDownloadReq>,
) -> Result<Json<DownloadJob>, (StatusCode, Json<Value>)> {
    state
        .hf
        .start_download(req.repo_id, req.file_path, req.shard_paths, req.total_bytes)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))))
}

#[derive(Deserialize)]
struct CancelDownloadReq {
    job_id: String,
}

async fn api_hf_cancel_download(
    State(state): State<AppState>,
    Json(req): Json<CancelDownloadReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    state
        .hf
        .cancel_download(&req.job_id)
        .await
        .map(|_| Json(json!({"ok": true})))
        .map_err(|e| (StatusCode::NOT_FOUND, Json(json!({"error": e}))))
}

async fn api_hf_clear_downloads(State(state): State<AppState>) -> Json<Vec<DownloadJob>> {
    Json(state.hf.clear_finished_downloads().await)
}

// --- Managed Local ANM Runtime ---

async fn api_runtime_status(State(state): State<AppState>) -> Json<RuntimeSnapshot> {
    Json(state.runtime.snapshot().await)
}

#[derive(Deserialize)]
struct LoadModelReq {
    model_id: String,
    #[serde(default)]
    mode: FidelityMode,
    ctx_size: Option<u32>,
}

async fn api_runtime_load(
    State(state): State<AppState>,
    Json(req): Json<LoadModelReq>,
) -> Result<Json<RuntimeSnapshot>, (StatusCode, Json<Value>)> {
    let models = scan_models_dir(&state.models_dir);
    let model = models
        .iter()
        .find(|m| m.id == req.model_id)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("Modelo '{}' no encontrado.", req.model_id)})),
            )
        })?;
    let hw = probe_hardware(&state.models_dir);
    *state.cached_hw.write().await = hw.clone();
    let plan = build_execution_plan_with_models(&model, &hw, req.mode, req.ctx_size, &models, None);

    let snap = state
        .runtime
        .load(model, plan.clone())
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))))?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut store = state.profiles.write().await;
    store.profiles.insert(
        req.model_id.clone(),
        SavedModelProfile {
            model_id: req.model_id,
            preferred_mode: plan.fidelity_mode,
            preferred_ctx: plan.ctx_size,
            last_measured_tps: None,
            updated_at_unix: now,
        },
    );
    let _ = save_profiles(&store);

    Ok(Json(snap))
}

async fn api_runtime_unload(State(state): State<AppState>) -> Json<RuntimeSnapshot> {
    state.runtime.unload().await;
    Json(state.runtime.snapshot().await)
}

async fn api_benchmarks(State(state): State<AppState>) -> Json<BenchmarkEvidence> {
    Json(load_benchmark_evidence(&state.repo_root))
}

// --- OpenAI /v1 ---

async fn v1_models(State(state): State<AppState>) -> Json<Value> {
    let snap = state.runtime.snapshot().await;
    let mut data = Vec::new();
    if let Some(m) = snap.active_model {
        data.push(json!({
            "id": m.id,
            "object": "model",
            "owned_by": "anm-harness",
            "architecture": m.architecture,
            "quant": m.quant_label
        }));
    }
    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn v1_chat_completions(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Response {
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    match state.runtime.proxy_chat_completion(body).await {
        Ok(upstream) => {
            let status = StatusCode::from_u16(upstream.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            if is_stream {
                let stream = upstream
                    .bytes_stream()
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e));
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream; charset=utf-8"),
                );
                headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                (status, headers, Body::from_stream(stream)).into_response()
            } else {
                match upstream.json::<Value>().await {
                    Ok(v) => {
                        if let Some(tps) = v
                            .get("timings")
                            .and_then(|t| t.get("predicted_per_second"))
                            .and_then(Value::as_f64)
                        {
                            let ptps = v
                                .get("timings")
                                .and_then(|t| t.get("prompt_per_second"))
                                .and_then(Value::as_f64);
                            state.runtime.record_measured_tps(Some(tps), ptps).await;
                        }
                        (status, Json(v)).into_response()
                    }
                    Err(e) => (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({"error": format!("Respuesta inválida del motor: {e}")})),
                    )
                        .into_response(),
                }
            }
        }
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": e}))).into_response(),
    }
}

pub fn make_app_state(repo_root: PathBuf, listen_port: u16) -> AppState {
    let models_dir = repo_root.join("models");
    let ui_dist_dir = repo_root.join("harness").join("ui").join("dist");
    let mut tok_bytes = [0u8; 24];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut tok_bytes);
    let session_token = hex::encode(tok_bytes);
    let v1_api_key = crate::profiles::load_or_create_v1_api_key();
    let hw = probe_hardware(&models_dir);
    let profiles = load_profiles();
    let provider = load_provider_config();

    AppState {
        repo_root: repo_root.clone(),
        models_dir: models_dir.clone(),
        ui_dist_dir,
        session_token,
        v1_api_key,
        listen_port,
        is_desktop: false,
        hf: HfManager::new(models_dir),
        runtime: RuntimeManager::new(&repo_root),
        profiles: Arc::new(RwLock::new(profiles)),
        provider: Arc::new(RwLock::new(provider)),
        cached_hw: Arc::new(RwLock::new(hw)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_origin_guards_block_external_and_null() {
        assert!(host_is_local("127.0.0.1:7860", 7860));
        assert!(host_is_local("localhost:7860", 7860));
        assert!(!host_is_local("evil.attacker.com:7860", 7860));
        assert!(origin_is_local("http://127.0.0.1:7860", 7860));
        assert!(!origin_is_local("null", 7860));
        assert!(!origin_is_local("https://evil.com", 7860));
        assert!(ct_eq(b"secret123", b"secret123"));
        assert!(!ct_eq(b"secret123", b"secret124"));
    }
}
