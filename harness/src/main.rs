//! ANM Universal Harness CLI & Web Server (`anm-cli.exe`).

use anm_harness::detect_repo_root;
use anm_harness::gguf::{scan_models_dir, GgufModelInfo, ModelKind};
use anm_harness::hardware::probe_hardware;
use anm_harness::hf::HfManager;
use anm_harness::planner::{build_execution_plan_with_models, FidelityMode};
use anm_harness::runtime::RuntimeManager;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{StreamExt, TryStreamExt};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn parse_mode(s: &str) -> FidelityMode {
    match s.to_ascii_lowercase().as_str() {
        "precision" => FidelityMode::Precision,
        "fast" => FidelityMode::Fast,
        "turbo" => FidelityMode::Turbo,
        _ => FidelityMode::Balanced,
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn find_model<'a>(models: &'a [GgufModelInfo], query: Option<&str>) -> Option<&'a GgufModelInfo> {
    let mains: Vec<&GgufModelInfo> = models
        .iter()
        .filter(|m| !matches!(m.model_kind, ModelKind::Draft | ModelKind::LoraAdapter))
        .collect();
    if let Some(q) = query {
        let ql = q.to_ascii_lowercase();
        mains
            .iter()
            .copied()
            .find(|m| m.id == q || m.file_name.to_ascii_lowercase().contains(&ql))
            .or_else(|| {
                models
                    .iter()
                    .find(|m| m.id == q || m.file_name.to_ascii_lowercase().contains(&ql))
            })
    } else {
        mains.into_iter().next()
    }
}

fn find_draft<'a>(models: &'a [GgufModelInfo], query: &str) -> Option<&'a GgufModelInfo> {
    let ql = query.to_ascii_lowercase();
    models
        .iter()
        .find(|m| m.path.eq_ignore_ascii_case(query) || m.file_name.to_ascii_lowercase().contains(&ql))
}

async fn stream_turn(
    runtime: &RuntimeManager,
    messages: &[Value],
    temp: f64,
    repeat_penalty: f64,
    dry_anti_loop: bool,
    max_tokens: u32,
    think: bool,
    disable_thinking_kwarg: bool,
) -> Result<String, String> {
    let mut body = json!({
        "messages": messages,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": temp,
        "repeat_penalty": repeat_penalty,
        "timings_per_token": false
    });
    if dry_anti_loop {
        body["top_p"] = json!(0.95);
        body["top_k"] = json!(20);
        body["presence_penalty"] = json!(0.0);
        body["dry_multiplier"] = json!(0.8);
        body["dry_base"] = json!(1.75);
        body["dry_allowed_length"] = json!(3);
    }
    if think {
        body["chat_template_kwargs"] = json!({"reasoning_effort": "low"});
    } else if disable_thinking_kwarg {
        body["chat_template_kwargs"] = json!({"enable_thinking": false});
    }

    let t0 = Instant::now();
    let resp = runtime.proxy_chat_completion(body).await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {status}: {txt}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut answer = String::new();
    let mut in_reasoning = false;
    let mut last_timings: Option<Value> = None;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("Error de stream: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(t) = v.get("timings") {
                last_timings = Some(t.clone());
            }
            if let Some(delta) = v
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                if let Some(rc) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                    if !rc.is_empty() {
                        if !in_reasoning {
                            print!("\x1b[90m[pensando] ");
                            in_reasoning = true;
                        }
                        print!("{rc}");
                        let _ = io::stdout().flush();
                    }
                }
                if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                    if !c.is_empty() {
                        if in_reasoning {
                            println!("\x1b[0m\n");
                            in_reasoning = false;
                        }
                        print!("{c}");
                        let _ = io::stdout().flush();
                        answer.push_str(c);
                    }
                }
            }
        }
    }
    if in_reasoning {
        print!("\x1b[0m");
    }
    println!();

    let wall_s = t0.elapsed().as_secs_f64();
    if let Some(tm) = last_timings {
        let dec = tm.get("predicted_per_second").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let pp = tm.get("prompt_per_second").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let n = tm.get("predicted_n").and_then(|x| x.as_u64()).unwrap_or(0);
        let draft_str = match (
            tm.get("draft_n_accepted").and_then(|x| x.as_u64()),
            tm.get("draft_n").and_then(|x| x.as_u64()),
        ) {
            (Some(acc), Some(gen)) if gen > 0 => {
                let pct = (acc as f64 / gen as f64) * 100.0;
                format!(" · draft {acc}/{gen} ({pct:.0}%)")
            }
            _ => String::new(),
        };
        println!(
            "\x1b[90m[{dec:.1} tok/s · pp {pp:.0} tok/s · {n} tok · {wall_s:.2}s{draft_str}]\x1b[0m"
        );
    } else {
        println!("\x1b[90m[{wall_s:.2}s]\x1b[0m");
    }
    Ok(answer)
}

fn run_chat(args: &[String], repo_root: std::path::PathBuf, models_dir: std::path::PathBuf) {
    let query = args.get(2).filter(|a| !a.starts_with("--")).map(String::as_str);
    let mode = arg_val(args, "--mode")
        .map(|m| parse_mode(&m))
        .unwrap_or(FidelityMode::Balanced);
    let ctx = arg_val(args, "--ctx").and_then(|s| s.parse::<u32>().ok());
    let explicit_temp = arg_val(args, "--temp").and_then(|s| s.parse::<f64>().ok());
    let explicit_rp = arg_val(args, "--repeat-penalty").and_then(|s| s.parse::<f64>().ok());
    let max_tokens = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(2048);
    let think = has_flag(args, "--think");
    let draft_query = arg_val(args, "--draft");
    let one_shot = arg_val(args, "--prompt");

    let hw = probe_hardware(&models_dir);
    let models = scan_models_dir(&models_dir);
    let Some(model) = find_model(&models, query).cloned() else {
        eprintln!(
            "Modelo '{}' no encontrado en {}. Usa `anm-cli scan` para listar.",
            query.unwrap_or("(default)"),
            models_dir.display()
        );
        std::process::exit(1);
    };
    let explicit_draft = draft_query.as_deref().and_then(|dq| find_draft(&models, dq));
    if draft_query.is_some() && explicit_draft.is_none() {
        eprintln!("Drafter '{}' no encontrado en {}.", draft_query.unwrap(), models_dir.display());
        std::process::exit(1);
    }

    let mut plan = build_execution_plan_with_models(&model, &hw, mode, ctx, &models, explicit_draft);
    let is_qwen4_dflash = model.architecture.eq_ignore_ascii_case("qwen4exp")
        && plan
            .speculation
            .as_ref()
            .map(|s| s.mode == anm_harness::speculation::SpecMode::Dflash2)
            .unwrap_or(false);
    let default_temp = if is_qwen4_dflash {
        match mode {
            FidelityMode::Fast | FidelityMode::Turbo => 0.0,
            FidelityMode::Precision | FidelityMode::Balanced => 0.2,
        }
    } else {
        0.6
    };
    let temp = explicit_temp.unwrap_or(default_temp);
    let repeat_penalty = explicit_rp.unwrap_or(if is_qwen4_dflash { 1.0 } else { 1.05 });
    let has_repair_lora = plan.cli_args_preview.iter().any(|a| a == "--lora");
    let disable_thinking_kwarg = !model.architecture.to_ascii_lowercase().contains("muse");
    if !think && !plan.cli_args_preview.iter().any(|a| a == "--reasoning-budget") {
        plan.cli_args_preview.push("--reasoning-budget".into());
        plan.cli_args_preview.push("0".into());
    }

    let spec_label = plan
        .speculation
        .as_ref()
        .map(|s| match &s.drafter_path {
            Some(p) => {
                let name = std::path::Path::new(p)
                    .file_name()
                    .and_then(|x| x.to_str())
                    .unwrap_or(p);
                format!("{:?} ({name})", s.mode)
            }
            None => format!("{:?}", s.mode),
        })
        .unwrap_or_else(|| "Off".into());

    println!("==============================================================");
    println!("  ANM CLI Chat — {}", model.file_name);
    println!("  Estrategia  : {}", plan.strategy_name);
    println!(
        "  Especulador : {spec_label}{}",
        if has_repair_lora { " + Repair-LoRA" } else { "" }
    );
    println!(
        "  Contexto    : {} · KV {}/{} · modo {} · temp={temp} rp={repeat_penalty}{}",
        plan.ctx_size,
        plan.cache_type_k,
        plan.cache_type_v,
        if think { "razonamiento (--think)" } else { "directo (rb=0)" },
        if is_qwen4_dflash { " DRY=0.8" } else { "" }
    );
    println!("==============================================================");
    print!("Cargando modelo en GPU...");
    let _ = io::stdout().flush();

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let runtime = RuntimeManager::new(&repo_root);
        let snap = match runtime.load(model.clone(), plan.clone()).await {
            Ok(s) => s,
            Err(e) => {
                println!(" ERROR");
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        println!(
            " listo en {:.2}s ({}).",
            snap.boot_ms.unwrap_or(0) as f64 / 1000.0,
            snap.server_bin
        );

        let mut messages: Vec<Value> = Vec::new();

        if let Some(prompt) = one_shot {
            messages.push(json!({"role": "user", "content": prompt}));
            if let Err(e) = stream_turn(
                &runtime,
                &messages,
                temp,
                repeat_penalty,
                is_qwen4_dflash,
                max_tokens,
                think,
                disable_thinking_kwarg,
            )
            .await
            {
                eprintln!("Error: {e}");
                runtime.unload().await;
                std::process::exit(1);
            }
            runtime.unload().await;
            return;
        }

        println!("Escribe tu mensaje (comandos: /clear, /info, /exit):\n");
        let stdin = io::stdin();
        loop {
            print!("\n> ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) => break, // EOF
                Ok(_) => {}
                Err(e) => {
                    eprintln!("Error leyendo entrada: {e}");
                    break;
                }
            }
            let input = line.trim();
            if input.is_empty() {
                continue;
            }
            match input {
                "/exit" | "/quit" => break,
                "/clear" => {
                    messages.clear();
                    println!("[Historial limpiado]");
                    continue;
                }
                "/info" => {
                    println!(
                        "[Modelo: {} | Estrategia: {} | Spec: {} | Turnos: {}]",
                        model.file_name,
                        plan.strategy_name,
                        spec_label,
                        messages.len() / 2
                    );
                    continue;
                }
                _ => {}
            }

            messages.push(json!({"role": "user", "content": input}));
            match stream_turn(
                &runtime,
                &messages,
                temp,
                repeat_penalty,
                is_qwen4_dflash,
                max_tokens,
                think,
                disable_thinking_kwarg,
            )
            .await
            {
                Ok(reply) => {
                    messages.push(json!({"role": "assistant", "content": reply}));
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    messages.pop();
                }
            }
        }

        println!("\nDescargando modelo y liberando GPU...");
        runtime.unload().await;
    });
}

#[derive(Clone)]
struct ServeState {
    runtime: RuntimeManager,
    model_name: String,
    model_id: String,
    ctx_size: u32,
    port: u16,
    disable_thinking_default: bool,
}

async fn serve_local_guard(State(state): State<ServeState>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    if let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) {
        let lower = host.trim().to_ascii_lowercase();
        let ok = lower == format!("127.0.0.1:{}", state.port)
            || lower == format!("localhost:{}", state.port)
            || lower == "127.0.0.1"
            || lower == "localhost";
        if !ok {
            return (StatusCode::FORBIDDEN, "Host header rejected (DNS rebinding guard)").into_response();
        }
    }
    if let Some(sfs) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok()) {
        if sfs.eq_ignore_ascii_case("cross-site") {
            return (StatusCode::FORBIDDEN, "Cross-site request blocked").into_response();
        }
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let lower = origin.trim().to_ascii_lowercase();
        let ok = lower.starts_with("http://127.0.0.1:")
            || lower.starts_with("http://localhost:")
            || lower == "http://127.0.0.1"
            || lower == "http://localhost";
        if origin == "null" || !ok {
            return (StatusCode::FORBIDDEN, "Origin rejected").into_response();
        }
    }
    next.run(req).await
}

async fn serve_health(State(state): State<ServeState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.model_name,
        "context_length": state.ctx_size
    }))
}

async fn serve_v1_models(State(state): State<ServeState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": state.model_name,
                "object": "model",
                "owned_by": "anm-v14",
                "context_length": state.ctx_size
            },
            {
                "id": state.model_id,
                "object": "model",
                "owned_by": "anm-v14",
                "context_length": state.ctx_size
            }
        ]
    }))
}

async fn serve_v1_chat(State(state): State<ServeState>, Json(mut body): Json<Value>) -> Response {
    if state.disable_thinking_default {
        if let Some(obj) = body.as_object_mut() {
            obj.entry("chat_template_kwargs")
                .or_insert_with(|| json!({"enable_thinking": false}));
        }
    }
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let t0 = Instant::now();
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
                        if let Some(tm) = v.get("timings") {
                            let dec = tm.get("predicted_per_second").and_then(Value::as_f64).unwrap_or(0.0);
                            let pp = tm.get("prompt_per_second").and_then(Value::as_f64).unwrap_or(0.0);
                            let n = tm.get("predicted_n").and_then(Value::as_u64).unwrap_or(0);
                            println!(
                                "[v1] {dec:.1} tok/s · pp {pp:.0} tok/s · {n} tok · {:.2}s",
                                t0.elapsed().as_secs_f64()
                            );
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

fn run_serve(args: &[String], repo_root: std::path::PathBuf, models_dir: std::path::PathBuf) {
    let query = args.get(2).filter(|a| !a.starts_with("--")).map(String::as_str);
    let mode = arg_val(args, "--mode")
        .map(|m| parse_mode(&m))
        .unwrap_or(FidelityMode::Fast);
    let ctx = arg_val(args, "--ctx").and_then(|s| s.parse::<u32>().ok());
    let port: u16 = arg_val(args, "--port")
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);
    let think = has_flag(args, "--think");
    let draft_query = arg_val(args, "--draft");

    let hw = probe_hardware(&models_dir);
    let models = scan_models_dir(&models_dir);
    let Some(model) = find_model(&models, query).cloned() else {
        eprintln!(
            "Modelo '{}' no encontrado en {}. Usa `anm-cli scan` para listar.",
            query.unwrap_or("(default)"),
            models_dir.display()
        );
        std::process::exit(1);
    };
    let explicit_draft = draft_query.as_deref().and_then(|dq| find_draft(&models, dq));
    if draft_query.is_some() && explicit_draft.is_none() {
        eprintln!("Drafter '{}' no encontrado en {}.", draft_query.unwrap(), models_dir.display());
        std::process::exit(1);
    }

    let mut plan = build_execution_plan_with_models(&model, &hw, mode, ctx, &models, explicit_draft);
    let disable_thinking_default = !think && !model.architecture.to_ascii_lowercase().contains("muse");
    if !think && !plan.cli_args_preview.iter().any(|a| a == "--reasoning-budget") {
        plan.cli_args_preview.push("--reasoning-budget".into());
        plan.cli_args_preview.push("0".into());
    }
    let has_repair_lora = plan.cli_args_preview.iter().any(|a| a == "--lora");
    let spec_label = plan
        .speculation
        .as_ref()
        .map(|s| match &s.drafter_path {
            Some(p) => {
                let name = std::path::Path::new(p)
                    .file_name()
                    .and_then(|x| x.to_str())
                    .unwrap_or(p);
                format!("{:?} ({name})", s.mode)
            }
            None => format!("{:?}", s.mode),
        })
        .unwrap_or_else(|| "Off".into());

    println!("==============================================================");
    println!("  ANM OpenAI API Server — {}", model.file_name);
    println!("  Estrategia  : {}", plan.strategy_name);
    println!(
        "  Especulador : {spec_label}{}",
        if has_repair_lora { " + Repair-LoRA" } else { "" }
    );
    println!(
        "  Contexto    : {} · KV {}/{} · caché MoE {} MiB · DRY=0.8",
        plan.ctx_size,
        plan.cache_type_k,
        plan.cache_type_v,
        plan.moe_cache_mib.unwrap_or(0)
    );
    println!("==============================================================");
    print!("Cargando modelo en GPU...");
    let _ = io::stdout().flush();

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let runtime = RuntimeManager::new(&repo_root);
        let snap = match runtime.load(model.clone(), plan.clone()).await {
            Ok(s) => s,
            Err(e) => {
                println!(" ERROR");
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        println!(
            " listo en {:.2}s ({}).",
            snap.boot_ms.unwrap_or(0) as f64 / 1000.0,
            snap.server_bin
        );

        let serve_state = ServeState {
            runtime: runtime.clone(),
            model_name: model.display_name.clone(),
            model_id: model.id.clone(),
            ctx_size: plan.ctx_size,
            port,
            disable_thinking_default,
        };
        let app = Router::new()
            .route("/health", get(serve_health))
            .route("/v1/models", get(serve_v1_models))
            .route("/v1/chat/completions", post(serve_v1_chat))
            .layer(middleware::from_fn_with_state(serve_state.clone(), serve_local_guard))
            .with_state(serve_state);

        let addr = format!("127.0.0.1:{port}");
        let listener = match tokio::net::TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("No se pudo abrir {addr}: {e}");
                runtime.unload().await;
                std::process::exit(1);
            }
        };
        println!("  Base URL    : http://{addr}/v1");
        println!("  Modelo      : {} (cualquier nombre aceptado · sin API key local)", model.display_name);
        println!("  Tool calls  : OpenAI native (--jinja) · Ctrl+C para detener y liberar GPU");
        println!("==============================================================");

        let runtime_shutdown = runtime.clone();
        let shutdown = async move {
            let _ = tokio::signal::ctrl_c().await;
            println!("\nDeteniendo servidor y liberando GPU...");
            runtime_shutdown.unload().await;
        };
        if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
            eprintln!("Error del servidor: {e}");
            runtime.unload().await;
            std::process::exit(1);
        }
    });
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    let repo_root = detect_repo_root(arg_val(&args, "--root"));
    let models_dir = repo_root.join("models");

    match cmd {
        "chat" => run_chat(&args, repo_root, models_dir),
        "serve" => run_serve(&args, repo_root, models_dir),
        "probe" => {
            let hw = probe_hardware(&models_dir);
            println!("{}", serde_json::to_string_pretty(&hw).unwrap());
        }
        "scan" => {
            let models = scan_models_dir(&models_dir);
            println!("{}", serde_json::to_string_pretty(&models).unwrap());
        }
        "plan" => {
            let target = args.get(2).cloned().unwrap_or_default();
            let mode = arg_val(&args, "--mode")
                .map(|m| parse_mode(&m))
                .unwrap_or(FidelityMode::Balanced);
            let ctx = arg_val(&args, "--ctx").and_then(|s| s.parse::<u32>().ok());
            let hw = probe_hardware(&models_dir);
            let models = scan_models_dir(&models_dir);
            let Some(m) = find_model(&models, Some(&target)).cloned() else {
                eprintln!("Modelo '{target}' no encontrado en {}", models_dir.display());
                std::process::exit(1);
            };
            let plan = build_execution_plan_with_models(&m, &hw, mode, ctx, &models, None);
            println!("{}", serde_json::to_string_pretty(&plan).unwrap());
        }
        "hf-search" => {
            let q = args.get(2).cloned().unwrap_or_else(|| "Qwen3 MoE".to_string());
            let rt = tokio::runtime::Runtime::new().unwrap();
            let mgr = HfManager::new(models_dir);
            match rt.block_on(mgr.search_gguf_repos(&q, 10)) {
                Ok(hits) => println!("{}", serde_json::to_string_pretty(&hits).unwrap()),
                Err(e) => {
                    eprintln!("Error HF: {e}");
                    std::process::exit(1);
                }
            }
        }
        _ => {
            println!(
                "anm-cli (ANM harness, CLI only)\n\
                 Usage:\n\
                 \tanm-cli serve [model] [--mode fast|balanced|precision] [--ctx 65536] [--port 8080] [--think]\n\
                 \tanm-cli chat  [model] [--mode fast|balanced|precision|turbo] [--ctx 65536] [--think] [--draft 229|450] [--prompt \"...\"]\n\
                 \tanm-cli probe | scan | plan <model> | hf-search <query>"
            );
        }
    }
}
