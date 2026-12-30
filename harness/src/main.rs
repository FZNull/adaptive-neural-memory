//! ANM Universal Harness CLI & Web Server (`anm-cli.exe`).

use anm_harness::api::{build_router, make_app_state};
use anm_harness::desktop;
use anm_harness::detect_repo_root;
use anm_harness::gguf::{scan_models_dir, GgufModelInfo, ModelKind};
use anm_harness::hardware::probe_hardware;
use anm_harness::hf::HfManager;
use anm_harness::planner::{build_execution_plan_with_models, FidelityMode};
use anm_harness::runtime::RuntimeManager;
use futures_util::StreamExt;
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
    max_tokens: u32,
    think: bool,
) -> Result<String, String> {
    let mut body = json!({
        "messages": messages,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": temp,
        "repeat_penalty": repeat_penalty,
        "timings_per_token": false
    });
    if think {
        body["chat_template_kwargs"] = json!({"reasoning_effort": "low"});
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
    let temp = arg_val(args, "--temp")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.6);
    let repeat_penalty = arg_val(args, "--repeat-penalty")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1.05);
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
    println!("  Especulador : {spec_label}");
    println!(
        "  Contexto    : {} · KV {}/{} · modo {} · temp={temp} rp={repeat_penalty}",
        plan.ctx_size,
        plan.cache_type_k,
        plan.cache_type_v,
        if think { "razonamiento (--think)" } else { "directo (rb=0)" }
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
            if let Err(e) =
                stream_turn(&runtime, &messages, temp, repeat_penalty, max_tokens, think).await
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
            match stream_turn(&runtime, &messages, temp, repeat_penalty, max_tokens, think).await {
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("desktop");
    let repo_root = detect_repo_root(arg_val(&args, "--root"));
    let models_dir = repo_root.join("models");

    match cmd {
        "desktop" | "--port" | "--root" => {
            let port = arg_val(&args, "--port").and_then(|p| p.parse::<u16>().ok());
            if let Err(e) = desktop::launch_desktop_app(repo_root, port) {
                eprintln!("Error abriendo ventana nativa: {e}");
                std::process::exit(1);
            }
        }
        "chat" => run_chat(&args, repo_root, models_dir),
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
        "web" | "serve" => {
            let port: u16 = arg_val(&args, "--port")
                .and_then(|p| p.parse().ok())
                .unwrap_or(7860);
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async move {
                let state = make_app_state(repo_root.clone(), port);
                let runtime_shutdown = state.runtime.clone();
                let app = build_router(state.clone());
                let addr = format!("127.0.0.1:{port}");
                let listener = match tokio::net::TcpListener::bind(&addr).await {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("No se pudo abrir {addr}: {e}");
                        std::process::exit(1);
                    }
                };
                println!("==============================================================");
                println!("  ANM Universal Harness — Web & OpenAI API (Standby 0% GPU)");
                println!("  Studio GUI : http://{addr}/");
                println!("  OpenAI API : http://{addr}/v1  (Bearer {})", state.v1_api_key);
                println!("  Modelos    : {}", state.models_dir.display());
                println!("==============================================================");
                let shutdown = async move {
                    let _ = tokio::signal::ctrl_c().await;
                    runtime_shutdown.unload().await;
                };
                if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
                    eprintln!("Error del servidor: {e}");
                    std::process::exit(1);
                }
            });
        }
        _ => {
            println!(
                "ANM Universal Harness (anm-cli v0.3)\n\
                 Uso:\n\
                 \tanm-cli chat [modelo] [--ctx 4096] [--think] [--draft 309|563] [--prompt \"...\"]\n\
                 \tANM-Harness.exe                         App nativa de escritorio (sin consola)\n\
                 \tanm-cli web [--port 7860]               Servidor Web + API OpenAI /v1\n\
                 \tanm-cli probe | scan | plan <modelo> | hf-search <query>"
            );
        }
    }
}
