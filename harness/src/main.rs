//! ANM Universal Harness CLI & Web Server (`anm-cli.exe`).

use anm_harness::api::{build_router, make_app_state};
use anm_harness::desktop;
use anm_harness::detect_repo_root;
use anm_harness::gguf::scan_models_dir;
use anm_harness::hardware::probe_hardware;
use anm_harness::hf::HfManager;
use anm_harness::planner::{build_execution_plan, FidelityMode};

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
            let Some(m) = models
                .into_iter()
                .find(|m| m.id == target || m.file_name.to_lowercase().contains(&target.to_lowercase()))
            else {
                eprintln!("Modelo '{target}' no encontrado en {}", models_dir.display());
                std::process::exit(1);
            };
            let plan = build_execution_plan(&m, &hw, mode, ctx);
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
                 \tANM-Harness.exe                         App nativa de escritorio (sin consola)\n\
                 \tanm-cli web [--port 7860]               Servidor Web + API OpenAI /v1\n\
                 \tanm-cli probe | scan | plan | hf-search"
            );
        }
    }
}
