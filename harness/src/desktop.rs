//! Native Frameless Windows/Cross-Platform Desktop Shell (`tao` + `wry` WebView2).
//!
//! Eliminates the duplicate OS titlebar by providing:
//! - Custom geometric monochrome ANM taskbar & Alt+Tab icon (`Icon::from_rgba`)
//! - Borderless dark-themed native window with IPC controls (`drag`, `minimize`, `maximize`, `close`, `resize:*`)
//! - Clean GPU/runtime teardown on window close (0 MiB VRAM leak)

use crate::api::{build_router, make_app_state};
use std::net::TcpListener;
use std::path::PathBuf;
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::{Icon, ResizeDirection, Theme, WindowBuilder};
use wry::WebViewBuilder;

#[derive(Debug)]
enum UserCmd {
    Drag,
    Minimize,
    ToggleMaximize,
    Close,
    Resize(ResizeDirection),
}

fn pick_ephemeral_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(17860)
}

/// Generate a crisp 32x32 monochrome geometric ANM icon (rounded obsidian tile + concentric ring & node).
fn build_monochrome_icon() -> Option<Icon> {
    const S: usize = 32;
    let mut rgba = vec![0u8; S * S * 4];
    let c = (S as f32 - 1.0) / 2.0;

    for y in 0..S {
        for x in 0..S {
            let idx = (y * S + x) * 4;
            let dx = x as f32 - c;
            let dy = y as f32 - c;
            // Rounded square SDF (radius 7px)
            let qx = dx.abs() - 9.0;
            let qy = dy.abs() - 9.0;
            let outside = (qx.max(0.0).hypot(qy.max(0.0))) + qx.max(qy).min(0.0) - 6.5;
            if outside > 0.5 {
                continue;
            }
            let bg_alpha = (0.5 - outside).clamp(0.0, 1.0);
            let dist = dx.hypot(dy);

            // Outer obsidian tile (#111317), subtle rim, crisp white ring (r=8.2), center dot (r=2.8)
            let mut lum = 18.0f32;
            if outside > -1.1 {
                lum = 68.0; // subtle hairline border
            }
            let ring_d = (dist - 8.2).abs();
            if ring_d < 1.35 {
                let t = (1.35 - ring_d).clamp(0.0, 1.0);
                lum = lum * (1.0 - t) + 242.0 * t;
            }
            if dist < 3.2 {
                let t = (3.2 - dist).clamp(0.0, 1.0);
                lum = lum * (1.0 - t) + 245.0 * t;
            }

            let v = lum.round().clamp(0.0, 255.0) as u8;
            rgba[idx] = v;
            rgba[idx + 1] = v;
            rgba[idx + 2] = v;
            rgba[idx + 3] = (bg_alpha * 255.0).round() as u8;
        }
    }
    Icon::from_rgba(rgba, S as u32, S as u32).ok()
}

fn parse_resize_dir(s: &str) -> Option<ResizeDirection> {
    match s {
        "n" => Some(ResizeDirection::North),
        "s" => Some(ResizeDirection::South),
        "e" => Some(ResizeDirection::East),
        "w" => Some(ResizeDirection::West),
        "ne" => Some(ResizeDirection::NorthEast),
        "nw" => Some(ResizeDirection::NorthWest),
        "se" => Some(ResizeDirection::SouthEast),
        "sw" => Some(ResizeDirection::SouthWest),
        _ => None,
    }
}

pub fn launch_desktop_app(repo_root: PathBuf, requested_port: Option<u16>) -> Result<(), String> {
    let port = requested_port.unwrap_or_else(pick_ephemeral_port);
    let mut state = make_app_state(repo_root, port);
    state.is_desktop = true;
    let runtime_for_shutdown = state.runtime.clone();
    let app = build_router(state.clone());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(4)
        .build()
        .map_err(|e| format!("Error iniciando runtime Tokio: {e}"))?;

    let addr = format!("127.0.0.1:{port}");
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(&addr))
        .map_err(|e| format!("No se pudo abrir puerto local {addr}: {e}"))?;

    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    rt.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });

    let url = format!("http://{addr}/");
    println!("ANM Harness Desktop abierto en ventana nativa ({url} · Standby 0% GPU)");

    let event_loop = EventLoopBuilder::<UserCmd>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let mut wb = WindowBuilder::new()
        .with_title("ANM Harness")
        .with_theme(Some(Theme::Dark))
        .with_decorations(false)
        .with_resizable(true)
        .with_inner_size(LogicalSize::new(1440.0, 880.0))
        .with_min_inner_size(LogicalSize::new(1020.0, 640.0));
    if let Some(icon) = build_monochrome_icon() {
        wb = wb.with_window_icon(Some(icon));
    }

    let window = wb
        .build(&event_loop)
        .map_err(|e| format!("Error creando ventana nativa: {e}"))?;

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .with_background_color((11, 12, 14, 255))
        .with_devtools(cfg!(debug_assertions))
        .with_ipc_handler(move |req| {
            let msg = req.body().trim();
            let cmd = if msg == "drag" {
                Some(UserCmd::Drag)
            } else if msg == "minimize" {
                Some(UserCmd::Minimize)
            } else if msg == "maximize" {
                Some(UserCmd::ToggleMaximize)
            } else if msg == "close" {
                Some(UserCmd::Close)
            } else if let Some(dir) = msg.strip_prefix("resize:") {
                parse_resize_dir(dir).map(UserCmd::Resize)
            } else {
                None
            };
            if let Some(c) = cmd {
                let _ = proxy.send_event(c);
            }
        })
        .build(&window)
        .map_err(|e| format!("Error iniciando WebView2 nativo: {e}"))?;

    let mut shutdown_tx = Some(shutdown_tx);
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                rt.block_on(runtime_for_shutdown.unload());
                if let Some(tx) = shutdown_tx.take() {
                    let _ = tx.send(());
                }
                *control_flow = ControlFlow::Exit;
            }
            Event::UserEvent(cmd) => match cmd {
                UserCmd::Drag => {
                    let _ = window.drag_window();
                }
                UserCmd::Minimize => {
                    window.set_minimized(true);
                }
                UserCmd::ToggleMaximize => {
                    window.set_maximized(!window.is_maximized());
                }
                UserCmd::Resize(dir) => {
                    let _ = window.drag_resize_window(dir);
                }
                UserCmd::Close => {
                    rt.block_on(runtime_for_shutdown.unload());
                    if let Some(tx) = shutdown_tx.take() {
                        let _ = tx.send(());
                    }
                    *control_flow = ControlFlow::Exit;
                }
            },
            Event::LoopDestroyed => {
                rt.block_on(runtime_for_shutdown.unload());
                if let Some(tx) = shutdown_tx.take() {
                    let _ = tx.send(());
                }
            }
            _ => {}
        }
    });
}
