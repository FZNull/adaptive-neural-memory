//! Zero-console native Windows GUI entry point (`ANM-Harness.exe`).
//! Uses `windows_subsystem = "windows"` so double-clicking or launching never spawns a terminal window.

#![cfg_attr(windows, windows_subsystem = "windows")]

use anm_harness::{desktop, detect_repo_root};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let repo_root = detect_repo_root(arg_val(&args, "--root"));
    let port = arg_val(&args, "--port").and_then(|p| p.parse::<u16>().ok());
    let _ = desktop::launch_desktop_app(repo_root, port);
}
