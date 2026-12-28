//! Shared library root for `anm-cli` (CLI/web) and `ANM-Harness` (zero-console Windows desktop app).

pub mod agent;
pub mod api;
pub mod desktop;
pub mod gguf;
pub mod hardware;
pub mod hf;
pub mod planner;
pub mod plugins;
pub mod profiles;
pub mod runtime;
pub mod sessions;

use std::path::PathBuf;

pub fn detect_repo_root(explicit: Option<String>) -> PathBuf {
    if let Some(p) = explicit {
        return PathBuf::from(p);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.clone(), cwd.parent().map(PathBuf::from).unwrap_or_default()] {
            if cand.join("models").is_dir() && cand.join("harness").is_dir() {
                return cand;
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("models").is_dir() && anc.join("harness").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}
