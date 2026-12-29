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
pub mod speculation;

use std::path::PathBuf;

pub fn detect_repo_root(explicit: Option<String>) -> PathBuf {
    let normalize = |p: PathBuf| -> PathBuf {
        let abs = std::fs::canonicalize(&p).unwrap_or(p);
        let s = abs.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            PathBuf::from(stripped)
        } else {
            abs
        }
    };
    if let Some(p) = explicit {
        return normalize(PathBuf::from(p));
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.clone(), cwd.parent().map(PathBuf::from).unwrap_or_default()] {
            if cand.join("models").is_dir() && cand.join("harness").is_dir() {
                return normalize(cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("models").is_dir() && anc.join("harness").is_dir() {
                return normalize(anc.to_path_buf());
            }
        }
    }
    normalize(PathBuf::from("."))
}
