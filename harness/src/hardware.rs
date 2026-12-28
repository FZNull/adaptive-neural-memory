//! Hardware Profiler: detects real GPU VRAM/PCIe, system RAM, CPU cores, and disk space.
//!
//! Uses lightweight NVML CLI query (`nvidia-smi`, zero CUDA context creation) plus `sysinfo`
//! so probing never wakes GPU compute workloads or interrupts games.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use sysinfo::{Disks, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub detected: bool,
    pub name: String,
    pub vram_total_mib: u64,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
    pub pcie_gen: Option<u32>,
    pub pcie_width: Option<u32>,
    pub est_pcie_gb_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub cpu_brand: String,
    pub cpu_physical_cores: usize,
    pub cpu_logical_threads: usize,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub disk_free_gb: f64,
    pub disk_total_gb: f64,
    pub gpu: GpuInfo,
    pub est_ram_gb_s: f64,
    pub est_nvme_gb_s: f64,
    pub recommended_threads: usize,
}

fn estimate_pcie_bandwidth_gb_s(gen: Option<u32>, width: Option<u32>) -> f64 {
    let g = gen.unwrap_or(3);
    let w = width.unwrap_or(8) as f64;
    // Practical H2D usable throughput (~85% of raw encoding rate)
    let per_lane = match g {
        1 => 0.21,
        2 => 0.42,
        3 => 0.84,
        4 => 1.65,
        5 => 3.20,
        _ => 0.84,
    };
    ((per_lane * w) * 100.0).round() / 100.0
}

fn probe_nvidia_gpu() -> GpuInfo {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(output) = out {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = text.lines().next() {
                let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 4 {
                    let name = parts[0].to_string();
                    let total = parts[1].parse::<u64>().unwrap_or(0);
                    let used = parts[2].parse::<u64>().unwrap_or(0);
                    let free = parts[3].parse::<u64>().unwrap_or(total.saturating_sub(used));
                    let pcie_gen = parts.get(4).and_then(|s| s.parse::<u32>().ok());
                    let pcie_width = parts.get(5).and_then(|s| s.parse::<u32>().ok());
                    return GpuInfo {
                        detected: total > 0,
                        name,
                        vram_total_mib: total,
                        vram_used_mib: used,
                        vram_free_mib: free,
                        pcie_gen,
                        pcie_width,
                        est_pcie_gb_s: estimate_pcie_bandwidth_gb_s(pcie_gen, pcie_width),
                    };
                }
            }
        }
    }

    GpuInfo {
        detected: false,
        name: "No NVIDIA GPU detected (CPU fallback)".to_string(),
        vram_total_mib: 0,
        vram_used_mib: 0,
        vram_free_mib: 0,
        pcie_gen: None,
        pcie_width: None,
        est_pcie_gb_s: 0.0,
    }
}

pub fn probe_hardware(models_dir: &Path) -> HardwareProfile {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());
    let cpu_logical_threads = sys.cpus().len().max(1);
    let cpu_physical_cores = sys
        .physical_core_count()
        .unwrap_or_else(|| (cpu_logical_threads / 2).max(1));

    let ram_total_mib = sys.total_memory() / (1024 * 1024);
    let ram_available_mib = sys.available_memory() / (1024 * 1024);

    let disks = Disks::new_with_refreshed_list();
    let canon = models_dir
        .canonicalize()
        .unwrap_or_else(|_| models_dir.to_path_buf());
    let canon_str = canon.to_string_lossy().to_lowercase();
    let best_disk = disks
        .iter()
        .filter(|d| {
            let mp = d.mount_point().to_string_lossy().to_lowercase();
            canon_str.starts_with(&mp) || canon_str.trim_start_matches(r"\\?\").starts_with(&mp)
        })
        .max_by_key(|d| d.mount_point().to_string_lossy().len())
        .or_else(|| disks.first());

    let (disk_free_gb, disk_total_gb) = match best_disk {
        Some(d) => (
            ((d.available_space() as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0,
            ((d.total_space() as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0,
        ),
        None => (0.0, 0.0),
    };

    let gpu = probe_nvidia_gpu();
    let recommended_threads = cpu_physical_cores.clamp(2, 16);

    // Conservative hardware-derived estimates (never fake benchmark numbers)
    let est_ram_gb_s = if ram_total_mib <= 18_000 { 20.0 } else { 38.0 };
    let est_nvme_gb_s = 2.3;

    HardwareProfile {
        os: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        cpu_brand,
        cpu_physical_cores,
        cpu_logical_threads,
        ram_total_mib,
        ram_available_mib,
        disk_free_gb,
        disk_total_gb,
        gpu,
        est_ram_gb_s,
        est_nvme_gb_s,
        recommended_threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcie_bandwidth_estimates_are_monotonic() {
        let g3x8 = estimate_pcie_bandwidth_gb_s(Some(3), Some(8));
        let g4x16 = estimate_pcie_bandwidth_gb_s(Some(4), Some(16));
        assert!(g3x8 > 5.0 && g3x8 < 8.0);
        assert!(g4x16 > g3x8 * 3.0);
    }
}
