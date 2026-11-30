use super::*;

// ── Detection ────────────────────────────────────────────────────────────────
/// GPUs do not change while the app runs and `nvidia-smi` is slow (and can wake
/// a sleeping card), so they are detected once per process.
pub(super) fn gpus() -> &'static [GpuInfo] {
    static GPUS: OnceLock<Vec<GpuInfo>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let smi = run_with_timeout(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            Duration::from_secs(2),
        )
        .map(|o| parse_nvidia_smi(&o))
        .unwrap_or_default();
        merge_gpus(
            smi,
            sysfs_gpus(
                Path::new("/sys/class/drm"),
                Path::new("/sys/class/kfd/kfd/topology/nodes"),
            ),
        )
    })
}

pub(super) fn mib(bytes: u64) -> Option<u64> {
    (bytes > 0).then_some(bytes / (1024 * 1024))
}

/// Detect the current hardware. RAM is read fresh on every call (available RAM
/// changes); the GPU list is cached. May block up to 2 s on the first call.
pub fn detect() -> HardwareInfo {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    let cpu_model = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown CPU")
        .to_string();
    let logical_cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(sys.cpus().len().max(1));
    HardwareInfo {
        cpu_model,
        physical_cores: sys.physical_core_count(),
        logical_cores,
        ferrum_threads: ferrum_core::num_threads(),
        ram_total_mb: mib(sys.total_memory()),
        ram_available_mb: mib(sys.available_memory()),
        gpus: gpus().to_vec(),
    }
}

/// Tauri command: the machine's hardware (see [`HardwareInfo`]).
#[tauri::command]
pub async fn hardware_info() -> Result<HardwareInfo, CmdError> {
    crate::infra::error::blocking_ok(detect).await
}
