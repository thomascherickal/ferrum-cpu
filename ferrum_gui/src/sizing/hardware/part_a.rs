use super::*;

/// One graphics adapter found on the machine.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub name: String,
    /// Dedicated memory in MiB, when the driver reports it.
    pub memory_mb: Option<u64>,
    /// CUDA cores / compute units. Only set when a file or tool really reports
    /// it (AMD KFD `cu_count`); never guessed from the product name.
    pub cores: Option<u32>,
    /// Always `false`: Ferrum runs on the CPU only.
    pub used_by_ferrum: bool,
}

/// What the machine offers, as shown in the GUI and used by the estimates.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub cpu_model: String,
    pub physical_cores: Option<usize>,
    pub logical_cores: usize,
    /// Size of Ferrum's matmul worker pool (`FERRUM_NUM_THREADS` or the core count).
    pub ferrum_threads: usize,
    pub ram_total_mb: Option<u64>,
    pub ram_available_mb: Option<u64>,
    pub gpus: Vec<GpuInfo>,
}

// ── Pure parsers ─────────────────────────────────────────────────────────────
/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits`.
///
/// One GPU per line, `name, total_mib, used_mib`. The name is split off from the
/// right so a comma inside it survives. A line needs three fields and a numeric
/// (or `[N/A]`) total; anything else (driver error text, blank lines) is skipped.
pub fn parse_nvidia_smi(out: &str) -> Vec<GpuInfo> {
    out.lines()
        .filter_map(|line| {
            let mut it = line.trim().rsplitn(3, ',');
            let _used = it.next()?;
            let total = it.next()?.trim();
            let name = it.next()?.trim();
            let memory_mb = match total {
                "[N/A]" | "N/A" => None,
                t => Some(t.parse::<u64>().ok()?),
            };
            (!name.is_empty()).then(|| GpuInfo {
                name: name.to_string(),
                memory_mb,
                cores: None,
                used_by_ferrum: false,
            })
        })
        .collect()
}

/// `0x8086\n` (sysfs `vendor` / `device`) to its number.
pub fn parse_hex_id(s: &str) -> Option<u32> {
    let t = s.trim();
    u32::from_str_radix(t.strip_prefix("0x").unwrap_or(t), 16).ok()
}

/// PCI vendor id to a display name.
pub fn vendor_name(id: u32) -> String {
    match id {
        0x10de => "NVIDIA".into(),
        0x1002 => "AMD".into(),
        0x8086 => "Intel".into(),
        0x1af4 => "Virtual (virtio)".into(),
        0x15ad => "Virtual (VMware)".into(),
        other => format!("Unknown vendor 0x{other:04x}"),
    }
}

/// `mem_info_vram_total` (bytes) to MiB.
pub fn parse_vram_mb(s: &str) -> Option<u64> {
    s.trim().parse::<u64>().ok().map(|b| b / (1024 * 1024))
}

/// Value of `key` in an AMD KFD node `properties` file (`key value` per line).
pub fn kfd_property(props: &str, key: &str) -> Option<u64> {
    props.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok())?
    })
}

// ── sysfs readers (root is injectable so tests use a temp tree) ─────────────
pub(super) fn read(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok()
}
