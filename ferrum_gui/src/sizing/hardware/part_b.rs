use super::*;

/// Compute units of the KFD node whose vendor/device ids match, if any.
pub(super) fn kfd_compute_units(nodes: &Path, vendor: u32, device: u32) -> Option<u32> {
    std::fs::read_dir(nodes).ok()?.flatten().find_map(|n| {
        let props = read(&n.path().join("properties"))?;
        let same = kfd_property(&props, "vendor_id")? == u64::from(vendor)
            && kfd_property(&props, "device_id")? == u64::from(device);
        let cu = kfd_property(&props, "cu_count").filter(|&c| c > 0)?;
        same.then_some(u32::try_from(cu).ok()?)
    })
}

/// Adapters under `<drm>/card<N>` (connector entries like `card0-DP-1` are not
/// adapters). Returns `(pci_vendor, info)` in card order.
pub fn sysfs_gpus(drm: &Path, kfd_nodes: &Path) -> Vec<(u32, GpuInfo)> {
    let mut cards: Vec<_> = std::fs::read_dir(drm)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.strip_prefix("card")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    cards.sort_by_key(|e| e.file_name());
    cards
        .iter()
        .filter_map(|e| {
            let dev = e.path().join("device");
            let vendor = parse_hex_id(&read(&dev.join("vendor"))?)?;
            let device = parse_hex_id(&read(&dev.join("device"))?)?;
            Some((
                vendor,
                GpuInfo {
                    name: format!("{} GPU (device 0x{device:04x})", vendor_name(vendor)),
                    memory_mb: read(&dev.join("mem_info_vram_total"))
                        .and_then(|s| parse_vram_mb(&s)),
                    cores: kfd_compute_units(kfd_nodes, vendor, device),
                    used_by_ferrum: false,
                },
            ))
        })
        .collect()
}

/// `nvidia-smi` is authoritative for NVIDIA cards (real name and memory), so the
/// sysfs entries for vendor 0x10de are dropped when it answered.
pub fn merge_gpus(smi: Vec<GpuInfo>, sysfs: Vec<(u32, GpuInfo)>) -> Vec<GpuInfo> {
    let have_smi = !smi.is_empty();
    let mut all = smi;
    all.extend(
        sysfs
            .into_iter()
            .filter(|(v, _)| !(have_smi && *v == 0x10de))
            .map(|(_, g)| g),
    );
    all
}

// ── Process helper ───────────────────────────────────────────────────────────
/// Run `program args` and return its stdout if it exits successfully within
/// `timeout`. A missing program, a failure and a timeout all give `None`.
/// (Output is read after exit, which is fine for the few lines `nvidia-smi` prints.)
pub fn run_with_timeout(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flash
    }
    let mut child = cmd.spawn().ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                // stdout is `Stdio::piped()` above, so it is always there.
                let mut so = child.stdout.take().expect("piped stdout");
                std::io::Read::read_to_string(&mut so, &mut out).ok()?;
                return status.success().then_some(out);
            }
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}
