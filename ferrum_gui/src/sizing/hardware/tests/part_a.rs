use super::*;

#[test]
fn nvidia_smi_real_output_one_and_many_gpus() {
    // The exact line this project's dev machine prints.
    let one = parse_nvidia_smi("NVIDIA GeForce MX330, 2048, 5\n");
    assert_eq!(one, vec![gpu("NVIDIA GeForce MX330", Some(2048))]);
    let two = parse_nvidia_smi("NVIDIA A100, 40960, 12\r\nNVIDIA T4, 15360, 0\r\n");
    assert_eq!(two.len(), 2);
    assert_eq!(two[1], gpu("NVIDIA T4", Some(15360)));
    assert!(two.iter().all(|g| !g.used_by_ferrum && g.cores.is_none()));
}

#[test]
fn nvidia_smi_tolerates_commas_na_and_garbage() {
    // A comma inside the name stays in the name.
    let g = parse_nvidia_smi("Tesla, Fancy Edition, 8192, 100\n");
    assert_eq!(g, vec![gpu("Tesla, Fancy Edition", Some(8192))]);
    // Memory the driver cannot report.
    assert_eq!(
        parse_nvidia_smi("Some GPU, [N/A], [N/A]\n"),
        vec![gpu("Some GPU", None)]
    );
    // Driver errors, blank input, half lines and non-numeric totals are skipped.
    for bad in [
        "",
        "\n\n",
        "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
        "name only",
        "x, notanumber, 5",
        ", 100, 5",
        "\u{0}\u{1}garbage,,,",
    ] {
        assert!(parse_nvidia_smi(bad).is_empty(), "{bad:?}");
    }
}

#[test]
fn small_parsers() {
    assert_eq!(parse_hex_id("0x8086\n"), Some(0x8086));
    assert_eq!(parse_hex_id("10de"), Some(0x10de));
    assert_eq!(parse_hex_id("zz"), None);
    assert_eq!(parse_hex_id(""), None);
    assert_eq!(vendor_name(0x10de), "NVIDIA");
    assert_eq!(vendor_name(0x1af4), "Virtual (virtio)");
    assert_eq!(vendor_name(0x15ad), "Virtual (VMware)");
    assert!(vendor_name(0xbeef).contains("0xbeef"));
    assert_eq!(parse_vram_mb("8589934592\n"), Some(8192));
    assert_eq!(parse_vram_mb("n/a"), None);
    let props = "cpu_cores_count 0\nsimd_count 64\ncu_count 16\nvendor_id 4098\n";
    assert_eq!(kfd_property(props, "cu_count"), Some(16));
    assert_eq!(kfd_property(props, "vendor_id"), Some(4098));
    assert_eq!(kfd_property(props, "missing"), None);
    assert_eq!(kfd_property("cu_count notanumber", "cu_count"), None);
}

#[test]
fn sysfs_fixture_amd_intel_nvidia_and_connectors() {
    let t = Tmp::new("sysfs");
    // AMD with VRAM, and a KFD node with matching ids (4098 = 0x1002, 26591 = 0x67df).
    t.put("drm/card0/device/vendor", "0x1002\n");
    t.put("drm/card0/device/device", "0x67df\n");
    t.put("drm/card0/device/mem_info_vram_total", "8589934592\n");
    t.put(
        "kfd/0/properties",
        "vendor_id 4098\ndevice_id 26591\ncu_count 36\n",
    );
    t.put(
        "kfd/1/properties",
        "vendor_id 4098\ndevice_id 1\ncu_count 8\n",
    ); // other device
    t.put("kfd/2/properties", "garbage"); // unreadable properties are ignored
                                          // Intel without VRAM file; NVIDIA card; connectors and render nodes are not adapters.
    t.put("drm/card1/device/vendor", "0x8086\n");
    t.put("drm/card1/device/device", "0x9a49\n");
    t.put("drm/card2/device/vendor", "0x10de\n");
    t.put("drm/card2/device/device", "0x1d16\n");
    t.put("drm/card1-eDP-1/device/vendor", "0x8086\n");
    t.put("drm/renderD128/device/vendor", "0x8086\n");
    t.put("drm/card3/device/vendor", "oops\n"); // unparsable: skipped

    let found = sysfs_gpus(&t.0.join("drm"), &t.0.join("kfd"));
    let names: Vec<_> = found.iter().map(|(_, g)| g.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "AMD GPU (device 0x67df)",
            "Intel GPU (device 0x9a49)",
            "NVIDIA GPU (device 0x1d16)"
        ]
    );
    assert_eq!(found[0].1.memory_mb, Some(8192));
    assert_eq!(found[0].1.cores, Some(36));
    assert_eq!(found[1].1.memory_mb, None);
    assert_eq!(found[1].1.cores, None);
    assert!(found.iter().all(|(_, g)| !g.used_by_ferrum));
}
