use super::*;

#[test]
fn sysfs_missing_directories_give_nothing() {
    let t = Tmp::new("missing");
    assert!(sysfs_gpus(&t.0.join("nope"), &t.0.join("nope2")).is_empty());
}

#[test]
fn nvidia_smi_replaces_sysfs_nvidia_but_keeps_other_vendors() {
    let smi = vec![gpu("NVIDIA GeForce MX330", Some(2048))];
    let sys = vec![
        (0x8086, gpu("Intel GPU (device 0x9a49)", None)),
        (0x10de, gpu("NVIDIA GPU (device 0x1d16)", None)),
    ];
    let m = merge_gpus(smi, sys.clone());
    let names: Vec<_> = m.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names, ["NVIDIA GeForce MX330", "Intel GPU (device 0x9a49)"]);
    // Without nvidia-smi the sysfs NVIDIA entry is all we have.
    assert_eq!(merge_gpus(vec![], sys).len(), 2);
}

#[test]
fn process_helper_handles_missing_failing_slow_and_ok_programs() {
    let t = Duration::from_millis(300);
    assert_eq!(run_with_timeout("ferrum-no-such-program-xyz", &[], t), None);
    #[cfg(unix)]
    {
        assert_eq!(
            run_with_timeout("echo", &["hi"], t).as_deref(),
            Some("hi\n")
        );
        assert_eq!(run_with_timeout("false", &[], t), None);
        let start = Instant::now();
        assert_eq!(run_with_timeout("sleep", &["5"], t), None);
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "timeout not honoured"
        );
    }
}

#[test]
fn detect_reports_sane_values_and_never_claims_gpu_use() {
    let hw = detect();
    assert!(hw.logical_cores >= 1);
    assert!(hw.ferrum_threads >= 1);
    assert!(!hw.cpu_model.is_empty());
    assert!(hw.gpus.iter().all(|g| !g.used_by_ferrum));
}

#[cfg(target_os = "linux")]
#[test]
fn detect_reports_ram_on_linux() {
    let hw = detect();
    let total = hw.ram_total_mb.expect("RAM total on Linux");
    let avail = hw.ram_available_mb.expect("RAM available on Linux");
    assert!(total >= 64 && avail <= total, "{total} {avail}");
}

#[test]
fn json_uses_the_camel_case_names_the_ui_reads() {
    let hw = HardwareInfo {
        cpu_model: "X".into(),
        physical_cores: Some(4),
        logical_cores: 8,
        ferrum_threads: 8,
        ram_total_mb: Some(16000),
        ram_available_mb: None,
        gpus: vec![gpu("G", Some(2048))],
    };
    let v = serde_json::to_value(&hw).unwrap();
    for k in [
        "cpuModel",
        "physicalCores",
        "logicalCores",
        "ferrumThreads",
        "ramTotalMb",
        "ramAvailableMb",
        "gpus",
    ] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    assert_eq!(v["gpus"][0]["usedByFerrum"], false);
    assert_eq!(v["gpus"][0]["memoryMb"], 2048);
    assert!(v["ramAvailableMb"].is_null());
}
