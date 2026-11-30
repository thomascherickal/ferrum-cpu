use super::*;
#[test]
fn finetune_threads_fit_the_memory_budget() {
    const GB: usize = 1_000_000_000;
    let est = 540_000_000; // SmolLM2-135M at f32
                           // Unknown RAM: trust the request.
    assert_eq!(finetune_threads(est, None, 8), 8);
    // 9.5 GB free: (4.75 - 2.16) / 0.81 = 3 shards.
    assert_eq!(finetune_threads(est, Some(95 * GB / 10), 8), 3);
    // Plenty of RAM: the request wins; never zero threads.
    assert_eq!(finetune_threads(est, Some(64 * GB), 4), 4);
    assert_eq!(finetune_threads(est, Some(64 * GB), 0), 1);
    // Weights alone already use the budget: still one thread.
    assert_eq!(finetune_threads(est, Some(3 * GB), 8), 1);
    assert_eq!(finetune_threads(0, Some(GB), 8), 8);
    assert_eq!(finetune_threads(usize::MAX, Some(GB), 8), 1);
    // Qwen2.5-0.5B (2 GB f32 weights) on this 15 GB machine is refused; --force overrides.
    let e = finetune_memory_error(finetune_peak_bytes(2 * GB), 9 * GB, false).unwrap();
    assert!(
        e.contains("24.00 GB") && e.contains("9.00 GB") && e.contains("--force"),
        "{e}"
    );
    assert_eq!(
        finetune_memory_error(finetune_peak_bytes(2 * GB), 9 * GB, true),
        None
    );
    assert_eq!(
        finetune_memory_error(finetune_peak_bytes(540_000_000), 10 * GB, false),
        None
    );
    assert_eq!(thread_cap_note(8, 8), None);
    let note = thread_cap_note(3, 8).unwrap();
    assert!(note.contains("using 3 of 8 threads"), "{note}");
    // The checkpoint save dominates the peak: 12x the f32 weights.
    assert_eq!(finetune_peak_bytes(est), 6_480_000_000);
    assert_eq!(finetune_peak_bytes(usize::MAX), usize::MAX);
}

#[test]
fn resume_peak_is_model_plus_checkpoint_plus_one_parameter() {
    // SmolLM2-135M: est 0.54 GB, 1.96 GB checkpoint -> 2.77 GB estimate (measured 2.70).
    let gb = 1_000_000_000usize;
    let peak = resume_peak_bytes(540_000_000, 1_960_000_000);
    assert_eq!(peak, 540_000_000 + 1_960_000_000 + 270_000_000);
    assert!(peak > 2_700_000_000 && peak < 3 * gb, "{peak}");
    assert_eq!(resume_peak_bytes(0, 0), 0);
    assert_eq!(resume_peak_bytes(usize::MAX, usize::MAX), usize::MAX);
}

#[test]
fn file_len_reads_size_and_tolerates_missing_files() {
    let f = std::env::temp_dir().join(format!("ferrum_filelen_{}", std::process::id()));
    std::fs::write(&f, [0u8; 123]).unwrap();
    assert_eq!(file_len(f.to_str().unwrap()), 123);
    let _ = std::fs::remove_file(&f);
    assert_eq!(file_len(f.to_str().unwrap()), 0);
}

#[test]
fn finetune_memory_error_keeps_its_wording() {
    let gb = 1_000_000_000;
    let e = finetune_memory_error(20 * gb, 10 * gb, false).unwrap();
    assert!(e.starts_with("estimated training memory (20.00 GB)"), "{e}");
    assert!(e.ends_with("fine-tune a smaller model, or pass --force to attempt it anyway."));
    assert_eq!(finetune_memory_error(20 * gb, 10 * gb, true), None);
}
