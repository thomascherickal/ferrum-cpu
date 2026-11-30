use super::*;

#[test]
fn prepare_needs_an_input_then_scales_with_its_size_at_the_measured_rate() {
    let h = hw(8, Some(14_000));
    let none = estimate(JobKind::Prepare, &JobParams::default(), &h, None);
    assert!(none.seconds.is_none());
    assert!(none.notes.iter().any(|n| n.contains("Add an input")));
    let with = |bytes: u64| JobParams {
        input_bytes: Some(bytes),
        ..JobParams::default()
    };
    // 22.5 MB measured 0.62 to 1.18 s on the reference machine; the estimate sits in that range
    // or just above (it is rounded down in speed).
    let tiny_stories = estimate(JobKind::Prepare, &with(22_500_000), &h, None);
    let s = secs(&tiny_stories);
    assert!((0.9..=1.6).contains(&s), "{s}");
    assert_eq!(tiny_stories.threads_used, 1, "preparation is serial");
    // Twice the data takes about twice as long; RAM stays small and grows only with the dedup set.
    let double = estimate(JobKind::Prepare, &with(45_000_000), &h, None);
    assert!((secs(&double) / s - 2.0).abs() < 0.1);
    assert!(tiny_stories.peak_ram_mb.unwrap() < 40.0);
    let gigabyte = estimate(JobKind::Prepare, &with(1_000_000_000), &h, None);
    assert!(gigabyte.peak_ram_mb.unwrap() < 100.0 && gigabyte.fits_in_ram);
    assert!(tiny_stories
        .notes
        .iter()
        .any(|n| n.contains("RAM does not grow")));
}

#[test]
fn runtime_export_estimates_depend_on_the_target_and_never_claim_a_ram_figure() {
    let h = hw(8, Some(14_000));
    let with = |target: &str, bytes: u64| JobParams {
        target: target.into(),
        slm: Some(SlmFacts {
            file_bytes: bytes,
            ..SlmFacts::default()
        }),
        ..JobParams::default()
    };
    let file = estimate(
        JobKind::RuntimeExport,
        &with("modelfile", 1 << 30),
        &h,
        None,
    );
    assert!(secs(&file) < 0.1 && file.notes.iter().any(|n| n.contains("no tool is started")));
    let lms = estimate(JobKind::RuntimeExport, &with("lmstudio", 1 << 30), &h, None);
    assert!(
        lms.high_seconds.unwrap() > 15.0,
        "the listing wait is in the range"
    );
    // Ollama copies the file: 1 GiB takes longer than 100 MB, and the tool must be running.
    let big = secs(&estimate(
        JobKind::RuntimeExport,
        &with("ollama", 1 << 30),
        &h,
        None,
    ));
    let small = secs(&estimate(
        JobKind::RuntimeExport,
        &with("ollama", 100_000_000),
        &h,
        None,
    ));
    assert!(big > small && (4.0..8.0).contains(&big), "{big} {small}");
    let o = estimate(JobKind::RuntimeExport, &with("ollama", 1 << 20), &h, None);
    assert!(o.notes.iter().any(|n| n.contains("ollama serve")) && o.peak_ram_mb.is_none());
}
