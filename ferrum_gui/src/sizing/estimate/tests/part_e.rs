use super::*;

#[test]
fn finetune_matches_the_manual_and_reports_the_12x_peak() {
    // SmolLM2-135M-like: 135M params, 28M embedding, 3 threads, Manual: ~6 token-passes/s.
    let g = GgufFacts {
        params: 135_000_000,
        embed_params: 28_300_000,
        has_output_head: false,
        n_layers: 30,
        context_len: 2048,
        file_bytes: 270_000_000,
    };
    let p = JobParams {
        gguf: Some(g),
        corpus_bytes: Some(4 * 63),
        epochs: 1,
        batch_size: 8,
        seq_len: 64,
        threads: 3,
        ..JobParams::default()
    };
    let h = hw(8, Some(30_000));
    let e = estimate(JobKind::GgufFinetune, &p, &h, None);
    // One window of 64 tokens: 64 passes.
    let train = secs(&e) - 135e6 / 110e6;
    let passes_per_s = 64.0 / train;
    assert!((3.0..12.0).contains(&passes_per_s), "{passes_per_s}");
    assert_eq!(e.peak_ram_mb, Some(135e6 * 4.0 * 12.0 / 1048576.0));
    assert!(!estimate(JobKind::GgufFinetune, &p, &hw(8, Some(4000)), None).fits_in_ram);
    // More epochs, proportionally longer.
    let two = secs(&estimate(
        JobKind::GgufFinetune,
        &JobParams {
            epochs: 2,
            ..p.clone()
        },
        &h,
        None,
    )) - 135e6 / 110e6;
    assert!((two / train - 2.0).abs() < 1e-6);
    // A corpus shorter than the sequence cannot be fine-tuned.
    assert_eq!(
        estimate(
            JobKind::GgufFinetune,
            &JobParams {
                corpus_bytes: Some(10),
                ..p
            },
            &h,
            None
        )
        .seconds,
        None
    );
}

#[test]
fn export_ram_mirrors_the_apps_own_guard() {
    let g = gguf(10_000_000, 1_000_000);
    let base = JobParams {
        gguf: Some(g),
        quant: "q8_0".into(),
        ..JobParams::default()
    };
    let h = hw(8, Some(14_000));
    let peak = |q: &str, resume: &str| {
        let p = JobParams {
            quant: q.into(),
            resume_path: resume.into(),
            ..base.clone()
        };
        estimate(JobKind::GgufExport, &p, &h, None)
            .peak_ram_mb
            .unwrap()
            * 1048576.0
    };
    let model = 40_000_000.0;
    assert_eq!(peak("f32", ""), model + model);
    assert_eq!(peak("f16", ""), model + model / 2.0);
    assert_eq!(peak("q4_k", ""), model + (40_000_000usize / 3) as f64);
    assert_eq!(peak("q8_0", "tuned.flck"), model * 4.0); // 4x for gradients + Adam moments
    assert_eq!(
        estimate(JobKind::GgufExport, &base, &h, None)
            .seconds
            .unwrap(),
        10e6 / 70e6
    );
}
