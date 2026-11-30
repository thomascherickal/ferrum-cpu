use super::*;

#[test]
fn the_default_form_fits_and_reports_the_engines_parameter_count() {
    let p = defaults();
    let r = preflight(&p, &hw(Some(8_000)), None);
    let want = TransformerNet::check_size(512, 16, 32, 64, 2).unwrap() as u64;
    assert_eq!(r.params, Some(want));
    assert!(r.fits_in_ram && r.problems.is_empty(), "{r:?}");
    assert!(r.peak_ram_mb.is_some_and(|m| m > 0.0));
    assert!(r.seconds.is_some_and(|s| s > 0.0));
    assert_eq!(r.ram_available_mb, Some(8_000.0));
    // The limit is the engine's: three quarters of the free RAM.
    assert_eq!(r.ram_limit_mb, Some(6_000.0));
    // The same peak the engine computes for these dimensions.
    let windows = ((100_000.0 / ferrum_core_bpt(512)) as usize).saturating_sub(16 + 1) / 16 + 1;
    let engine = TransformerNet::estimate_train_peak_bytes(512, 16, 32, 4, 64, 2, windows, 16, 4)
        .unwrap() as f64
        / (1024.0 * 1024.0);
    let got = r.peak_ram_mb.unwrap();
    assert!((got - engine).abs() / engine < 0.05, "{got} vs {engine}");
}

#[test]
fn a_run_bigger_than_the_free_ram_does_not_fit() {
    let mut p = defaults();
    p.embed_dim = 1024;
    p.hidden_dim = 4096;
    p.num_blocks = 12;
    p.num_heads = 16;
    p.context_len = 512;
    p.batch_size = 64;
    let small = preflight(&p, &hw(Some(1_000)), None);
    assert!(!small.fits_in_ram, "{small:?}");
    assert!(small.peak_ram_mb.unwrap() > small.ram_limit_mb.unwrap());
    // The same job on a machine with plenty of RAM is fine (up to the 16 GiB engine cap).
    let big = preflight(&p, &hw(Some(1_000_000)), None);
    assert_eq!(
        big.fits_in_ram,
        big.peak_ram_mb.unwrap() <= 16.0 * 1024.0,
        "{big:?}"
    );
    // Unknown RAM is never a reason to block.
    assert!(preflight(&p, &hw(None), None).fits_in_ram);
}

#[test]
fn the_llama_cpp_badge_follows_the_vocab_setting() {
    let verdict = |v: usize| {
        let mut p = defaults();
        p.vocab_size = v;
        preflight(&p, &hw(Some(8_000)), None)
    };
    let char_level = verdict(0);
    assert!(!char_level.llama_cpp.runs);
    assert!(char_level.llama_cpp.reason.contains("character-level"));
    assert!(
        char_level.problems.is_empty(),
        "vocab 0 is valid, just not portable"
    );
    assert!(char_level.params.is_some());
    for v in [256, 512, 4096] {
        let r = verdict(v);
        assert!(
            r.llama_cpp.runs && r.llama_cpp.reason.contains("gpt2"),
            "{v}"
        );
    }
    let bad = verdict(100);
    assert!(!bad.llama_cpp.runs);
    assert!(bad.problems.iter().any(|m| m.contains("Vocab must be 0")));
    assert_eq!(bad.params, None, "an invalid form gets no numbers");
}
