use super::*;

#[test]
fn training_bound_is_compute_limited_when_ram_is_ample() {
    // Modest compute, huge RAM: the memory cap must NOT bind — the reported
    // bound equals the pure compute figure.
    let r = assemble_report(
        "cpu".into(),
        4,
        4,
        u64::MAX,
        1_000_000_000_000_000,
        8e9,
        10.0,
    );
    let compute = train_max_chinchilla(10.0 * 4.0);
    assert!(
        (r.train_chinchilla - compute).abs() < 1.0,
        "should be compute-limited"
    );
}

#[test]
fn load_bound_orders_by_precision() {
    let mem = 8_000_000_000u64;
    let i4 = load_max_params(mem, BPP_INT4);
    let i8 = load_max_params(mem, BPP_INT8);
    let f = load_max_params(mem, BPP_F32);
    assert!(
        i4 > i8 && i8 > f,
        "expected int4 > int8 > f32: {i4} {i8} {f}"
    );
    assert_eq!(load_max_params(0, BPP_INT8), 0.0); // unknown memory → display "—"
}

#[test]
fn load_uses_the_90_percent_fraction() {
    // 10 GB free at int8 (1 B/param) → exactly 9e9 params.
    assert!((load_max_params(10_000_000_000, BPP_INT8) - 9e9).abs() < 1.0);
}

#[test]
fn finetune_range_is_ordered_and_scales() {
    let lo = train_max_on_corpus(100.0, FINETUNE_TOKENS_LO);
    let hi = train_max_on_corpus(100.0, FINETUNE_TOKENS_HI);
    assert!(hi > lo, "smaller corpus must allow more params: {lo} {hi}");
    assert!(train_max_on_corpus(200.0, FINETUNE_TOKENS_LO) > lo);
    assert_eq!(train_max_on_corpus(100.0, 0.0), 0.0); // degenerate corpus
}

#[test]
fn train_max_fixed_unchanged_by_refactor() {
    for &g in &[10.0, 50.0, 400.0] {
        assert_eq!(
            train_max_fixed(g),
            train_max_on_corpus(g, FIXED_TRAIN_TOKENS)
        );
    }
}

#[test]
fn finetune_is_ram_capped_when_ram_is_scarce() {
    // Huge compute, 1 GB free: both range ends collapse to the 16 B/param cap.
    let r = assemble_report(
        "cpu".into(),
        64,
        64,
        2_000_000_000,
        1_000_000_000,
        50e9,
        200.0,
    );
    let cap = 1_000_000_000.0 / TRAIN_BYTES_PER_PARAM;
    assert!(
        (r.finetune_hi - cap).abs() < 1.0,
        "hi not capped: {}",
        r.finetune_hi
    );
    assert!(
        (r.finetune_lo - cap).abs() < 1.0,
        "lo not capped: {}",
        r.finetune_lo
    );
}
