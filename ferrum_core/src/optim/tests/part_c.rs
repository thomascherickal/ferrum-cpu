use super::*;

#[test]
fn cosine_decays_from_base_to_min() {
    let s = LrSchedule::warmup_cosine(0.2, 10, 110); // 100 decay steps
                                                     // Midpoint of decay (step 60) → halfway down for cosine: base/2.
    let mid = s.lr_at(60);
    assert!((mid - 0.1).abs() < 1e-3, "cosine midpoint = {mid}");
    // Reaches min_lr (0) by total_steps and stays there.
    assert!(s.lr_at(110).abs() < 1e-6);
    assert!(s.lr_at(500).abs() < 1e-6);
    // Monotonic non-increasing through the decay phase.
    let mut prev = s.lr_at(10);
    for step in 11..=110 {
        let cur = s.lr_at(step);
        assert!(cur <= prev + 1e-6, "decay not monotonic at {step}");
        prev = cur;
    }
}

#[test]
fn linear_decay_hits_midpoint_and_floor() {
    let s = LrSchedule {
        base_lr: 1.0,
        min_lr: 0.2,
        warmup_steps: 0,
        total_steps: 100,
        decay: LrDecay::Linear,
    };
    // No warmup: step 1 ≈ base (one step into a 100-step linear decay).
    assert!((s.lr_at(1) - 0.992).abs() < 1e-3);
    // Halfway → halfway between base and min.
    let mid = s.lr_at(50);
    assert!((mid - 0.6).abs() < 1e-3, "linear midpoint = {mid}");
    // Floors at min_lr.
    assert!((s.lr_at(100) - 0.2).abs() < 1e-6);
    assert!((s.lr_at(200) - 0.2).abs() < 1e-6);
}

#[test]
fn schedule_clamps_step_below_one() {
    let s = LrSchedule::warmup_linear(0.5, 4, 40);
    // Step 0 is clamped to step 1.
    assert_eq!(s.lr_at(0), s.lr_at(1));
}
