use super::*;

#[test]
fn windows_cover_every_target_once_with_half_a_window_of_history() {
    for (n, w) in [(2, 2), (5, 8), (9, 8), (40, 8), (41, 7), (100, 16)] {
        let plan = plan_windows(n, w, 1);
        let mut next = 1;
        for &(start, first, end) in &plan {
            assert_eq!(first, next, "n={n} w={w}: gap or overlap");
            assert!(end > first && end - start <= w + 1);
            assert!(start == 0 || first - start >= w / 2, "n={n} w={w}");
            next = end;
        }
        assert_eq!(next, n, "n={n} w={w}: all targets covered");
    }
    assert_eq!(
        plan_windows(5, 8, 1),
        vec![(0, 1, 5)],
        "short text: one window"
    );
}

#[test]
fn windows_start_at_the_first_scored_target() {
    assert_eq!(plan_windows(5, 8, 3), vec![(0, 3, 5)]);
    assert_eq!(plan_windows(5, 8, 0), plan_windows(5, 8, 1));
    assert!(plan_windows(5, 8, 5).is_empty());
    // A long prefix: the first window starts half a window before the first target.
    assert_eq!(plan_windows(30, 8, 20), vec![(16, 20, 25), (21, 25, 30)]);
}

#[test]
fn log_prob_is_a_normalised_log_softmax() {
    let logits = [1.0f32, 2.0, 3.0, -1.0];
    let total: f64 = (0..4).map(|t| log_prob(&logits, t).exp()).sum();
    assert!((total - 1.0).abs() < 1e-12, "{total}");
    assert!(log_prob(&[0.0, 0.0], 1) + std::f64::consts::LN_2 < 1e-12);
}
