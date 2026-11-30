use super::*;

#[test]
fn evaluate_char_level_errors_on_unknown_chars_and_counts_every_char() {
    let slm = tiny_char_slm();
    let e = slm.evaluate("abcabc").unwrap();
    assert_eq!(e.num_predictions, 6);
    assert!(slm.evaluate("abcz").is_err());
    assert!(slm.evaluate("").is_err());
    // Longer than one window: every char still counted exactly once.
    let long = "abc".repeat(30);
    assert_eq!(slm.evaluate(&long).unwrap().num_predictions, 90);
}

#[test]
fn non_transformer_fallback_scores_every_target() {
    let slm = bias_only_slm();
    let bias = [0.0f64, 1.0, 2.0, 3.0, 4.0];
    let z: f64 = bias.iter().map(|b| b.exp()).sum();
    let lp = |i: usize| bias[i] - z.ln();
    // 6 targets > context 4: covers both the padded and the full-history path.
    let s = slm.score_rolling("eeabcd").unwrap();
    assert_eq!(s.n_tokens, 6);
    let want = lp(4) + lp(4) + lp(0) + lp(1) + lp(2) + lp(3);
    assert!((s.logprob - want).abs() < 1e-4, "{} vs {want}", s.logprob);
    assert!(!s.greedy);
    let all_e = slm.score_rolling("eee").unwrap();
    assert!(all_e.greedy);
    assert_eq!(all_e.n_tokens, 3);
    assert_eq!(slm.score("ab", "e").unwrap().n_tokens, 1);
}
