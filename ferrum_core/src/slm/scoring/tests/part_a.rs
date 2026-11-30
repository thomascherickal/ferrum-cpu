use super::*;

#[test]
fn evaluate_ids_scores_every_id_and_rejects_none() {
    let slm = tiny_bpe_slm();
    assert!(slm.evaluate_ids(&[]).is_err());
    let ids = slm.encode_text("the cat sat").unwrap();
    let e = slm.evaluate_ids(&ids).unwrap();
    assert_eq!(e.num_predictions, ids.len());
}

#[test]
fn score_matches_naive_reference() {
    let slm = tiny_bpe_slm();
    let ctx = "the cat sat on";
    let cont = " the mat.";
    let s = slm.score(ctx, cont).unwrap();
    let ctx_ids = slm.encode_text(ctx).unwrap();
    let all = slm.encode_text(&format!("{ctx}{cont}")).unwrap();
    let want = naive_logprobs(&slm, &all, ctx_ids.len());
    let want_lp: f64 = want.iter().map(|w| w.0).sum();
    assert_eq!(s.n_tokens, all.len() - ctx_ids.len());
    assert!(
        (s.logprob - want_lp).abs() < 1e-4,
        "{} vs {want_lp}",
        s.logprob
    );
    assert_eq!(s.greedy, want.iter().all(|w| w.1));
    assert!(s.logprob < 0.0);
}

#[test]
fn score_moves_trailing_whitespace_into_continuation() {
    let slm = tiny_bpe_slm();
    let a = slm.score("the cat ", "sat").unwrap();
    let b = slm.score("the cat", " sat").unwrap();
    assert_eq!(a, b);
    // Whitespace-only context trims to empty: scored after BOS.
    let ws = slm.score("  \n", "the").unwrap();
    let empty = slm.score("", "  \nthe").unwrap();
    assert_eq!(ws, empty);
    // Whitespace-only continuation is still scored.
    assert!(slm.score("the cat", " ").unwrap().n_tokens >= 1);
}

#[test]
fn score_falls_back_to_separate_encodes_when_joint_differs() {
    let slm = tiny_bpe_slm();
    // "the ca" + "t" merges differently jointly than the context alone, so
    // the joint encoding does not start with the context's ids.
    let ctx_ids = slm.encode_text("the ca").unwrap();
    let joint = slm.encode_text("the cat").unwrap();
    assert!(!joint.starts_with(&ctx_ids), "premise of this test");
    let s = slm.score("the ca", "t").unwrap();
    let mut ids = ctx_ids.clone();
    ids.extend(slm.encode_text("t").unwrap());
    let want = naive_logprobs(&slm, &ids, ctx_ids.len());
    assert_eq!(s.n_tokens, want.len());
    let want_lp: f64 = want.iter().map(|w| w.0).sum();
    assert!((s.logprob - want_lp).abs() < 1e-4);
}

#[test]
fn rolling_scores_each_token_once_across_windows() {
    let slm = tiny_bpe_slm();
    let text = "the dog sat on the log. the cat sat on the mat. ".repeat(4);
    let ids = slm.encode_text(&text).unwrap();
    assert!(
        ids.len() > 5 * slm.meta.input_dim,
        "text must span many windows"
    );
    let s = slm.score_rolling(&text).unwrap();
    assert_eq!(s.n_tokens, ids.len());
    let mut with_bos = vec![slm.bos_id()];
    with_bos.extend(&ids);
    // The reference sees at most context_len tokens of history, the windowed
    // scorer at least context_len/2, so only the first window is exact.
    let t = slm.meta.input_dim;
    let naive_first: f64 = naive_logprobs(&slm, &with_bos[..t + 1], 1)
        .iter()
        .map(|w| w.0)
        .sum();
    let first = slm.score_rolling_prefix_for_test(&with_bos[..t + 1]);
    assert!((first - naive_first).abs() < 1e-4);
    assert!(s.logprob.is_finite() && s.logprob < 0.0);
    // Mean per-token loss is in a sane range (not the 1e-12 clamp).
    assert!(-s.logprob / (s.n_tokens as f64) < 20.0);
}
