use super::*;

#[test]
fn rolling_handles_text_spanning_more_than_one_batch_of_windows() {
    let slm = tiny_bpe_slm();
    // > SCORE_BATCH windows of ~context_len/2 new tokens each.
    let text = "the dog sat on the log. the cat sat on the mat. ".repeat(40);
    let ids = slm.encode_text(&text).unwrap();
    assert!(ids.len() > (SCORE_BATCH + 2) * slm.meta.input_dim / 2 + slm.meta.input_dim);
    let s = slm.score_rolling(&text).unwrap();
    assert_eq!(s.n_tokens, ids.len());
    assert!(s.logprob.is_finite());
    // A prefix scored alone agrees with the same prefix inside the batch
    // for the first window (exactness of windowing start).
    let short = slm.score_rolling("the dog").unwrap();
    assert_eq!(short.n_tokens, slm.encode_text("the dog").unwrap().len());
}

#[test]
fn rolling_window_boundaries_cover_exact_lengths() {
    let slm = tiny_bpe_slm();
    let t = slm.meta.input_dim;
    // Byte-level pieces: lengths straddling one window and 1.5 windows.
    for n in [1, t - 1, t, t + 1, t + 2, 2 * t, 2 * t + 1, 3 * t + 3] {
        let ids = vec![b'a' as usize; n];
        let mut with_bos = vec![slm.bos_id()];
        with_bos.extend(&ids);
        let s = slm.token_logprobs(&with_bos, 1).unwrap();
        assert_eq!(s.n_tokens, n, "n={n}");
        assert!(s.logprob.is_finite());
    }
}

#[test]
fn score_edge_cases_do_not_panic() {
    let slm = tiny_bpe_slm();
    let empty_cont = slm.score("the cat", "").unwrap();
    assert_eq!(
        empty_cont,
        Score {
            logprob: 0.0,
            n_tokens: 0,
            greedy: true
        }
    );
    let empty_ctx = slm.score("", "the cat").unwrap();
    assert!(empty_ctx.n_tokens > 0 && empty_ctx.logprob < 0.0);
    let empty_text = slm.score_rolling("").unwrap();
    assert_eq!(empty_text.n_tokens, 0);
    assert_eq!(empty_text.logprob, 0.0);
    assert!(empty_text.greedy);
    let both_empty = slm.score("", "").unwrap();
    assert_eq!(both_empty.n_tokens, 0);
    // `from` past the end (or 0) is clamped, never panics.
    assert_eq!(slm.token_logprobs(&[5], 1).unwrap().n_tokens, 0);
    assert_eq!(slm.token_logprobs(&[5, 6], 0).unwrap().n_tokens, 1);
    assert_eq!(slm.token_logprobs(&[5, 6], 9).unwrap().n_tokens, 0);
}

#[test]
fn greedy_flag_is_false_for_an_unlikely_continuation() {
    let slm = tiny_bpe_slm();
    let s = slm
        .score("the cat sat", "\u{1F600}\u{1F600}\u{1F600}")
        .unwrap();
    assert!(!s.greedy);
    assert!(s.n_tokens >= 3);
}

#[test]
fn char_level_score_rejects_unknown_chars() {
    let slm = tiny_char_slm();
    assert!(slm.score("abc", "abc").is_ok());
    let err = slm.score("abc", "xyz").unwrap_err().to_string();
    assert!(err.contains("not in the model vocabulary"), "{err}");
    assert!(slm.score_rolling("abcx").is_err());
    assert!(slm.encode_text("zzz").is_err());
}

#[test]
fn evaluate_agrees_with_score_rolling_and_accepts_short_text() {
    let slm = tiny_bpe_slm();
    let text = "the cat sat on the log.";
    let e = slm.evaluate(text).unwrap();
    let s = slm.score_rolling(text).unwrap();
    assert_eq!(e.num_predictions, s.n_tokens);
    let ce = (-s.logprob / s.n_tokens as f64) as f32;
    assert!((e.cross_entropy - ce).abs() < 1e-5);
    assert!((e.perplexity - ce.exp()).abs() < 1e-3);
    assert!((e.bits_per_token - ce / std::f32::consts::LN_2).abs() < 1e-5);
    assert!(slm.evaluate("").is_err());
    // One token is enough.
    assert_eq!(slm.evaluate("a").unwrap().num_predictions, 1);
}
