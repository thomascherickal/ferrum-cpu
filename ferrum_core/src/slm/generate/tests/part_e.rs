use super::*;

#[test]
fn generate_tokens_stops_at_eos() {
    let slm = tiny_eos_slm();
    let g = slm
        .generate_tokens("the cat", 60, &[], &greedy(), &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Eos, "{g:?}");
    assert!(g.n_tokens < 60);
    assert!(!g.text.contains("endoftext"));
}

#[test]
fn generate_tokens_accepts_prompt_longer_than_context() {
    let slm = tiny_bpe_slm();
    let long = "the dog sat on the log. ".repeat(10);
    let p = greedy();
    let g = slm
        .generate_tokens(&long, 30, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.n_tokens, 30);
    let empty = slm
        .generate_tokens("", 5, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(empty.n_tokens, 5);
    // Generation beyond several cache windows re-primes without error.
    let far = slm
        .generate_tokens("the", 100, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(far.n_tokens, 100);
}

#[test]
fn generate_tokens_flushes_incomplete_utf8_at_budget() {
    let slm = tiny_utf8_slm();
    let p = greedy();
    let full = slm
        .generate_tokens("\u{e9}", 4, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(full.text, "\u{e9}\u{e9}", "premise: model learned the char");
    // An odd budget ends mid-character: the dangling lead byte is flushed
    // lossily instead of being dropped.
    let odd = slm
        .generate_tokens("\u{e9}", 3, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(odd.text, "\u{e9}\u{fffd}");
    // A multi-byte stop string straddles two byte tokens.
    let stopped = slm
        .generate_tokens("\u{e9}", 8, &["\u{e9}".into()], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(stopped.stop_reason, StopReason::Stop);
    assert_eq!(stopped.text, "");
    let late = slm
        .generate_tokens("\u{e9}", 8, &["\u{e9}\u{e9}".into()], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(late.stop_reason, StopReason::Stop);
    assert_eq!(late.text, "");
}

/// Regression (deferred minor): a stop string completed only by the bytes
/// flushed at the end of the budget (a dangling lead byte becomes U+FFFD)
/// was never checked.
#[test]
fn generate_tokens_checks_stops_against_the_flushed_tail() {
    let slm = tiny_utf8_slm();
    let p = greedy();
    let stops = ["\u{fffd}".to_string()];
    let g = slm
        .generate_tokens("\u{e9}", 3, &stops, &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Stop);
    assert_eq!(g.text, "\u{e9}");
    assert_eq!(g.n_tokens, 3);
    // Same budget without the stop still flushes the lossy tail.
    let plain = slm
        .generate_tokens("\u{e9}", 3, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(plain.text, "\u{e9}\u{fffd}");
    assert_eq!(plain.stop_reason, StopReason::MaxTokens);
    // A non-matching stop leaves the flushed text alone.
    let other = slm
        .generate_tokens("\u{e9}", 3, &["zz".into()], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(other.text, "\u{e9}\u{fffd}");
}
