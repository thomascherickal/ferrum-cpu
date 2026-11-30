use super::*;

#[test]
fn cancel_after_k_tokens_returns_k_tokens() {
    for m in [tiny_bpe_slm(), tiny_char_slm()] {
        for k in [1, 3, 7] {
            let (g, streamed, state) = tokens_cancelled_after(&m, "ab", k, &[], 6);
            let want = m
                .generate_tokens("ab", k, &[], &SamplingParams::default(), &mut Rng::new(6))
                .unwrap();
            assert_eq!((g.n_tokens, g.cancelled), (k, true), "k {k}");
            assert_eq!(g.text, want.text, "k {k}");
            assert_eq!(streamed, g.text);
            assert_eq!(state, state_after_draws(6, k), "exactly k draws");
        }
    }
}

#[test]
fn cancel_mid_multibyte_keeps_valid_utf8() {
    // Byte-level model: every token is one byte of a two-byte character.
    let m = tiny_utf8_slm();
    let mut dropped = false;
    for k in 1..=6 {
        let (g, streamed, _) = tokens_cancelled_after(&m, "\u{e9}", k, &[], 3);
        assert!(!g.text.contains('\u{fffd}'), "k {k}: {:?}", g.text);
        assert_eq!(streamed, g.text, "k {k}");
        assert!(g.cancelled);
        dropped |= g.text.len() < g.n_tokens;
    }
    assert!(
        dropped,
        "some cancel landed between the two bytes of a character"
    );
}

#[test]
fn no_cancel_flag_is_bit_identical_to_today() {
    let sampled = SamplingParams {
        temperature: 0.9,
        top_k: 5,
        top_p: 0.9,
        repetition_penalty: 1.2,
        ..SamplingParams::default()
    };
    for m in [tiny_bpe_slm(), tiny_char_slm()] {
        for p in [SamplingParams::default(), sampled.clone()] {
            let (with_flag, _flag) = cancellable(p.clone());
            let (mut a, mut b) = (Rng::new(8), Rng::new(8));
            let want = m.generate_tokens("ab", 70, &[], &p, &mut a).unwrap();
            let got = m
                .generate_tokens("ab", 70, &[], &with_flag, &mut b)
                .unwrap();
            assert_eq!(got, want);
            assert!(!got.cancelled);
            assert_eq!(b.state(), a.state(), "same RNG draws");
        }
    }
}

#[test]
fn a_cancel_drops_held_back_stop_text_and_ends_the_stream() {
    let m = tiny_bpe_slm();
    let stops = vec!["t\u{1}".to_string()]; // every `t` is held back, the stop never lands
    let (p, flag) = cancellable(SamplingParams::default());
    let mut rng = Rng::new(2);
    let mut s = m.token_stream("the c", 60, &stops, &p).unwrap();
    let mut frags = String::new();
    while s.text.len() == s.emitted {
        frags.push_str(&m.stream_next(&mut s, &mut rng).unwrap().unwrap());
    }
    flag.store(true, Ordering::Relaxed);
    let n = s.n_tokens();
    assert_eq!(m.stream_next(&mut s, &mut rng).unwrap(), None);
    assert!(s.is_done());
    assert_eq!(m.stream_next(&mut s, &mut rng).unwrap(), None, "stays done");
    assert_eq!(s.n_tokens(), n, "no token after the cancel");
    let g = s.into_generation();
    assert!(g.cancelled);
    assert_eq!(g.text, frags, "the fragments are the whole text");
    assert!(!g.text.ends_with('t'));
}

#[test]
fn eos_ends_the_stream_with_its_reason() {
    let m = tiny_eos_slm();
    let (_, g) = pull(&m, "ab", 50, &[], &SamplingParams::default(), 1);
    let want = m
        .generate_tokens("ab", 50, &[], &SamplingParams::default(), &mut Rng::new(1))
        .unwrap();
    assert_eq!(g, want);
    assert_eq!(g.stop_reason, StopReason::Eos);
}
