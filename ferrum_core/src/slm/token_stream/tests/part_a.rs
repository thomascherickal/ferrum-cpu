use super::*;

#[test]
fn pulled_fragments_equal_generate_tokens_for_every_model_and_budget() {
    let sampled = SamplingParams {
        temperature: 1.0,
        top_k: 6,
        top_p: 0.95,
        repetition_penalty: 1.1,
        ..SamplingParams::default()
    };
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    // (model, prompt, two stop-string sets besides none)
    let cases = [
        (tiny_bpe_slm(), "the c", s(&["a"]), s(&["e ", "t"])),
        (tiny_char_slm(), "ab", s(&["c"]), s(&["b ", "a"])),
        (tiny_eos_slm(), "the c", s(&["a"]), s(&["t."])),
        (
            tiny_utf8_slm(),
            "\u{e9}",
            s(&["\u{fffd}"]),
            s(&["\u{e9}\u{e9}"]),
        ),
    ];
    for (mi, (m, prompt, s1, s2)) in cases.iter().enumerate() {
        for max in [0, 1, 10] {
            // 10 tokens outruns context_len (8): the cache is re-primed on the way.
            for stop in [vec![], s1.clone(), s2.clone()] {
                for (pi, p) in [SamplingParams::default(), sampled.clone()]
                    .iter()
                    .enumerate()
                {
                    let want = m
                        .generate_tokens(prompt, max, &stop, p, &mut Rng::new(9))
                        .unwrap();
                    let (frags, got) = pull(m, prompt, max, &stop, p, 9);
                    assert_eq!(got, want, "model {mi} max {max} stops {stop:?} params {pi}");
                    assert_eq!(frags.concat(), want.text);
                    // Streamed text never contains a stop string.
                    assert!(stop.iter().all(|x| !frags.concat().contains(x.as_str())));
                }
            }
        }
    }
}

#[test]
fn dropping_a_stream_early_leaves_a_prefix_and_the_model_reusable() {
    let m = tiny_bpe_slm();
    let p = SamplingParams::default();
    let full = m
        .generate_tokens("the c", 30, &[], &p, &mut Rng::new(2))
        .unwrap();
    let mut rng = Rng::new(2);
    let mut s = m.token_stream("the c", 30, &[], &p).unwrap();
    let mut seen = String::new();
    for _ in 0..5 {
        seen.push_str(&m.stream_next(&mut s, &mut rng).unwrap().unwrap());
    }
    assert_eq!(s.n_tokens(), 5);
    assert!(!s.is_done());
    assert!(full.text.starts_with(&seen), "{seen:?} vs {:?}", full.text);
    drop(s);
    let again = m
        .generate_tokens("the c", 30, &[], &p, &mut Rng::new(2))
        .unwrap();
    assert_eq!(again, full);
}

#[test]
fn a_model_without_transformer_blocks_cannot_stream() {
    let m = bias_only_slm();
    assert!(m
        .token_stream("a", 5, &[], &SamplingParams::default())
        .is_err());
}

#[test]
fn cancel_before_first_token_returns_seed_only() {
    for m in [tiny_bpe_slm(), tiny_char_slm()] {
        let (p, flag) = cancellable(SamplingParams::default());
        flag.store(true, Ordering::Relaxed);
        let mut rng = Rng::new(4);
        let mut calls = 0;
        let g = m
            .generate_tokens_with("ab", 20, &[], &p, &mut rng, &mut |_| calls += 1)
            .unwrap();
        assert_eq!((g.text.as_str(), g.n_tokens, g.cancelled), ("", 0, true));
        assert_eq!(g.stop_reason, StopReason::MaxTokens);
        assert_eq!(calls, 0, "nothing is streamed");
        assert_eq!(rng.state(), Rng::new(4).state(), "no RNG draw");
    }
}
