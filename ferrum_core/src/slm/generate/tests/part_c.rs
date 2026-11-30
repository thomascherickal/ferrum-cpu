use super::*;

#[test]
fn streamed_text_equals_the_returned_text_and_never_leaks_a_stop() {
    for (slm, prompt) in [(tiny_bpe_slm(), "the cat"), (tiny_char_slm(), "ab")] {
        let seeded = SamplingParams::default();
        for (params, seed) in [(greedy(), 1), (seeded, 4)] {
            let free = slm
                .generate_tokens(prompt, 40, &[], &params, &mut Rng::new(seed))
                .unwrap();
            // No stops, a stop that fires mid-way, one that straddles tokens,
            // one that never completes but whose first byte often appears.
            let mid: String = free.text.chars().skip(5).take(3).collect();
            let first: String = free.text.chars().take(1).chain("#nope".chars()).collect();
            for stops in [
                vec![],
                vec![mid.clone()],
                vec![mid.clone(), "zzzz".to_string()],
                vec![first],
            ] {
                let want = slm
                    .generate_tokens(prompt, 40, &stops, &params, &mut Rng::new(seed))
                    .unwrap();
                let mut frags: Vec<String> = Vec::new();
                let got = slm
                    .generate_tokens_with(
                        prompt,
                        40,
                        &stops,
                        &params,
                        &mut Rng::new(seed),
                        &mut |t| frags.push(t.to_string()),
                    )
                    .unwrap();
                assert_eq!(got, want, "{stops:?}");
                assert_eq!(frags.concat(), want.text, "{stops:?}");
                for f in &frags {
                    assert!(stops.iter().all(|s| !f.contains(s.as_str())), "{f:?}");
                }
            }
        }
    }
}

#[test]
fn streaming_holds_back_only_a_possible_stop_prefix() {
    let slm = tiny_char_slm(); // one char per token
    let p = greedy();
    let free = slm
        .generate_tokens("ab", 12, &[], &p, &mut Rng::new(1))
        .unwrap();
    let stop: String = free.text.chars().skip(4).take(2).collect();
    let mut seen = String::new();
    let mut lag = Vec::new(); // chars produced so far minus chars shown, per call
    let mut n = 0;
    let g = slm
        .generate_tokens_with(
            "ab",
            12,
            std::slice::from_ref(&stop),
            &p,
            &mut Rng::new(1),
            &mut |t| {
                n += 1;
                seen.push_str(t);
                lag.push(n - seen.chars().count() as i64);
            },
        )
        .unwrap();
    assert_eq!(seen, g.text);
    // Per token, at most the first char of the 2-char stop is withheld (the
    // last call is the final flush, which is not a token).
    lag.pop();
    assert!(lag.iter().all(|&l| l <= 1), "{lag:?}");
}

#[test]
fn generate_tokens_zero_budget_returns_empty() {
    let slm = tiny_bpe_slm();
    let g = slm
        .generate_tokens("the cat", 0, &[], &greedy(), &mut Rng::new(1))
        .unwrap();
    assert_eq!(
        g,
        Generation {
            text: String::new(),
            n_tokens: 0,
            stop_reason: StopReason::MaxTokens,
            cancelled: false,
        }
    );
}
