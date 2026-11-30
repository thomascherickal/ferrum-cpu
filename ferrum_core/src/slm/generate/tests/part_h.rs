use super::*;

/// Every generation entry point survives every odd sampling knob and seed shape.
#[test]
fn generation_matrix_never_panics_and_honours_budgets() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let temps = [0.0, 1e-9, 1.0, 50.0, inf, nan, -1.0];
    let top_ks = [0usize, 1, 3, 10_000, usize::MAX];
    let top_ps = [0.0f32, 0.5, 1.0, 2.0, -1.0, nan];
    let reps = [0.0f32, -1.0, 1.0, 1.5, nan, inf];
    for (name, slm, long_seed) in [
        ("bpe", tiny_bpe_slm(), "the dog sat on the log. ".repeat(10)),
        ("char", tiny_char_slm(), "abc abc\n".repeat(10)),
    ] {
        let seeds = ["", "a", "ab", long_seed.as_str()];
        let mut rng = Rng::new(9);
        let mut case = 0usize;
        for &t in &temps {
            for &k in &top_ks {
                for &p in &top_ps {
                    for &r in &reps {
                        case += 1;
                        // Thin the 7*5*6*6 grid deterministically but keep every value hit.
                        if !(case.is_multiple_of(7) || k == 3 && p == 0.5 && r == 1.5) {
                            continue;
                        }
                        let params = SamplingParams {
                            temperature: t,
                            top_k: k,
                            top_p: p,
                            repetition_penalty: r,
                            ..SamplingParams::default()
                        };
                        for seed in seeds {
                            for n in [0usize, 1, 5] {
                                let ctx = format!("{name} {params:?} seed={seed:?} n={n}");
                                let out =
                                    slm.generate_with(seed, n, &params, &mut rng).expect(&ctx);
                                assert!(out.starts_with(seed), "{ctx}: {out:?}");
                                assert!(
                                    out.chars().count() <= seed.chars().count() + n,
                                    "{ctx}: {out:?}"
                                );
                                let g = slm
                                    .generate_tokens(
                                        seed,
                                        n,
                                        &["a".into(), "".into()],
                                        &params,
                                        &mut rng,
                                    )
                                    .expect(&ctx);
                                assert!(g.n_tokens <= n, "{ctx}: {g:?}");
                                if n == 0 {
                                    assert_eq!(g.stop_reason, StopReason::MaxTokens, "{ctx}");
                                    assert!(g.text.is_empty(), "{ctx}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn char_level_empty_seed_generates_like_the_token_path() {
    let slm = tiny_char_slm();
    let p = SamplingParams::with_temperature(0.0);
    let streamed = std::cell::RefCell::new(String::new());
    let out = slm
        .generate_stream_with("", 12, &p, &mut Rng::new(1), |f| {
            streamed.borrow_mut().push_str(f)
        })
        .unwrap();
    assert_eq!(out.chars().count(), 12, "{out:?}");
    assert_eq!(*streamed.borrow(), out);
    // Same greedy text as the token-budgeted path, which also starts from token 0.
    let g = slm
        .generate_tokens("", 12, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.text, out);
    // A zero budget returns the (empty) seed untouched.
    assert_eq!(slm.generate_with("", 0, &p, &mut Rng::new(1)).unwrap(), "");
}
