use super::*;

#[test]
fn gen_params_new_fields_default_to_the_old_behaviour() {
    let p = gen_params("x");
    assert_eq!((p.top_k, p.top_p, p.rep_penalty), (0, 1.0, 1.0));
    assert_eq!((p.max_tokens, p.stop.len()), (0, 0));
}

#[test]
fn character_path_equals_the_library_and_streams_the_continuation() {
    let slm = tiny_bpe();
    let p = gen_params("the quick");
    let (out, streamed) = generate_with_gui(&slm, &p);
    let want = slm
        .generate_with(
            "the quick",
            60,
            &SamplingParams::with_temperature(0.8),
            &mut Rng::new(5),
        )
        .unwrap();
    assert_eq!(out, want);
    assert_eq!(format!("the quick{streamed}"), out);
}

#[test]
fn token_path_equals_generate_tokens_for_every_sampling_control() {
    let slm = tiny_bpe();
    let mut p = gen_params("the ");
    p.temp = 0.9;
    p.top_k = 5;
    p.top_p = 0.9;
    p.rep_penalty = 1.2;
    p.max_tokens = 25;
    let (out, streamed) = generate_with_gui(&slm, &p);
    let params = SamplingParams {
        temperature: 0.9,
        top_k: 5,
        top_p: 0.9,
        repetition_penalty: 1.2,
        ..SamplingParams::default()
    };
    let g = slm
        .generate_tokens("the ", 25, &[], &params, &mut Rng::new(5))
        .unwrap();
    assert_eq!(out, format!("the {}", g.text));
    assert_eq!(streamed, g.text);
    assert!(g.n_tokens <= 25);
    // Without max_tokens the character budget doubles as the token budget (as in the CLI).
    let mut q = gen_params("the ");
    q.stop = vec!["zzzz-never".into()];
    let g = slm
        .generate_tokens(
            "the ",
            60,
            &["zzzz-never".to_string()],
            &SamplingParams::with_temperature(0.8),
            &mut Rng::new(5),
        )
        .unwrap();
    assert_eq!(generate_with_gui(&slm, &q).0, format!("the {}", g.text));
}

#[test]
fn temperature_zero_is_exact_argmax_whatever_the_seed() {
    let slm = tiny_bpe();
    let mut p = gen_params("the ");
    p.temp = 0.0;
    p.gen_seed = Some(1);
    let a = generate_with_gui(&slm, &p).0;
    p.gen_seed = Some(999);
    let b = generate_with_gui(&slm, &p).0;
    p.gen_seed = None; // time-seeded: still identical
    let c = generate_with_gui(&slm, &p).0;
    assert_eq!(a, b);
    assert_eq!(a, c);
    let want = slm
        .generate_with(
            "the ",
            60,
            &SamplingParams::with_temperature(0.0),
            &mut Rng::new(0),
        )
        .unwrap();
    assert_eq!(a, want);
}
