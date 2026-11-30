use super::*;

#[test]
fn a_set_cancel_flag_returns_the_seed_and_draws_nothing_in_every_loop() {
    for (i, m) in every_loop().iter().enumerate() {
        let (p, flag) = cancellable(SamplingParams::default());
        flag.store(true, Ordering::Relaxed);
        let mut rng = Rng::new(4);
        let mut calls = 0;
        let out = m
            .generate_stream_with("ab", 30, &p, &mut rng, |_| calls += 1)
            .unwrap();
        assert_eq!(out, "ab", "loop {i}");
        assert_eq!(calls, 0, "loop {i}");
        assert_eq!(rng.state(), Rng::new(4).state(), "loop {i}");
        // `generate_with` and the stop-string path go through the same loops.
        assert_eq!(
            m.generate_with("ab", 30, &p, &mut Rng::new(4)).unwrap(),
            "ab"
        );
        assert_eq!(
            m.generate_until("ab", 30, "zz", &p, &mut Rng::new(4))
                .unwrap(),
            "ab"
        );
    }
}

#[test]
fn a_cancel_after_k_fragments_stops_every_loop_after_k_tokens() {
    for (i, m) in every_loop().iter().enumerate() {
        let k = 3;
        let (p, flag) = cancellable(SamplingParams::default());
        let mut rng = Rng::new(6);
        let (mut calls, mut streamed) = (0, String::new());
        let out = m
            .generate_stream_with("ab", 200, &p, &mut rng, |f| {
                streamed.push_str(f);
                calls += 1;
                if calls == k {
                    flag.store(true, Ordering::Relaxed);
                }
            })
            .unwrap();
        assert_eq!(calls, k, "loop {i}");
        assert_eq!(out, format!("ab{streamed}"), "loop {i}: the text so far");
        assert!(!out.contains('\u{fffd}'), "loop {i}");
        // ASCII models: one fragment per token, one draw per token.
        assert_eq!(rng.state(), state_after_draws(6, k), "loop {i}");
        let full = m
            .generate_stream_with(
                "ab",
                200,
                &SamplingParams::default(),
                &mut Rng::new(6),
                |_| {},
            )
            .unwrap();
        assert!(full.starts_with(&out) && full.len() > out.len(), "loop {i}");
    }
}

#[test]
fn an_unset_cancel_flag_changes_no_loop() {
    for (i, m) in every_loop().iter().enumerate() {
        let p = SamplingParams {
            temperature: 0.9,
            top_k: 4,
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        };
        let (with_flag, _flag) = cancellable(p.clone());
        let (mut a, mut b) = (Rng::new(3), Rng::new(3));
        let want = m.generate_with("ab", 80, &p, &mut a).unwrap();
        assert_eq!(
            m.generate_with("ab", 80, &with_flag, &mut b).unwrap(),
            want,
            "loop {i}"
        );
        assert_eq!(a.state(), b.state(), "loop {i}");
    }
}
