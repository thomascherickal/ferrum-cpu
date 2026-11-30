use super::*;

#[test]
fn stop_strings_end_generation_and_are_not_in_the_text() {
    let slm = tiny_bpe();
    let mut p = gen_params("the ");
    p.temp = 0.0;
    let full = generate_with_gui(&slm, &p).0;
    let cont: Vec<char> = full.chars().skip(4).collect();
    assert!(cont.len() > 12, "{full:?}");
    let stop: String = cont[8..10].iter().collect();
    p.stop = vec!["".into(), stop.clone()]; // the empty line is ignored
    let (out, streamed) = generate_with_gui(&slm, &p);
    let at = full[4..].find(&stop).unwrap();
    assert_eq!(out, format!("the {}", &full[4..][..at]));
    assert!(!streamed.contains(&stop));
    assert_eq!(format!("the {streamed}"), out);
}

#[test]
fn stop_escapes_and_validation() {
    let raw = |s: &str| vec![s.to_string()];
    assert_eq!(parse_stops(&raw("a\\nb")), vec!["a\nb"]);
    assert_eq!(parse_stops(&raw("\\t.")), vec!["\t."]);
    assert_eq!(parse_stops(&raw("c:\\\\x")), vec!["c:\\x"]);
    assert_eq!(parse_stops(&raw("\\q")), vec!["\\q"]);
    assert_eq!(parse_stops(&raw("end\\")), vec!["end\\"]);
    assert!(parse_stops(&raw("")).is_empty());

    assert!(sampling_from(0.0, 0, 1.0, 1.0).is_ok());
    for (t, p, r, word) in [
        (-0.1, 1.0, 1.0, "temperature"),
        (f32::NAN, 1.0, 1.0, "temperature"),
        (0.5, 1.5, 1.0, "top-p"),
        (0.5, -0.1, 1.0, "top-p"),
        (0.5, 0.0, 1.0, "top-p"),
        (0.5, f32::NAN, 1.0, "top-p"),
        (0.5, 1.0, 0.0, "repetition"),
    ] {
        let e = sampling_from(t, 0, p, r).unwrap_err();
        assert!(e.contains(word), "{e}");
    }
}

#[test]
fn a_cancelled_generation_returns_the_text_so_far_for_both_paths() {
    let slm = tiny_bpe();
    for max_tokens in [0usize, 30] {
        let mut p = gen_params("the ");
        p.temp = 0.0;
        p.max_tokens = max_tokens;
        let (full, _) = generate_with_gui(&slm, &p);
        let polls = std::cell::Cell::new(0);
        let mut streamed = String::new();
        let (part, stopped) = run_generation(
            &slm,
            &p,
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 3
            },
            &mut |f| streamed.push_str(f),
        )
        .unwrap();
        assert!(stopped, "max_tokens {max_tokens}");
        assert_eq!(part, format!("the {streamed}"));
        assert!(
            full.starts_with(&part) && part.len() < full.len(),
            "{part:?} vs {full:?}"
        );
    }
    // A cancel that never comes changes nothing; other panics still propagate.
    let r = std::panic::catch_unwind(|| {
        let mut p = gen_params("the ");
        p.temp = 0.0;
        run_generation(&tiny_bpe(), &p, &|| false, &mut |_| panic!("boom"))
    });
    assert!(r.is_err());
}
