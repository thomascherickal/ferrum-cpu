use super::*;

#[test]
fn pulled_chunks_add_up_to_generate() {
    let cases = [
        params(30, 0.0, 0, 1.0, 1.0, 1, &[]),
        params(60, 1.0, 5, 0.9, 1.2, 42, &[]),
        params(40, 0.7, 0, 1.0, 1.0, 5, &["sat", "."]),
        params(0, 0.8, 0, 1.0, 1.0, 5, &[]),
    ];
    for (name, _, mut w) in models() {
        for (i, p) in cases.iter().enumerate() {
            let chunks = pull_all(&mut w, "the cat", p);
            assert!(chunks.iter().all(|c| !c.is_empty()), "{name} case {i}");
            let want = w.generate("the cat", p).unwrap();
            assert_eq!(chunks.concat(), want, "{name} case {i}");
            assert_eq!(w.next_chunk().unwrap(), None, "done stays done");
            let mut rng = Rng::new(p.seed);
            let n = w
                .slm
                .generate_tokens("the cat", p.max_tokens, &p.stop, &p.sampling, &mut rng)
                .unwrap()
                .n_tokens;
            assert_eq!(w.tokens_generated(), n, "{name} case {i}");
        }
    }
}

#[test]
fn cancel_stops_and_a_new_start_replaces_the_run() {
    let (_, _, mut w) = models().remove(0);
    let p = params(50, 0.8, 0, 1.0, 1.0, 3, &[]);
    assert_eq!(w.next_chunk().unwrap(), None, "nothing started");
    w.start("the cat", &p).unwrap();
    let first = w.next_chunk().unwrap().unwrap();
    w.cancel();
    assert_eq!(w.next_chunk().unwrap(), None);
    // Starting again begins from scratch, even over a run in progress.
    w.start("the cat", &p).unwrap();
    assert_eq!(w.next_chunk().unwrap().unwrap(), first);
    w.start("the cat", &p).unwrap();
    let all = std::iter::from_fn(|| w.next_chunk().unwrap()).collect::<String>();
    assert_eq!(all, w.generate("the cat", &p).unwrap());
    // A character-level model rejects a prompt outside its vocabulary at start.
    let (_, _, mut c) = models().pop().unwrap();
    assert!(c.start("Z☃", &p).is_err());
    assert_eq!(c.next_chunk().unwrap(), None);
}

#[test]
fn stop_strings_are_excluded_and_end_generation() {
    let (_, _, w) = models().remove(0);
    let free = w
        .generate("the", &params(60, 0.0, 0, 1.0, 1.0, 0, &[]))
        .unwrap();
    let stop = free.chars().skip(5).take(3).collect::<String>();
    let cut = w
        .generate("the", &params(60, 0.0, 0, 1.0, 1.0, 0, &[&stop]))
        .unwrap();
    assert_eq!(cut, &free[..free.find(&stop).unwrap()]);
}

#[test]
fn score_equals_the_librarys_rolling_logprob() {
    for (name, lib, w) in models() {
        let text = "the cat sat on the mat. the dog";
        let want = lib.score_rolling(text).unwrap().logprob;
        assert_eq!(w.score(text).unwrap(), want, "{name}");
        assert!(w.score(text).unwrap() < 0.0);
    }
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    assert!(TextSlm::from_bytes(b"not a model").is_err());
    assert!(TextSlm::from_bytes(&[]).is_err());
    let bad = |t, k, p, r| GenParams::new(1, t, k, p, r, 0, vec![]).is_err();
    assert!(bad(-1.0, 0, 1.0, 1.0));
    assert!(bad(f32::NAN, 0, 1.0, 1.0));
    assert!(bad(1.0, 0, 1.5, 1.0));
    assert!(bad(1.0, 0, 1.0, 0.0));
    // top_p is (0, 1], as ferrum-serve, the CLI and the GUI.
    assert!(bad(1.0, 0, 0.0, 1.0));
    assert!(bad(1.0, 0, f32::NAN, 1.0));
    assert!(!bad(0.0, 0, 0.01, 1.0));
    assert!(!bad(0.0, 0, 1.0, 1.0));
}

#[test]
fn from_bytes_rejects_a_model_that_is_not_a_text_model() {
    let (_, bytes) = trained(false);
    let (model, norm, mut meta) = ferrum_core::from_bytes(&bytes).unwrap();
    meta.task = ferrum_core::TaskType::Regression;
    let other = ferrum_core::to_bytes(&model, &norm, &meta).unwrap();
    let e = TextSlm::from_bytes(&other).err().unwrap();
    assert!(e.starts_with("not a text model (task "), "{e}");
    assert!(e.ends_with("expected a Ferrum transformer SLM"), "{e}");
}
