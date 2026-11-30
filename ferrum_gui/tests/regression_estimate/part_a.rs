use super::*;

#[test]
fn tiny_training_estimate_matches_the_measured_wall_time() {
    let d = dir("train");
    let corpus = corpus_3kb();
    let path = d.0.join("c.txt");
    std::fs::write(&path, &corpus).unwrap();
    let path = path.to_string_lossy().into_owned();
    let mut previous = 0.0;
    for epochs in [1usize, 30] {
        let t = Instant::now();
        GenerativeSLM::train_transformer_config_threaded(
            &corpus,
            &cfg(epochs),
            1,
            &mut Rng::new(1),
            |_, _| {},
        )
        .unwrap();
        let measured = t.elapsed().as_secs_f64();
        let est = estimate_now(JobKind::Train, train_params(&path, epochs), None);
        assert_in_band(&format!("train {epochs} epoch(s)"), secs(&est), measured);
        assert!(est.fits_in_ram);
        assert!(secs(&est) > previous, "more epochs must estimate longer");
        previous = secs(&est);
    }
}

#[test]
fn tiny_generate_evaluate_and_clean_estimates_match() {
    let d = dir("gen");
    let corpus = corpus_3kb();
    let slm = GenerativeSLM::train_transformer_config_threaded(
        &corpus,
        &cfg(2),
        1,
        &mut Rng::new(1),
        |_, _| {},
    )
    .unwrap();
    let model = d.0.join("m.gguf").to_string_lossy().into_owned();
    slm.save(&model).unwrap();
    let loaded = GenerativeSLM::load(&model).unwrap();

    let t = Instant::now();
    loaded
        .generate("the quick", 1500, 0.8, &mut Rng::new(2))
        .unwrap();
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::Generate,
        JobParams {
            model_path: model.clone(),
            num_chars: 1500,
            ..JobParams::default()
        },
        None,
    );
    assert_in_band("generate 1500 chars", secs(&est), measured);

    let heldout: String = corpus.repeat(20);
    let t = Instant::now();
    loaded.evaluate(&heldout).unwrap();
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::Evaluate,
        JobParams {
            model_path: model,
            text_chars: heldout.len(),
            ..JobParams::default()
        },
        None,
    );
    assert_in_band("evaluate 60 KB", secs(&est), measured);

    let big = TEXT.repeat(20_000); // ~1.6 MB
    let opts = ferrum_core::CleanOptions::default();
    let t = Instant::now();
    ferrum_core::clean_corpus(&big, &opts);
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::CleanText,
        JobParams {
            text_chars: big.len(),
            ..JobParams::default()
        },
        None,
    );
    assert_in_band("clean 1.6 MB", secs(&est), measured);
}
