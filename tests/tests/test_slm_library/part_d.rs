use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// Multi-threaded (data-parallel) training via the SLM API
// ─────────────────────────────────────────────────────────────────────────────
#[test]
fn test_threaded_training_single_thread_matches_serial_end_to_end() {
    // threads = 1 must reproduce the serial trainer exactly, so a model trained
    // each way generates identical text.
    let corpus = "the calm river flows past green hills and quiet villages near \
        the winding road at dawn while travelers tell stories of distant lands. ";

    let serial =
        GenerativeSLM::train_transformer(corpus, 8, 8, 2, 1, 16, 8, 0.01, 16, 0, &mut Rng::new(7))
            .unwrap();
    let threaded = GenerativeSLM::train_transformer_threaded_with_callback(
        corpus,
        8,
        8,
        2,
        1,
        16,
        8,
        0.01,
        16,
        0,
        1,
        &mut Rng::new(7),
        |_, _| {},
    )
    .unwrap();

    let seed = "the calm river flows past green hills and quiet villages";
    let a = serial.generate(seed, 30, 0.3, &mut Rng::new(42)).unwrap();
    let b = threaded.generate(seed, 30, 0.3, &mut Rng::new(42)).unwrap();
    assert_eq!(a, b, "threads=1 model diverged from serial model");
}

#[test]
fn test_threaded_training_multi_thread_learns() {
    // 4-way data-parallel training must drive the loss down just like serial.
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let mut losses: Vec<f32> = Vec::new();
    let slm = GenerativeSLM::train_transformer_threaded_with_callback(
        corpus,
        4,
        16,
        2,
        1,
        32,
        60,
        0.01,
        16,
        0,
        4,
        &mut Rng::new(7),
        |_, loss| losses.push(loss),
    )
    .unwrap();

    assert!(
        losses.last().unwrap() < &(losses[0] * 0.5),
        "threaded loss did not halve: {} → {}",
        losses[0],
        losses.last().unwrap()
    );
    // The trained model still continues the periodic pattern.
    let out = slm.generate("abca", 12, 0.1, &mut Rng::new(3)).unwrap();
    assert!(out.starts_with("abca"));
    assert!(out.contains("bcabc"), "unexpected generation: {out:?}");
}
