use super::*;

#[test]
fn load_or_train_trains_once_then_loads_from_disk() {
    let path = temp_model_path("load_or_train");
    let path_str = path.to_str().unwrap();
    let cfg = tiny_config();

    // First call: no file on disk → trains and saves.
    let mut rng = Rng::new(5);
    let mut first_epochs = 0usize;
    let (_slm, loaded) = GenerativeSLM::load_or_train(path_str, CORPUS, &cfg, &mut rng, |_, _| {
        first_epochs += 1;
    })
    .unwrap();
    assert!(!loaded, "first call must train, not load");
    assert_eq!(first_epochs, cfg.epochs);
    assert!(path.exists(), "model file must be written after training");

    // Second call: file exists → loads, never invokes the training callback.
    let mut rng2 = Rng::new(6);
    let mut second_epochs = 0usize;
    let (reloaded, loaded2) =
        GenerativeSLM::load_or_train(path_str, CORPUS, &cfg, &mut rng2, |_, _| {
            second_epochs += 1;
        })
        .unwrap();
    assert!(loaded2, "second call must load from disk");
    assert_eq!(second_epochs, 0, "loading must not retrain");
    assert_eq!(reloaded.meta.task, TaskType::TransformerSLM);

    // The cached model still generates.
    let out = reloaded
        .generate("the quick", 10, 0.8, &mut Rng::new(7))
        .unwrap();
    assert!(out.starts_with("the quick"));

    let _ = std::fs::remove_file(&path);
}

// ─────────────────────────────────────────────────────────────────────────────
// Byte-level BPE tokenizer integration
// ─────────────────────────────────────────────────────────────────────────────
#[test]
fn bpe_config_trains_qat_model_and_embeds_tokenizer() {
    // BPE training must produce a QAT model whose metadata carries the merge
    // list, a ≥256 token vocabulary, and an empty character class list.
    let mut rng = Rng::new(101);
    let cfg = tiny_bpe_config();
    let slm =
        GenerativeSLM::train_transformer_config(BPE_CORPUS, &cfg, &mut rng, |_, _| {}).unwrap();

    assert_eq!(slm.meta.task, TaskType::TransformerSLM);
    assert!(
        !slm.meta.tokenizer_state.is_empty(),
        "BPE merge list must be stored"
    );
    assert!(
        slm.meta.output_dim >= 256,
        "BPE vocab is at least the 256-byte base"
    );
    assert!(
        slm.meta.output_dim <= cfg.vocab_size,
        "vocab must not exceed the requested size"
    );
    assert!(
        slm.meta.class_names.is_empty(),
        "BPE models decode via the tokenizer, not class_names"
    );
}

#[test]
fn bpe_model_generates_and_preserves_seed() {
    let mut rng = Rng::new(202);
    let slm = GenerativeSLM::train_transformer_config(
        BPE_CORPUS,
        &tiny_bpe_config(),
        &mut rng,
        |_, _| {},
    )
    .unwrap();

    // num_chars counts characters even though generation runs over tokens.
    let seed = "the quick brown fox";
    let out = slm.generate(seed, 20, 0.8, &mut Rng::new(7)).unwrap();
    assert!(
        out.starts_with(seed),
        "seed must round-trip through the tokenizer: {out:?}"
    );
    assert!(
        out.chars().count() >= seed.chars().count() + 20,
        "expected at least {} chars, got {}",
        seed.chars().count() + 20,
        out.chars().count()
    );
}
