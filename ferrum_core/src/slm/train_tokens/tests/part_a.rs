use super::*;

#[test]
fn train_tokens_auto_threads_match_an_explicit_count() {
    let f = Fixture::new("auto");
    let train = |threads: usize| {
        let mut file = f.open("t.tok.gguf");
        let mut losses = Vec::new();
        let slm = GenerativeSLM::train_transformer_tokens(
            &mut file,
            &f.tok,
            &cfg(),
            threads,
            &mut Rng::new(3),
            |ep, loss| losses.push((ep, loss.to_bits())),
        )
        .unwrap();
        (slm.to_bytes().unwrap(), losses)
    };
    let (auto, auto_losses) = train(0);
    let (explicit, explicit_losses) = train(crate::parallel::num_threads());
    assert_eq!(auto, explicit);
    assert_eq!(auto_losses, explicit_losses);
    assert_eq!(auto_losses.len(), 2);
}

#[test]
fn train_tokens_validated_reports_each_epoch_and_returns_the_best() {
    let f = Fixture::new("val");
    let mut file = f.open("t.tok.gguf");
    let mut epochs = 0usize;
    let slm = GenerativeSLM::train_transformer_tokens_validated(
        &mut file,
        &f.tok,
        &cfg(),
        1,
        &ValidationConfig {
            val_fraction: 0.2,
            patience: 0,
        },
        &mut Rng::new(3),
        |p| epochs = p.epoch,
    )
    .unwrap();
    assert_eq!(epochs, 2);
    assert!(slm
        .evaluate_ids(&f.ids[..20].iter().map(|&i| i as usize).collect::<Vec<_>>())
        .is_ok());
}

#[test]
fn train_tokens_rejects_vocab_mismatch() {
    let f = Fixture::new("mismatch");
    let other =
        ByteBpeTokenizer::train_with_docs("some other text. ".repeat(20).as_str(), 270).unwrap();
    assert_ne!(other.vocab_size(), f.tok.vocab_size());
    let mut file = f.open("t.tok.gguf");
    let e = GenerativeSLM::train_transformer_tokens(
        &mut file,
        &other,
        &cfg(),
        1,
        &mut Rng::new(1),
        ignore_progress,
    )
    .err()
    .expect("must refuse");
    assert!(e.to_string().contains("not the tokenizer"), "{e}");
}

#[test]
fn train_tokens_rejects_a_file_shorter_than_the_context() {
    let f = Fixture::new("short");
    f.write("short.tok.gguf", &f.ids[..8]);
    let mut file = f.open("short.tok.gguf");
    let e = GenerativeSLM::train_transformer_tokens(
        &mut file,
        &f.tok,
        &cfg(),
        1,
        &mut Rng::new(1),
        ignore_progress,
    )
    .err()
    .expect("must refuse");
    assert!(
        e.to_string().contains("more tokens than the context"),
        "{e}"
    );
}
