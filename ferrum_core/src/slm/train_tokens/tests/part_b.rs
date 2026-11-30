use super::*;

#[test]
fn train_tokens_validated_rejects_bad_splits_and_an_absurd_context() {
    let f = Fixture::new("badsplit");
    let run = |cfg: &TransformerConfig, fraction: f32| {
        let mut file = f.open("t.tok.gguf");
        GenerativeSLM::train_transformer_tokens_validated(
            &mut file,
            &f.tok,
            cfg,
            1,
            &ValidationConfig {
                val_fraction: fraction,
                patience: 0,
            },
            &mut Rng::new(1),
            ignore_validation,
        )
        .err()
        .expect("must fail")
        .to_string()
    };
    assert!(run(&cfg(), 0.0).contains("open interval"));
    assert!(run(&cfg(), 1.0).contains("open interval"));
    assert!(run(&cfg(), 0.999).contains("lower --val"));
    let big: Vec<u32> = f.ids.iter().copied().cycle().take(150_000).collect();
    f.write("big.tok.gguf", &big);
    let huge = TransformerConfig {
        context_len: 100_000,
        ..cfg()
    };
    let mut file = f.open("big.tok.gguf");
    let e = GenerativeSLM::train_transformer_tokens_validated(
        &mut file,
        &f.tok,
        &huge,
        1,
        &ValidationConfig {
            val_fraction: 0.1,
            patience: 0,
        },
        &mut Rng::new(1),
        ignore_validation,
    )
    .err()
    .expect("must refuse")
    .to_string();
    assert!(e.contains("training would need"), "{e}");
}
