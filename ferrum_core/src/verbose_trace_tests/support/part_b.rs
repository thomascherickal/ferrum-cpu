use super::*;

/// End to end with the narration on: train (validation, resumed checkpoint), score, generate,
/// serialise.
pub(in super::super) fn trace_end_to_end(count: &dyn Fn(&str) -> usize) -> TransformerConfig {
    // End to end: train (with validation and a resumed checkpoint), score, generate,
    // and serialise, with the narration on.
    let dir = std::env::temp_dir().join(format!("ferrum_verbose_{}", std::process::id()));
    let ckpt = dir.join("run.fckp");
    let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(12);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 2,
        batch_size: 4,
        vocab_size: 270,
        checkpoint_path: ckpt.to_string_lossy().into_owned(),
        checkpoint_every: 2,
        tokenizer_path: dir.join("tok.gguf").to_string_lossy().into_owned(),
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(3), |_, _| {})
        .unwrap();
    assert!(ckpt.exists());
    let resumed = TransformerConfig {
        resume: true,
        epochs: 3,
        ..cfg.clone()
    };
    GenerativeSLM::train_transformer_config(&corpus, &resumed, &mut Rng::new(3), |_, _| {})
        .unwrap();
    assert!(count("resumed") >= 1);
    let validated = GenerativeSLM::train_transformer_config_validated(
        &corpus,
        &TransformerConfig {
            resume: false,
            checkpoint_path: String::new(),
            ..cfg.clone()
        },
        1,
        &ValidationConfig::default(),
        &mut Rng::new(3),
        |_| {},
    )
    .unwrap();
    assert!(count("train_validated") >= 1);
    assert!(
        slm.evaluate("the cat sat on the mat.")
            .unwrap()
            .num_predictions
            > 0
    );
    assert!(!slm
        .generate("the cat", 8, 0.8, &mut Rng::new(1))
        .unwrap()
        .is_empty());
    let tied = validated.to_bytes().unwrap();
    assert_eq!(&tied[..4], b"GGUF");
    assert_eq!(&slm.to_bytes_quantized_int4().unwrap()[..4], b"GGUF");
    for (name, save) in [("q8.gguf", 0), ("q4.gguf", 1), ("f32.gguf", 2)] {
        let path = dir.join(name);
        let p = path.to_str().unwrap();
        match save {
            0 => slm.save(p).unwrap(),
            1 => slm.save_int4(p).unwrap(),
            _ => slm.save_f32(p).unwrap(),
        }
        assert!(GenerativeSLM::load(p).is_ok(), "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    cfg
}
