use super::*;

#[test]
fn stream_threshold_is_eight_mib() {
    assert_eq!(STREAM_CORPUS_THRESHOLD, 8 * 1024 * 1024);
}

#[test]
fn train_from_path_is_bit_identical_to_in_memory_training() {
    let f = DiskFixture::new("bit_id");
    let c = cfg();
    let mem = GenerativeSLM::train_transformer_config_threaded(
        &f.corpus,
        &c,
        1,
        &mut Rng::new(42),
        ignore_progress,
    )
    .unwrap();
    let disk = GenerativeSLM::train_transformer_from_path(
        &f.corpus_path,
        &c,
        1,
        &mut Rng::new(42),
        ignore_progress,
    )
    .unwrap();
    assert_eq!(mem.to_bytes().unwrap(), disk.to_bytes().unwrap());
}

#[test]
fn train_from_path_writes_and_reuses_tokenizer_path() {
    let f = DiskFixture::new("tok_reuse");
    let tok_path = f.dir.join("sub").join("tok.gguf");
    let c = TransformerConfig {
        tokenizer_path: tok_path.to_str().unwrap().to_string(),
        ..cfg()
    };
    let first = GenerativeSLM::train_transformer_from_path(
        &f.corpus_path,
        &c,
        1,
        &mut Rng::new(7),
        ignore_progress,
    )
    .unwrap();
    assert!(tok_path.exists(), "tokenizer should be saved on first run");
    let second = GenerativeSLM::train_transformer_from_path(
        &f.corpus_path,
        &c,
        1,
        &mut Rng::new(7),
        ignore_progress,
    )
    .unwrap();
    assert_eq!(first.to_bytes().unwrap(), second.to_bytes().unwrap());
}

#[test]
fn train_from_path_validated_runs_and_cleans_up_temp_file() {
    let f = DiskFixture::new("val");
    let val = ValidationConfig {
        val_fraction: 0.2,
        patience: 1,
    };
    let mut epochs = 0usize;
    let slm = GenerativeSLM::train_transformer_from_path_validated(
        &f.corpus_path,
        &cfg(),
        1,
        &val,
        &mut Rng::new(11),
        |_| epochs += 1,
    )
    .unwrap();
    assert!(epochs >= 1);
    assert!(!slm.meta.tokenizer_state.is_empty());

    let tmp_path = {
        let tmp = TempTokenFile::new(&f.corpus_path);
        std::fs::write(tmp.path(), b"x").unwrap();
        assert!(tmp.path().exists());
        tmp.path().to_path_buf()
    };
    assert!(!tmp_path.exists(), "TempTokenFile must unlink on drop");
}
