use super::*;

/// Regression: a save that failed after training left the engine's verbose mode on.
#[cfg(unix)]
#[test]
fn a_failed_save_turns_verbose_off_and_each_precision_saves() {
    let (_app, w) = app();
    let dir = tmp("train_save");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abc abd abe ".repeat(8)).unwrap();
    let train = |model: &std::path::Path, quant: &str, verbose: bool| {
        let mut p = required();
        p["corpusPath"] = json!(corpus);
        p["modelPath"] = json!(model);
        p["quant"] = json!(quant);
        p["verbose"] = json!(verbose);
        call(&w, "train_slm", json!({ "params": p }))
    };
    for quant in ["int8", "int4", "f32"] {
        let m = dir.join(format!("{quant}.gguf"));
        train(&m, quant, false).unwrap();
        let slm = GenerativeSLM::load(m.to_str().unwrap()).unwrap();
        assert_eq!(slm.meta.input_dim, 8, "{quant}");
    }
    let locked = dir.join("locked");
    std::fs::create_dir_all(&locked).unwrap();
    let _restore = crate::test_support::restrict(&locked, 0o500, 0o700);
    let e = train(&locked.join("m.gguf"), "int8", true);
    assert!(_restore.is_none() || msg(&e.unwrap_err()).starts_with("cannot save model "));
    assert!(
        !ferrum_core::is_verbose(),
        "verbose mode outlived the failed job"
    );
    drop(_restore);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn large_bpe_corpus_streams_from_disk_with_and_without_validation() {
    let (_app, w) = app();
    let dir = tmp("train_stream_disk");
    let corpus = dir.join("large.txt");
    let unit = "the quick brown fox jumps over the lazy dog\n";
    let repeats = (ferrum_core::STREAM_CORPUS_THRESHOLD as usize / unit.len()) + 64;
    std::fs::write(&corpus, unit.repeat(repeats)).unwrap();

    for (i, val_frac) in [0.0_f32, 0.2_f32].into_iter().enumerate() {
        let model = dir.join(format!("m{i}.gguf"));
        let mut p = required();
        p["corpusPath"] = json!(corpus);
        p["modelPath"] = json!(model);
        p["vocabSize"] = json!(264);
        p["maxTokens"] = json!(64);
        p["valFraction"] = json!(val_frac);
        let res = call(&w, "train_slm", json!({ "params": p })).unwrap();
        assert_eq!(res["tokenizer"], "byte-level BPE");
        assert!(model.is_file());
    }
    let _ = std::fs::remove_dir_all(dir);
}
