use super::*;

#[test]
fn streams_bpe_text_corpus_from_disk_and_matches_in_memory_weights() {
    let t = Tmp::new("train_disk_text");
    let text = "the small brown fox and the small cat ".repeat(8);
    let corpus = t.write("c.txt", &text);
    assert!(should_stream_text_corpus(&corpus, 280, 10));
    assert!(!should_stream_text_corpus(&corpus, 0, 10));
    assert!(!should_stream_text_corpus(&corpus, 280, u64::MAX));
    assert!(!should_stream_text_corpus(&t.path("nope.txt"), 280, 10));

    let micro_bpe: Vec<&str> = MICRO
        .iter()
        .copied()
        .filter(|f| *f != "--vocab" && *f != "0")
        .chain(["--vocab", "280"])
        .collect();
    let mem_model = t.path("mem.gguf");
    let disk_model = t.path("disk.gguf");
    let a_mem = args("train", &micro_bpe);
    train_and_save_input(Input::Text(&text), &corpus, &mem_model, &a_mem).unwrap();
    train_and_save_input(
        Input::DiskText(std::path::Path::new(&corpus)),
        &corpus,
        &disk_model,
        &a_mem,
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&mem_model).unwrap(),
        std::fs::read(&disk_model).unwrap()
    );

    // Also test validated DiskText branch.
    let mut val_raw = micro_bpe.clone();
    val_raw.extend_from_slice(&["--val", "0.2"]);
    let a_val = args("train", &val_raw);
    let val_model = t.path("disk_val.gguf");
    train_and_save_input(
        Input::DiskText(std::path::Path::new(&corpus)),
        &corpus,
        &val_model,
        &a_val,
    )
    .unwrap();
    assert!(std::path::Path::new(&val_model).exists());

    // Test cmd_train on disk text with --sample
    std::env::set_var("FERRUM_STREAM_THRESHOLD", "10");
    let mut cmd_raw = vec![corpus.as_str(), disk_model.as_str()];
    cmd_raw.extend_from_slice(&micro_bpe);
    cmd_raw.extend_from_slice(&["--force", "--sample"]);
    train(&cmd_raw).unwrap();
    std::env::remove_var("FERRUM_STREAM_THRESHOLD");
    train(&cmd_raw).unwrap();

    // Coverage for save failure and missing corpus with checkpoint
    let bad_out = &format!("{corpus}/impossible.gguf");
    assert!(train_and_save_input(Input::Text(&text), &corpus, bad_out, &a_mem).is_err());
    assert!(train(&[
        "/dev/null/missing.txt",
        disk_model.as_str(),
        "--checkpoint",
        &t.path("c.ckpt")
    ])
    .is_err());
}
