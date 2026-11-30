use super::*;

#[test]
fn commands_check_their_arguments_first() {
    assert!(err(cmd_run(&args("run", &["c.txt", "m.gguf"])))
        .starts_with("usage: train_transformer run "));
    assert!(err(cmd_generate(&args("generate", &["m.gguf"])))
        .starts_with("usage: train_transformer generate "));
    let e = err(cmd_generate(&args(
        "generate",
        &["/nonexistent/m.gguf", "hi", "--temp", "-1"],
    )));
    assert!(
        e.contains("--temp"),
        "sampling flags fail before the load: {e}"
    );
    let e = err(cmd_generate(&args(
        "generate",
        &["/nonexistent/m.gguf", "hi"],
    )));
    assert!(
        e.starts_with("cannot load model /nonexistent/m.gguf"),
        "{e}"
    );
    let e = err(cmd_run(&args(
        "run",
        &["c.txt", "m.gguf", "hi", "--top-p", "2"],
    )));
    assert!(e.contains("--top-p"), "{e}");
    let e = err(cmd_run(&args(
        "run",
        &["c.txt", "m.gguf", "hi", "--resume", "/nonexistent/x.fckp"],
    )));
    assert!(e.contains("does not exist"), "{e}");
}

#[test]
fn run_refuses_a_token_file_and_reuses_an_existing_model() {
    let t = Tmp::new("generate_run");
    let model = micro_model(&t, "m.gguf");
    let before = std::fs::read(&model).unwrap();
    // A GGUF as the corpus is a token file: `run` needs text.
    let e = err(cmd_run(&args("run", &[&model, &t.path("x.gguf"), "ab"])));
    assert!(e.contains("is a token file"), "{e}");
    let corpus = t.write("c.txt", "abc abd abe ".repeat(8));
    cmd_run(&args("run", &[&corpus, &model, "ab", "--chars", "5"])).unwrap();
    cmd_run(&args(
        "run",
        &[&corpus, &model, "ab", "--chars", "5", "--stream"],
    ))
    .unwrap();
    assert_eq!(
        std::fs::read(&model).unwrap(),
        before,
        "an existing model is loaded, not retrained"
    );
    cmd_generate(&args(
        "generate",
        &[&model, "a", "b", "--chars", "3", "--stream"],
    ))
    .unwrap();

    let disk_model = t.path("disk_run.gguf");
    std::env::set_var("FERRUM_STREAM_THRESHOLD", "10");
    cmd_run(&args(
        "run",
        &[&corpus, &disk_model, "ab", "--vocab", "280", "--chars", "5"],
    ))
    .unwrap();
    std::env::remove_var("FERRUM_STREAM_THRESHOLD");
    assert!(std::path::Path::new(&disk_model).exists());
}

#[test]
fn generate_text_is_seeded_and_streaming_returns_the_same_text() {
    let t = Tmp::new("generate_text");
    let slm = GenerativeSLM::load(&micro_model(&t, "m.gguf")).unwrap();
    for path in [
        vec!["--chars", "12", "--gen-seed", "5"],
        vec!["--max-tokens", "12", "--gen-seed", "5"],
    ] {
        let a = text(&slm, &path);
        assert!(a.starts_with("ab") && a.len() > 2, "{a:?}");
        assert_eq!(a, text(&slm, &path), "same --gen-seed, same text");
        let mut streamed = path.clone();
        streamed.push("--stream");
        assert_eq!(text(&slm, &streamed), a, "{path:?}");
    }
}
