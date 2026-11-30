use super::*;

#[test]
fn cli_generate_stops_at_eos() {
    let d = tmp("eosgen");
    let corpus = d.join("c.txt");
    let docs: Vec<String> = (0..30)
        .map(|i| format!("The cat sat on mat {}.", i % 4))
        .collect();
    std::fs::write(&corpus, docs.join("\n<|endoftext|>\n")).unwrap();
    let model = d.join("m.gguf");
    let out = tt(&[
        "train",
        corpus.to_str().unwrap(),
        model.to_str().unwrap(),
        "--epochs",
        "18",
        "--context",
        "16",
        "--embed",
        "16",
        "--heads",
        "2",
        "--blocks",
        "1",
        "--hidden",
        "32",
        "--vocab",
        "280",
        "--lr",
        "0.02",
        "--batch",
        "8",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let g = tt(&[
        "generate",
        model.to_str().unwrap(),
        "The cat sat on mat",
        "--temp",
        "0",
        "--chars",
        "400",
    ]);
    assert!(g.status.success());
    let text = String::from_utf8_lossy(&g.stdout);
    assert!(!text.contains("endoftext"), "{text}");
    assert!(
        text.trim().len() < 60,
        "generation should stop at the document end, got {} chars: {text}",
        text.trim().len()
    );
}

#[test]
fn char_level_train_warns_that_runtimes_cannot_load_it_but_bpe_does_not() {
    let d = tmp("warn_char");
    let out = tiny_train(&d, &["--vocab", "0"]);
    assert!(out.status.success());
    let e = stderr(&out);
    assert_eq!(e.matches("warning:").count(), 1, "{e}");
    assert!(e.contains("--vocab 1024") && e.contains("llama.cpp"), "{e}");
    // The plain file still loads back in Ferrum.
    let m = d.join("m.bin");
    assert!(tt(&["info", m.to_str().unwrap()]).status.success());

    let d = tmp("warn_bpe");
    let out = tiny_train(&d, &["--vocab", "300"]);
    assert!(out.status.success());
    assert!(!stderr(&out).contains("warning:"), "{}", stderr(&out));
}
