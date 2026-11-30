use super::*;

#[test]
fn resume_from_an_epoch_checkpoint_finishes_the_run() {
    let e = Env::new("resume");
    // The reference: three epochs in one go (its checkpoint gives the step count).
    let full_ck = e.s("full.fckp");
    e.train("full.gguf", &["--vocab", "300", "--checkpoint", &full_ck]);
    // One epoch with a checkpoint, then continue to epoch three from it.
    let ck = e.s("ck.fckp");
    e.train(
        "part.gguf",
        &["--vocab", "300", "--epochs", "1", "--checkpoint", &ck],
    );
    assert!(e.p("ck.fckp").is_file());
    let out = e.train("resumed.gguf", &["--vocab", "300", "--resume", &ck]);
    assert!(out.contains("epoch     3/3"), "{out}");
    let resumed = e.s("resumed.gguf");
    assert!(perplexity(&e.eval_json(&resumed, &[])) < VOCAB);
    assert!(!generate(&resumed, &["--temp", "0", "--max-tokens", "5"]).is_empty());
    // At an epoch boundary no batch is replayed, so the result equals the uninterrupted run.
    assert_eq!(sha(&e.p("full.gguf")), sha(&e.p("resumed.gguf")));

    // Mid-epoch: a token budget stops the run after N / 2 + 3 of its N steps; the resumed run
    // replays the rest of that epoch's window order and ends on the same bytes.
    let n: u64 = info_field(&full_ck, "Step").parse().unwrap();
    let stop = n / 2 + 3;
    let mid = e.s("mid.fckp");
    // Batch 16 x context 16 tokens per step.
    let budget = (stop * 16 * 16).to_string();
    // Stride 1 makes the three epochs equal (N / 3 steps each, so N divides by 3); a stop that
    // is not a multiple of N / 3 then falls strictly inside an epoch.
    assert_eq!(n % 3, 0, "three equal epochs: {n} steps");
    assert_ne!(stop % (n / 3), 0, "the stop must fall inside an epoch");
    e.train(
        "mid.gguf",
        &["--vocab", "300", "--checkpoint", &mid, "--tokens", &budget],
    );
    assert_eq!(info_field(&mid, "Step"), stop.to_string());
    let out = e.train("mid_resumed.gguf", &["--vocab", "300", "--resume", &mid]);
    assert!(out.contains("epoch     3/3"), "{out}");
    assert_eq!(sha(&e.p("full.gguf")), sha(&e.p("mid_resumed.gguf")));
}

#[test]
fn resume_on_other_corpus_exits_1() {
    let e = Env::new("other_corpus");
    let ck = e.s("ck.fckp");
    e.train(
        "part.gguf",
        &["--vocab", "300", "--epochs", "1", "--checkpoint", &ck],
    );
    // The same text plus one character is another corpus.
    let mut text = std::fs::read_to_string(e.p("prep/train.txt")).unwrap();
    text.push('x');
    std::fs::write(e.p("other.txt"), text).unwrap();
    let before = std::fs::read(e.p("ck.fckp")).unwrap();
    let (other, model) = (e.s("other.txt"), e.s("o.gguf"));
    let mut a = vec!["train", &other, &model];
    a.extend(ARCH);
    a.extend(["--vocab", "300", "--epochs", "3", "--resume", &ck]);
    let o = Command::new(BIN).args(&a).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("corpus") && err.contains("sha256:"), "{err}");
    assert!(!e.p("o.gguf").exists());
    assert_eq!(std::fs::read(e.p("ck.fckp")).unwrap(), before);
    // The corpus it was started with resumes.
    e.train("ok.gguf", &["--vocab", "300", "--resume", &ck]);
}
