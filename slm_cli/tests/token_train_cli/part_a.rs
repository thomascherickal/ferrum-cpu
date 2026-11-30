use super::*;

#[test]
fn a_token_file_trains_the_same_model_as_the_text() {
    let e = Env::new("same");
    for threads in ["1", "2"] {
        let (a, b) = e.pair(
            &format!("t{threads}"),
            &["--epochs", "3", "--threads", threads],
        );
        assert_eq!(a, b, "threads {threads}");
    }
    // Other knobs: stride, budget, cosine schedule, dropout, tied head, clip.
    let (a, b) = e.pair(
        "knobs",
        &[
            "--epochs",
            "9",
            "--threads",
            "2",
            "--stride",
            "3",
            "--batch",
            "4",
            "--tokens",
            "6000",
            "--cosine",
            "--warmup",
            "5",
            "--dropout",
            "0.1",
            "--tie",
            "--clip",
            "1",
        ],
    );
    assert_eq!(a, b);
}

#[test]
fn resuming_a_token_file_run_matches_the_text_run() {
    let e = Env::new("resume");
    let mut hashes = Vec::new();
    for (input, tag) in [("c.txt", "text"), ("c.tok.gguf", "tok")] {
        let (ck, model) = (e.s(&format!("{tag}.fckp")), format!("{tag}_r.gguf"));
        let (ok, out) = e.train(
            input,
            &format!("{tag}_half.gguf"),
            &["--epochs", "2", "--threads", "2", "--checkpoint", &ck],
        );
        assert!(ok, "{out}");
        let (ok, out) = e.train(
            input,
            &model,
            &["--epochs", "5", "--threads", "2", "--resume", &ck],
        );
        assert!(ok, "{out}");
        // The checkpoints differ in `ferrum.ckpt.corpus_id` (the text file's hash against the
        // token file's), so the models are what must agree.
        hashes.push(sha(&e.s(&model)));
    }
    assert_eq!(hashes[0], hashes[1]);
}

#[test]
fn a_checkpoint_does_not_resume_across_text_and_token_file() {
    let e = Env::new("cross");
    for (from, to) in [("c.txt", "c.tok.gguf"), ("c.tok.gguf", "c.txt")] {
        let ck = e.s(&format!("{from}.fckp"));
        // A model name per direction: `train` skips training when the model file exists.
        let half = format!("{from}.half.gguf");
        let (ok, out) = e.train(from, &half, &["--epochs", "1", "--checkpoint", &ck]);
        assert!(ok, "{out}");
        let o = e.train_output(
            to,
            &format!("{to}.r.gguf"),
            &["--epochs", "2", "--resume", &ck],
        );
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{err}");
        let (was, now) = (sha(&e.s(from)), sha(&e.s(to)));
        assert!(
            err.contains(&format!("trained on corpus sha256:{was}")),
            "{err}"
        );
        assert!(
            err.contains(&format!("this run's corpus is sha256:{now}")),
            "{err}"
        );
        assert!(
            err.contains("a text corpus and the token file made from it have different ids"),
            "{err}"
        );
        assert!(!Path::new(&e.s(&format!("{to}.r.gguf"))).exists());
    }
}
