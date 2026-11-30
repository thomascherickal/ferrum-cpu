use super::*;

#[cfg(unix)]
#[test]
fn ctrl_c_writes_a_checkpoint_exits_130_and_resume_is_bit_identical() {
    let e = Env::new("sigint");
    let epochs = ["--epochs", "3"];
    e.train(
        "full.gguf",
        &["--vocab", "300", "--batch", "1", "--epochs", "3"],
    );

    let ck = e.s("ck.fckp");
    let mut a = epochs.to_vec();
    a.extend(["--checkpoint", &ck]);
    let o = train_and_signal(&e, "part.gguf", &a, &["INT"]);
    let (out, err) = (
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr),
    );
    assert_eq!(o.status.code(), Some(130), "{out}\n{err}");
    assert!(
        out.contains(&format!(
            "checkpoint written to {ck}; resume with --resume {ck}"
        )),
        "{out}"
    );
    assert!(err.contains("finishing the current step"), "{err}");
    assert!(e.p("ck.fckp").is_file());

    // Interrupted mid-run (not at the end): resuming finishes bit-identical to a clean run.
    let mut r = epochs.to_vec();
    r.extend(["--vocab", "300", "--batch", "1", "--resume", &ck]);
    e.train("resumed.gguf", &r);
    assert_eq!(sha(&e.p("full.gguf")), sha(&e.p("resumed.gguf")));
}

#[cfg(unix)]
#[test]
fn ctrl_c_without_a_checkpoint_says_nothing_was_saved_and_a_second_one_exits_at_once() {
    let e = Env::new("sigint2");
    let o = train_and_signal(&e, "a.gguf", &["--epochs", "3"], &["INT"]);
    assert_eq!(o.status.code(), Some(130));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(
        out.contains("no checkpoint was configured; nothing saved"),
        "{out}"
    );

    // Two signals in a row: still exit status 130, never a hang.
    let o = train_and_signal(&e, "b.gguf", &["--epochs", "3"], &["INT", "INT"]);
    assert_eq!(o.status.code(), Some(130));
}
