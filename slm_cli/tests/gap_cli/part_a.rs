use super::*;

#[test]
fn train_rejects_nonpositive_or_nonfinite_lr() {
    for lr in ["nan", "-1", "0", "inf"] {
        let d = tmp("lr");
        let out = tiny_train(&d, &["--vocab", "300", "--lr", lr]);
        assert!(!out.status.success(), "--lr {lr} should be rejected");
        assert!(!d.join("m.bin").exists(), "--lr {lr} left a model behind");
    }
}

#[test]
fn train_aborts_with_an_error_when_the_loss_diverges() {
    let d = tmp("diverge");
    let out = tiny_train(&d, &["--vocab", "300", "--epochs", "5", "--lr", "1e30"]);
    assert!(!out.status.success(), "a diverging run must fail");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("training diverged"), "{err}");
    assert!(
        !d.join("m.bin").exists(),
        "a diverged run left a model behind"
    );
}

#[test]
fn char_level_generate_accepts_short_seed_like_bpe() {
    let d = tmp("charseed");
    assert!(tiny_train(&d, &["--vocab", "0"]).status.success());
    let out = tt(&[
        "generate",
        d.join("m.bin").to_str().unwrap(),
        "the",
        "--temp",
        "0",
        "--chars",
        "5",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn bpe_generate_accepts_short_seed_and_is_deterministic() {
    let d = tmp("bpeseed");
    assert!(tiny_train(&d, &["--vocab", "300"]).status.success());
    let run = || {
        tt(&[
            "generate",
            d.join("m.bin").to_str().unwrap(),
            "th",
            "--temp",
            "0",
            "--chars",
            "12",
        ])
    };
    let (a, b) = (run(), run());
    assert!(a.status.success());
    assert_eq!(a.stdout, b.stdout);
    assert!(String::from_utf8_lossy(&a.stdout).starts_with("th"));
}
