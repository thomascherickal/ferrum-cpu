use super::*;

#[test]
fn require_resume_file_names_the_missing_checkpoint() {
    assert!(require_resume_file(None, ".fckp").is_ok());
    assert!(
        require_resume_file(Some("   "), ".fckp").is_ok(),
        "blank = none"
    );
    let e = require_resume_file(Some("/nonexistent/x.flck"), ".flck").unwrap_err();
    assert!(
        e.contains("/nonexistent/x.flck")
            && e.contains("does not exist")
            && e.contains("needs an existing .flck file"),
        "{e}"
    );
    let dir = std::env::temp_dir().join(format!("ferrum_resume_chk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    assert!(
        require_resume_file(Some(dir.to_str().unwrap()), ".flck").is_err(),
        "a directory is not a file"
    );
    let f = dir.join("c.flck");
    std::fs::write(&f, b"x").unwrap();
    assert!(require_resume_file(Some(f.to_str().unwrap()), ".flck").is_ok());
}

#[test]
fn sampling_flags_are_validated_with_per_command_names() {
    let spec_g = spec_for("generate").unwrap();
    let spec_r = spec_for("run-gguf").unwrap();
    let g = |a: &[&str]| Args::parse(&s(a), spec_g).unwrap();
    let r = |a: &[&str]| Args::parse(&s(a), spec_r).unwrap();
    // Defaults, and explicit valid values (temp 0 = greedy; top-p 0.01 and 1 are near the edges).
    let p = sampling_params(&g(&[]), 0.8, "repetition-penalty").unwrap();
    assert_eq!(
        (p.temperature, p.top_k, p.top_p, p.repetition_penalty),
        (0.8, 0, 1.0, 1.0)
    );
    let ok = g(&[
        "--temp",
        "0",
        "--top-p",
        "0.01",
        "--top-k",
        "5",
        "--repetition-penalty",
        "1.3",
    ]);
    let p = sampling_params(&ok, 0.8, "repetition-penalty").unwrap();
    assert_eq!(
        (p.temperature, p.top_p, p.top_k, p.repetition_penalty),
        (0.0, 0.01, 5, 1.3)
    );
    assert!(sampling_params(&g(&["--top-p", "1"]), 0.8, "repetition-penalty").is_ok());
    // run-gguf names its flag --rep.
    let p = sampling_params(&r(&["--rep", "2"]), 0.8, "rep").unwrap();
    assert_eq!(p.repetition_penalty, 2.0);
    // Bad values name the flag.
    for (a, flag) in [
        (&["--temp", "-0.5"][..], "--temp"),
        (&["--temp", "nan"], "--temp"),
        (&["--temp", "inf"], "--temp"),
        (&["--top-p", "1.5"], "--top-p"),
        (&["--top-p", "-0.1"], "--top-p"),
        (&["--top-p", "0"], "--top-p"),
        (&["--top-p", "nan"], "--top-p"),
        (&["--repetition-penalty", "0"], "--repetition-penalty"),
        (&["--repetition-penalty", "-1"], "--repetition-penalty"),
        (&["--repetition-penalty", "nan"], "--repetition-penalty"),
        (&["--repetition-penalty", "inf"], "--repetition-penalty"),
    ] {
        let e = sampling_params(&g(a), 0.8, "repetition-penalty").unwrap_err();
        assert!(e.contains(flag), "{a:?}: {e}");
    }
    let e = sampling_params(&r(&["--rep", "0"]), 0.8, "rep").unwrap_err();
    assert!(e.contains("--rep "), "{e}");
    assert!(check_temp(0.0).is_ok() && check_temp(1e9).is_ok());
    assert!(check_temp(f32::NEG_INFINITY).is_err());
}

#[test]
fn epoch_batch_and_thread_counts_reject_nonsense() {
    assert!(check_epochs(1, true).is_ok() && check_epochs(100, false).is_ok());
    let e = check_epochs(0, true).unwrap_err();
    assert!(e.contains("--epochs") && e.contains("--tokens"), "{e}");
    let e = check_epochs(0, false).unwrap_err();
    assert!(e.contains("--epochs") && !e.contains("--tokens"), "{e}");
    assert!(check_batch_threads(1, 0).is_ok() && check_batch_threads(16, 1024).is_ok());
    assert!(check_batch_threads(0, 0).unwrap_err().contains("--batch"));
    let e = check_batch_threads(16, 1025).unwrap_err();
    assert!(e.contains("--threads") && e.contains("1025"), "{e}");
}
