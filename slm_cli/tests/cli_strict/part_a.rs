use super::*;

#[test]
fn unknown_flag_is_an_error() {
    let c = corpus();
    let (code, text) = run(&[
        "train",
        c.to_str().unwrap(),
        "/nonexistent/m.gguf",
        "--contxt",
        "8",
    ]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("unknown flag --contxt"), "{text}");
}

#[test]
fn unparsable_value_is_an_error() {
    let c = corpus();
    let (code, text) = run(&[
        "train",
        c.to_str().unwrap(),
        "/nonexistent/m.gguf",
        "--context",
        "12x",
    ]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("--context") && text.contains("12x"), "{text}");
}

#[test]
fn missing_value_is_an_error() {
    let (code, text) = run(&["generate", "m.gguf", "hi", "--temp"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("--temp needs a value"), "{text}");
}

#[test]
fn missing_resume_checkpoint_is_an_error() {
    let c = corpus();
    let (code, text) = run(&[
        "train",
        c.to_str().unwrap(),
        "/nonexistent/m.gguf",
        "--resume",
        "/nonexistent/nope.fckp",
    ]);
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("checkpoint /nonexistent/nope.fckp does not exist"),
        "{text}"
    );
}

/// Regression (deferred minor): when the model file already exists, `train`/`run` skipped
/// training and never looked at `--resume`, so a typo'd checkpoint went unnoticed.
#[test]
fn missing_resume_checkpoint_is_an_error_even_when_the_model_exists() {
    let c = corpus();
    let existing = c.to_str().unwrap(); // any existing file: the check runs before it is loaded
    for cmd in ["train", "run"] {
        let mut args = vec![cmd, existing, existing];
        if cmd == "run" {
            args.push("seed");
        }
        args.extend(["--resume", "/nonexistent/nope.flck"]);
        let (code, text) = run(&args);
        assert_eq!(code, 1, "{cmd}: {text}");
        assert!(
            text.contains("checkpoint /nonexistent/nope.flck does not exist"),
            "{cmd}: {text}"
        );
        // train/run checkpoints are .fckp
        assert!(
            text.contains("needs an existing .fckp file"),
            "{cmd}: {text}"
        );
    }
}

#[test]
fn flag_valid_elsewhere_is_rejected_for_this_command() {
    let (code, text) = run(&["info", "m.gguf", "--epochs", "3"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("unknown flag --epochs for 'info'"), "{text}");
}

#[test]
fn unknown_command_is_an_error_with_usage() {
    let (code, text) = run(&["frobnicate"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("unknown command: frobnicate"), "{text}");
    assert!(
        text.contains("--help"),
        "names the way to the usage: {text}"
    );
    assert!(!text.contains("USAGE"), "no usage dump: {text}");
    assert_eq!(text.trim().lines().count(), 1, "{text}");
}
