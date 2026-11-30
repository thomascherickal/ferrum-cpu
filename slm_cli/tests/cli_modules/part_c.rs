use super::*;

#[test]
fn run_gguf_stdout_is_only_the_generated_text() {
    let d = tmp("rgstdout");
    let model = llama_file(&d, "m.gguf", tiny_llama_gguf(Some(&letter_vocab()), &[]));
    let (ok, out, err) = tt_split(&[
        "run-gguf",
        s(&model),
        "abc",
        "--raw",
        "--max",
        "3",
        "--temp",
        "0",
    ]);
    assert!(ok, "{err}");
    assert_eq!(out.lines().count(), 1, "stdout: {out:?}");
    assert!(out.starts_with("abc"), "{out:?}");
    for chatter in ["Opening", "estimated resident", "Loading weights", "tok/s]"] {
        assert!(!out.contains(chatter), "{chatter} on stdout: {out:?}");
        assert!(
            err.contains(chatter),
            "{chatter} missing on stderr: {err:?}"
        );
    }
    // Without a tokenizer the ids are the output, still alone on stdout.
    let bare = llama_file(&d, "bare.gguf", tiny_llama_gguf(None, &[]));
    let (ok, out, err) = tt_split(&[
        "run-gguf",
        s(&bare),
        "--ids",
        "1 2 3",
        "--max",
        "3",
        "--temp",
        "0",
    ]);
    assert!(ok, "{err}");
    assert!(
        out.starts_with("token ids: ") && out.lines().count() == 1,
        "{out:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn run_gguf_says_when_the_context_window_ended_the_run() {
    let d = tmp("rgctx");
    let extra = [("llama.context_length", MetaValue::U32(8))];
    let model = llama_file(&d, "m.gguf", tiny_llama_gguf(Some(&letter_vocab()), &extra));
    let (ok, out, err) = tt_split(&[
        "run-gguf",
        s(&model),
        "abc",
        "--raw",
        "--max",
        "1000",
        "--temp",
        "0",
    ]);
    assert!(ok, "{err}");
    assert!(err.contains("stopped: context full at 5 tokens"), "{err}");
    assert!(!out.contains("stopped"), "{out}");
    // A run that ends by its own budget says nothing.
    let (ok, _, err) = tt_split(&[
        "run-gguf",
        s(&model),
        "abc",
        "--raw",
        "--max",
        "2",
        "--temp",
        "0",
    ]);
    assert!(ok && !err.contains("stopped:"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}
