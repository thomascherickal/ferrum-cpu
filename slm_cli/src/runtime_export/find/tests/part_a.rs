use super::*;

#[test]
fn summary_accepts_gpt2() {
    let d = tmp("sum_ok");
    let p = gguf(&d, "tiny model.gguf", Some("gpt2"), Some(64));
    let g = runnable_summary(&p).unwrap();
    assert_eq!(g.context_len, 64);
}

#[test]
fn refuses_non_runnable_gguf() {
    let d = tmp("sum_refuse");
    let p = gguf(&d, "m.gguf", Some("ferrum"), Some(64));
    let e = runnable_summary(&p).err().unwrap();
    assert!(e.contains("not runnable in llama.cpp"), "{e}");
    assert!(e.contains("'ferrum'"), "{e}");
    // A llama GGUF does run in llama.cpp; the refusal is Ferrum's own policy.
    let p = gguf(&d, "l.gguf", Some("llama"), Some(64));
    let e = runnable_summary(&p).err().unwrap();
    assert!(
        e.contains("'llama'") && e.contains("Modelfile by hand (Manual 9.5)"),
        "{e}"
    );
    assert!(!e.contains("not runnable") && !e.contains("retrain"), "{e}");
    // No architecture key at all.
    let e = runnable_summary(&gguf(&d, "n.gguf", None, None))
        .err()
        .unwrap();
    assert!(
        e.contains("not runnable in llama.cpp") && e.contains("'?'"),
        "{e}"
    );
}

#[test]
fn refusal_names_the_bpe_fix() {
    let d = tmp("sum_fix");
    let e = runnable_summary(&gguf(&d, "m.gguf", Some("ferrum"), Some(8)))
        .err()
        .unwrap();
    assert!(e.contains("retrain with a BPE vocabulary"), "{e}");
    assert!(e.contains("--vocab 1024") && e.contains("--vocab 0"), "{e}");
}

#[test]
fn plain_gguf_warning_only_for_non_gpt2() {
    let d = tmp("warn");
    let w = plain_gguf_warning(&gguf(&d, "f.gguf", Some("ferrum"), None)).unwrap();
    assert!(!w.contains('\n'), "must be one line: {w}");
    assert!(w.starts_with("warning:") && w.contains("'ferrum'"), "{w}");
    assert!(w.contains("llama.cpp") && w.contains("--vocab 1024"), "{w}");
    // No architecture key at all is still not runnable.
    assert!(plain_gguf_warning(&gguf(&d, "n.gguf", None, None)).is_some());
    // A gpt2 file is fine; an unreadable or missing file is left to the caller.
    assert!(plain_gguf_warning(&gguf(&d, "g.gguf", Some("gpt2"), Some(8))).is_none());
    let junk = d.join("junk.gguf");
    std::fs::write(&junk, b"nope").unwrap();
    assert!(plain_gguf_warning(&junk).is_none());
    assert!(plain_gguf_warning(&d.join("missing.gguf")).is_none());
}

#[test]
fn summary_needs_context_length() {
    let d = tmp("sum_ctx");
    let e = runnable_summary(&gguf(&d, "m.gguf", Some("gpt2"), None))
        .err()
        .unwrap();
    assert!(e.contains("missing gpt2.context_length"), "{e}");
}

#[test]
fn summary_rejects_unreadable_truncated_and_missing() {
    let d = tmp("sum_bad");
    let full = std::fs::read(gguf(&d, "ok.gguf", Some("gpt2"), Some(8))).unwrap();
    let cut = d.join("cut.gguf");
    std::fs::write(&cut, &full[..full.len() / 2]).unwrap();
    let junk = d.join("junk.gguf");
    std::fs::write(&junk, b"not a gguf at all").unwrap();
    for p in [cut, junk, d.join("missing.gguf")] {
        let e = runnable_summary(&p).err().unwrap();
        assert!(e.contains("cannot read GGUF"), "{e}");
    }
}

#[test]
fn candidate_names_adds_exe_only_on_windows() {
    assert_eq!(candidate_names("lms", false), ["lms"]);
    assert_eq!(candidate_names("lms", true), ["lms", "lms.exe"]);
}
