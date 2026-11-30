use super::*;

/// Fine-tune `base`, export it with the checkpoint, and check the exported file runs exactly
/// like base plus checkpoint.
pub(in super::super) fn round_trip(tag: &str, base_bytes: Vec<u8>) {
    let t = Tmp::new(tag);
    std::fs::write(t.s("base.gguf"), base_bytes).unwrap();
    std::fs::write(t.s("c.txt"), "abc abc abc abc abc abc abc abc").unwrap();
    let (base, corpus, ck, tuned) = (
        t.s("base.gguf"),
        t.s("c.txt"),
        t.s("o.flck"),
        t.s("ft.gguf"),
    );

    let out = ok(&[
        "finetune-gguf",
        &base,
        &corpus,
        &ck,
        "--epochs",
        "3",
        "--batch",
        "2",
        "--seq",
        "8",
        "--lr",
        "1e-2",
        "--threads",
        "1",
    ]);
    assert!(out.contains("Saved fine-tune checkpoint"), "{out}");
    ok(&[
        "export-gguf",
        &base,
        &tuned,
        "--resume",
        &ck,
        "--quant",
        "f32",
    ]);

    let run = |model: &str, extra: &[&str]| {
        let mut a = vec![
            "run-gguf", model, "abc", "--raw", "--max", "12", "--temp", "0", "--quant", "f32",
        ];
        a.extend(extra);
        generated(&a)
    };
    let resumed = run(&base, &["--resume", &ck]);
    let exported = run(&tuned, &[]);
    assert_eq!(resumed, exported);
    assert!(resumed.starts_with("abc"), "{resumed:?}");
    // The fine-tune changed behaviour, and re-running either side repeats exactly.
    assert_ne!(resumed, run(&base, &[]), "fine-tune had no effect");
    assert_eq!(exported, run(&tuned, &[]));

    eval_matches(&t, &base, &corpus, &ck, &tuned);
    exported_file_is_described(&base, &tuned, &ck);
}
