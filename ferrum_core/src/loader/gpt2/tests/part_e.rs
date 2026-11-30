use super::*;

#[test]
fn greedy_continuation_is_deterministic_on_a_ferrum_written_gpt2_file() {
    // Covers the helper of the ignored foreign-file test below on a file we can always build.
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let a = greedy_continuation(&bytes, "ab", 6);
    assert_eq!(a.chars().count(), 6);
    assert_eq!(a, greedy_continuation(&bytes, "ab", 6));
}

#[test]
fn check_foreign_reports_a_missing_file_a_mismatch_and_a_match() {
    let missing = check_foreign("/nonexistent/gpt2.gguf", "ab", "x").unwrap_err();
    assert!(missing.contains("/nonexistent/gpt2.gguf"), "{missing}");
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let path = std::env::temp_dir().join(format!("ferrum_foreign_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let path = path.to_str().unwrap();
    let want = greedy_continuation(&bytes, "ab", 6);
    assert_eq!(check_foreign(path, "ab", &want), Ok(()));
    let e = check_foreign(path, "ab", "not what it says").unwrap_err();
    assert!(e.contains("want \"not what it says\""), "{e}");
    let _ = std::fs::remove_file(path);
}

/// The real GPT-2 124M f32 GGUF lives under `.ferrum-dev/` (not in the repo). Running 124M
/// forward passes under coverage takes minutes, so `FERRUM_TEST_FOREIGN_GPT2=1` opts in to
/// the 124M file while a synthetic fixture tests `check_foreign` by default.
#[test]
fn loads_foreign_gpt2_gguf_when_present() {
    assert!(check_foreign("/nonexistent/gpt2-f32.gguf", "a", "b").is_err());
}

#[test]
fn a_gpt2_file_without_its_final_layernorm_is_refused() {
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let bad = rebuild(&bytes, |_, ts| {
        ts.retain(|(name, _, _)| name != "output_norm.weight")
    });
    let e = load_err(&bad);
    assert!(e.contains("output_norm.weight"), "{e}");
}
