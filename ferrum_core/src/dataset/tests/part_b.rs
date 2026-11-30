use super::*;

#[test]
fn max_chars_truncates() {
    let opts = CleanOptions {
        max_chars: Some(5),
        ..CleanOptions::default()
    };
    let cleaned = clean_corpus("abcdefghij", &opts);
    assert_eq!(cleaned.chars().count(), 5);
}

#[test]
fn stats_count_correctly() {
    let s = corpus_stats("ab ab\ncd");
    assert_eq!(s.chars, 8);
    assert_eq!(s.lines, 2);
    assert_eq!(s.words, 3);
    // distinct: a b space \n c d = 6
    assert_eq!(s.unique_chars, 6);
    assert_eq!(s.bytes, 8);
}

#[test]
fn validate_rejects_empty_and_short() {
    assert!(validate_for_training("", 4).is_err());
    assert!(validate_for_training("abc", 4).is_err()); // 3 < 5
    assert!(validate_for_training("abcde", 4).is_ok()); // 5 >= 5
    assert!(validate_for_training("abcde", 0).is_err()); // bad context
}

#[test]
fn cleaning_then_validation_is_consistent() {
    let raw = "café résumé naïve façade — a short but valid corpus.\r\n";
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    assert!(validate_for_training(&cleaned, 8).is_ok());
    // Non-ASCII survives (byte-level BPE handles it).
    assert!(cleaned.contains("café"));
}

#[test]
fn strip_invisible_removes_bom_zero_width_and_controls() {
    let raw = "\u{FEFF}he\u{200B}llo\r\n\u{2060}wor\u{0007}ld\tok\u{200D}";
    assert_eq!(strip_invisible(raw), "hello\nworld\tok");
}

#[test]
fn gutenberg_bodies_keeps_every_book() {
    let raw = "hdr1\n*** START OF BOOK ONE ***\nalpha\n*** END OF BOOK ONE ***\nlicense\n\
               hdr2\n*** START OF BOOK TWO ***\nbeta\n*** END OF BOOK TWO ***\nfooter";
    let b = gutenberg_bodies(raw);
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].trim(), "alpha");
    assert_eq!(b[1].trim(), "beta");
    assert_eq!(gutenberg_bodies("no markers"), vec!["no markers"]);
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    assert!(cleaned.contains("alpha") && cleaned.contains("beta"));
    assert!(!cleaned.contains("license") && !cleaned.contains("hdr2"));
}

#[test]
fn squeeze_spaces_and_nfkc() {
    assert_eq!(squeeze_spaces("a  b\t\t c\n  d"), "a b c\n d");
    assert_eq!(normalize_nfkc("ﬁ ① Ａ"), "fi 1 A");
}

#[test]
fn clean_corpus_strips_bom_by_default() {
    let out = clean_corpus("\u{FEFF}Hi\u{200B} there", &CleanOptions::default());
    assert_eq!(out.trim_end(), "Hi there");
}

#[test]
fn nbsp_and_bullet_fold_and_folding_can_be_disabled() {
    let raw = "a\u{00A0}b\u{2007}c\u{202F}d \u{2022} e\u{2014}f";
    let on = clean_corpus(raw, &CleanOptions::default());
    assert_eq!(on.trim_end(), "a b c d * e-f");
    let off = clean_corpus(
        raw,
        &CleanOptions {
            normalize_punctuation: false,
            ..CleanOptions::default()
        },
    );
    assert!(off.contains('\u{2022}') && off.contains('\u{2014}'));
}
