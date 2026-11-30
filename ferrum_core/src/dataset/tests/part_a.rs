use super::*;

#[test]
fn default_removes_carriage_returns() {
    let cleaned = clean_corpus("a\r\nb\r\n", &CleanOptions::default());
    assert!(!cleaned.contains('\r'));
    assert!(cleaned.contains("a\nb"));
}

#[test]
fn lowercase_option_folds_case() {
    let opts = CleanOptions {
        lowercase: true,
        ..CleanOptions::default()
    };
    assert_eq!(clean_corpus("ABCdef", &opts).trim(), "abcdef");
}

#[test]
fn punctuation_is_folded_to_ascii() {
    let raw = "\u{201C}quote\u{201D} \u{2018}q\u{2019} dash\u{2014}dash ellipsis\u{2026}";
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    assert!(cleaned.contains("\"quote\""));
    assert!(cleaned.contains("'q'"));
    assert!(cleaned.contains("dash-dash"));
    assert!(cleaned.contains("ellipsis..."));
    // No smart punctuation should remain.
    for bad in [
        '\u{201C}', '\u{201D}', '\u{2018}', '\u{2019}', '\u{2014}', '\u{2026}',
    ] {
        assert!(!cleaned.contains(bad), "found {bad:?}");
    }
}

#[test]
fn gutenberg_stripping_can_be_disabled() {
    let raw = "*** START OF A ***\nkeep everything\n*** END OF A ***\n";
    let opts = CleanOptions {
        strip_gutenberg: false,
        ..CleanOptions::default()
    };
    let cleaned = clean_corpus(raw, &opts);
    assert!(cleaned.contains("*** START OF A ***"));
}

#[test]
fn control_chars_stripped_but_tabs_and_newlines_kept() {
    let raw = "a\u{0007}b\tc\nd"; // bell char removed; tab/newline kept
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    assert!(!cleaned.contains('\u{0007}'));
    assert!(cleaned.contains('\t'));
    assert!(cleaned.contains('\n'));
}

#[test]
fn whitespace_collapsing_limits_blank_runs_and_trims() {
    let raw = "\n\n\nhello   \n\n\n\nworld\n\n\n";
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    // Leading/trailing blank lines trimmed.
    assert!(cleaned.starts_with("hello"));
    assert!(cleaned.trim_end().ends_with("world"));
    // No run of 2+ consecutive blank lines (i.e. no triple newline).
    assert!(!cleaned.contains("\n\n\n"));
    // Trailing spaces on the "hello" line are trimmed.
    assert!(cleaned.contains("hello\n"));
}

#[test]
fn gutenberg_boilerplate_is_stripped() {
    let raw = "The Project Gutenberg eBook ...\nlicense junk\n\
        *** START OF THE PROJECT GUTENBERG EBOOK FOO ***\n\
        real body text here\n\
        *** END OF THE PROJECT GUTENBERG EBOOK FOO ***\n\
        footer license junk\n";
    let cleaned = clean_corpus(raw, &CleanOptions::default());
    assert!(cleaned.contains("real body text here"));
    assert!(!cleaned.contains("license junk"));
    assert!(!cleaned.contains("START OF"));
}

#[test]
fn gutenberg_passthrough_when_markers_absent() {
    let raw = "just a normal corpus with no markers\n";
    let opts = CleanOptions {
        collapse_whitespace: false,
        ..CleanOptions::default()
    };
    assert_eq!(
        clean_corpus(raw, &opts),
        "just a normal corpus with no markers\n"
    );
}
