use super::*;

/// Collapse runs of spaces and tabs within each line to a single space.
pub fn squeeze_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for ch in text.chars() {
        if ch == ' ' || ch == '\t' {
            if !in_run {
                out.push(' ');
            }
            in_run = true;
        } else {
            out.push(ch);
            in_run = false;
        }
    }
    out
}

/// Unicode NFKC normalization (compatibility forms such as ligatures,
/// full-width letters, and circled digits fold to their plain equivalents).
pub fn normalize_nfkc(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    text.nfkc().collect()
}

/// Compute [`CorpusStats`] for `text`.
pub fn corpus_stats(text: &str) -> CorpusStats {
    use std::collections::HashSet;
    let mut seen: HashSet<char> = HashSet::new();
    let mut chars = 0usize;
    for c in text.chars() {
        chars += 1;
        seen.insert(c);
    }
    CorpusStats {
        chars,
        bytes: text.len(),
        lines: text.lines().count(),
        words: text.split_whitespace().count(),
        unique_chars: seen.len(),
    }
}

/// Validate that a cleaned corpus can train a model with the given
/// `context_len`. Returns a descriptive error if it is empty or too short to
/// produce even one `(context, next)` training window.
pub fn validate_for_training(text: &str, context_len: usize) -> Result<()> {
    if context_len == 0 {
        return Err(InferError::DimMismatch("context_len must be > 0".into()));
    }
    let chars = text.chars().filter(|&c| c != '\r').count();
    if chars == 0 {
        return Err(InferError::DimMismatch(
            "corpus is empty after cleaning".into(),
        ));
    }
    if chars < context_len + 1 {
        return Err(InferError::DimMismatch(format!(
            "corpus has {chars} characters but needs at least {} (context_len + 1)",
            context_len + 1
        )));
    }
    Ok(())
}
