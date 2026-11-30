/// Knobs controlling [`clean_corpus`](super::clean_corpus). `Default` is a sensible "tidy a plain
/// English text file" preset: CRLF stripped, Project-Gutenberg boilerplate
/// removed, blank-line runs collapsed, smart punctuation folded to ASCII, and
/// the text left in its original case with no length cap.
#[derive(Clone, Debug, PartialEq)]
pub struct CleanOptions {
    /// Remove the Project Gutenberg header/footer, keeping only the body between
    /// the `*** START OF ... ***` and `*** END OF ... ***` markers.
    pub strip_gutenberg: bool,
    /// Lowercase the whole corpus (shrinks the character/BPE vocabulary).
    pub lowercase: bool,
    /// Collapse runs of 3+ newlines into a single blank line and trim trailing
    /// spaces on each line.
    pub collapse_whitespace: bool,
    /// Fold curly quotes, en/em dashes, and the ellipsis character to ASCII.
    pub normalize_punctuation: bool,
    /// Drop ASCII control characters other than `\n` and `\t`.
    pub strip_control_chars: bool,
    /// Truncate the cleaned corpus to at most this many characters (`None` = no
    /// cap). Applied last.
    pub max_chars: Option<usize>,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            strip_gutenberg: true,
            lowercase: false,
            collapse_whitespace: true,
            normalize_punctuation: true,
            strip_control_chars: true,
            max_chars: None,
        }
    }
}

/// Summary statistics of a corpus, used to sanity-check a dataset before
/// training (e.g. the character-level vocabulary size is `unique_chars`).
#[derive(Clone, Debug, PartialEq)]
pub struct CorpusStats {
    /// Total Unicode scalar values.
    pub chars: usize,
    /// Total bytes (UTF-8).
    pub bytes: usize,
    /// Number of `\n`-separated lines.
    pub lines: usize,
    /// Whitespace-separated word count.
    pub words: usize,
    /// Distinct characters — the char-level model's vocabulary size.
    pub unique_chars: usize,
}
