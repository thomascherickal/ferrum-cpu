/// Collapse trailing line whitespace and runs of 3+ blank lines, and trim the
/// document's leading/trailing blank lines.
pub(super) fn collapse_whitespace(text: &str) -> String {
    let mut lines: Vec<&str> = text.lines().map(|l| l.trim_end()).collect();
    // Trim leading and trailing empty lines.
    while lines.first().is_some_and(|l| l.is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let mut out = String::with_capacity(text.len());
    let mut blank_run = 0usize;
    for line in lines {
        if line.is_empty() {
            blank_run += 1;
            // Allow at most one consecutive blank line.
            if blank_run >= 2 {
                continue;
            }
        } else {
            blank_run = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Characters that render as nothing but break tokenization and dedup.
pub(super) fn is_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{FEFF}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}'
    )
}

/// Remove the BOM, zero-width characters, `\r`, and control characters other
/// than `\n` and `\t`.
pub fn strip_invisible(text: &str) -> String {
    text.chars()
        .filter(|&c| !(is_invisible(c) || c == '\r' || (c.is_control() && c != '\n' && c != '\t')))
        .collect()
}

/// The body of every Project Gutenberg book in `raw`: the text between each
/// `*** START OF … ***` line and the following `*** END OF` marker, in order.
/// Returns `vec![raw]` when no complete START/END pair exists.
pub fn gutenberg_bodies(raw: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = 0usize;
    while let Some(s) = find_marker(&raw[rest..], "START OF") {
        let s_abs = rest + s;
        let Some(body_start) = raw[s_abs..].find('\n').map(|j| s_abs + j + 1) else {
            break;
        };
        let Some(e) = find_marker(&raw[body_start..], "END OF") else {
            break;
        };
        let e_abs = body_start + e;
        out.push(&raw[body_start..e_abs]);
        rest = raw[e_abs..].find('\n').map_or(raw.len(), |j| e_abs + j + 1);
    }
    if out.is_empty() {
        vec![raw]
    } else {
        out
    }
}

/// Offset of `*** <what>` or `***<what>` in `s`, whichever comes first.
///
/// One linear pass over the `***` occurrences (including overlapping ones, so
/// `**** START OF` matches at offset 1). The earlier two `find`s each scanned
/// to the end of `s` when one form was absent, which made
/// [`gutenberg_bodies`] quadratic in the number of books.
pub(super) fn find_marker(s: &str, what: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = s[from..].find("***") {
        let at = from + i;
        let rest = &s[at + 3..];
        if rest.starts_with(what) || rest.strip_prefix(' ').is_some_and(|r| r.starts_with(what)) {
            return Some(at);
        }
        from = at + 1; // `*` is one byte, so this is a char boundary
    }
    None
}
