use super::*;

/// Clean `raw` text into a training-ready corpus according to `opts`.
///
/// The steps run in a fixed order: Gutenberg stripping → CRLF/`\r` removal →
/// control-char filtering → punctuation folding → lowercasing → whitespace
/// collapsing → length cap. Every step is optional via [`CleanOptions`]; with
/// all flags off the only transformation is `\r` removal (the engine never wants
/// carriage returns, matching `tokenize_corpus`).
pub fn clean_corpus(raw: &str, opts: &CleanOptions) -> String {
    let joined;
    let body = if opts.strip_gutenberg {
        joined = gutenberg_bodies(raw).join("\n\n");
        joined.as_str()
    } else {
        raw
    };

    let mut out = String::with_capacity(body.len());
    for ch in body.chars() {
        // `\r` is always dropped — the tokenizers filter it out anyway, so
        // removing it here keeps stats and the saved file consistent.
        if ch == '\r' {
            continue;
        }
        if opts.strip_control_chars
            && ((ch.is_control() && ch != '\n' && ch != '\t') || is_invisible(ch))
        {
            continue;
        }
        let mapped = if opts.normalize_punctuation {
            fold_punctuation(ch)
        } else {
            None
        };
        match mapped {
            Some(s) => out.push_str(s),
            None => {
                if opts.lowercase {
                    out.extend(ch.to_lowercase());
                } else {
                    out.push(ch);
                }
            }
        }
    }

    if opts.collapse_whitespace {
        out = collapse_whitespace(&out);
    }

    if let Some(max) = opts.max_chars {
        if out.chars().count() > max {
            out = out.chars().take(max).collect();
        }
    }

    out
}

/// One curly-quote / dash / ellipsis → ASCII replacement, if `ch` is one of the
/// folded characters. Multi-character outputs (the ellipsis) return a `&str`.
pub(super) fn fold_punctuation(ch: char) -> Option<&'static str> {
    Some(match ch {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{2032}' => "'", // ‘ ’ ‚ ′
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2033}' => "\"", // “ ” „ ″
        '\u{2013}' | '\u{2014}' | '\u{2015}' => "-",              // – — ―
        '\u{2026}' => "...",                                      // …
        '\u{00A0}' | '\u{2007}' | '\u{202F}' => " ",              // nbsp variants
        '\u{2022}' => "*",                                        // •
        _ => return None,
    })
}
