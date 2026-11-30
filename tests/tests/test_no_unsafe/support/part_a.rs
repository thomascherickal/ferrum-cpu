use super::*;

/// Replace comments (`//`, nested `/* */`), string literals (plain and raw) and
/// char literals with spaces, keeping newlines so line numbers stay valid.
pub(in super::super) fn blank_non_code(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let blank = |c: char| if c == '\n' { '\n' } else { ' ' };
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let next = b.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < b.len() && b[i] != '\n' {
                out.push(' ');
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            let mut depth = 0;
            while i < b.len() {
                if b[i] == '/' && b.get(i + 1) == Some(&'*') {
                    depth += 1;
                    out.push_str("  ");
                    i += 2;
                } else if b[i] == '*' && b.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    out.push_str("  ");
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    out.push(blank(b[i]));
                    i += 1;
                }
            }
        } else if c == '"' || (c == 'r' && is_raw_start(&b, i)) {
            // Plain or raw string; raw has `r`, N `#`s, then `"`.
            let mut hashes = 0;
            let raw = c == 'r';
            if raw {
                out.push(' ');
                i += 1;
                while b[i] == '#' {
                    hashes += 1;
                    out.push(' ');
                    i += 1;
                }
            }
            out.push(' '); // opening quote
            i += 1;
            while i < b.len() {
                if !raw && b[i] == '\\' {
                    out.push(blank(b[i]));
                    if let Some(&n) = b.get(i + 1) {
                        out.push(blank(n));
                    }
                    i += 2;
                } else if b[i] == '"' && (0..hashes).all(|k| b.get(i + 1 + k) == Some(&'#')) {
                    for _ in 0..=hashes {
                        out.push(' ');
                    }
                    i += 1 + hashes;
                    break;
                } else {
                    out.push(blank(b[i]));
                    i += 1;
                }
            }
        } else if c == '\'' && is_char_literal(&b, i) {
            // 'x' or '\n' / '\u{..}'; a lifetime like 'a is not a literal.
            out.push(' ');
            i += 1;
            while i < b.len() && b[i] != '\'' {
                if b[i] == '\\' {
                    out.push(' ');
                    i += 1;
                }
                out.push(' ');
                i += 1;
            }
            out.push(' ');
            i += 1;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}
