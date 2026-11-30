use super::*;

/// `r"`, `r#"`, `r##"` ... and not part of an identifier (`for"`, `bar`).
/// A `b`/`c` prefix (`br"..."`, `cr"..."`) is part of the literal, not an
/// identifier, when that letter itself starts a token.
pub(in super::super) fn is_raw_start(b: &[char], i: usize) -> bool {
    let is_id = |c: char| c.is_alphanumeric() || c == '_';
    if i > 0 && is_id(b[i - 1]) {
        let prefix = matches!(b[i - 1], 'b' | 'c');
        if !(prefix && (i < 2 || !is_id(b[i - 2]))) {
            return false;
        }
    }
    let mut j = i + 1;
    while b.get(j) == Some(&'#') {
        j += 1;
    }
    b.get(j) == Some(&'"')
}

pub(in super::super) fn is_char_literal(b: &[char], i: usize) -> bool {
    matches!(
        (b.get(i + 1), b.get(i + 2)),
        (Some('\\'), _) | (Some(_), Some('\''))
    )
}

/// Lines (1-based) whose code contains the `unsafe` keyword.
pub(in super::super) fn unsafe_lines(src: &str) -> Vec<usize> {
    let is_id = |c: char| c.is_alphanumeric() || c == '_';
    blank_non_code(src)
        .lines()
        .enumerate()
        .filter(|(_, line)| {
            line.match_indices("unsafe").any(|(p, _)| {
                let before = line[..p].chars().next_back();
                let after = line[p + 6..].chars().next();
                !before.is_some_and(is_id) && !after.is_some_and(is_id)
            })
        })
        .map(|(i, _)| i + 1)
        .collect()
}

/// Crate roots of the package in `dir`: library, binaries, build script, benches.
pub(in super::super) fn crate_roots(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut roots = vec![
        dir.join("src/lib.rs"),
        dir.join("src/main.rs"),
        dir.join("build.rs"),
    ];
    for sub in ["src/bin", "benches", "examples"] {
        if let Ok(rd) = std::fs::read_dir(dir.join(sub)) {
            roots.extend(
                rd.map(|e| e.unwrap().path())
                    .filter(|p| p.extension().is_some_and(|x| x == "rs")),
            );
        }
    }
    roots.retain(|p| p.is_file());
    roots.sort();
    roots
}
